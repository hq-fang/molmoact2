"""The exported Hugging Face model must compute what the training code computes.

`olmo/hf_model` is a standalone copy of the model, so a change in `olmo/` does not reach it by itself. This test
exports a tiny random checkpoint with the real converter, loads it the way users do, and compares the two.
It reads the config and the tokenizer of a released checkpoint from the Hugging Face Hub (no weights).
"""
from dataclasses import replace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from launch_scripts.lerobot_utils.hf import _apply_lerobot_molmoact2_defaults, get_hf_model_config
from olmo.data.robot_processing import RobotProcessorConfig
from olmo.hf_model.convert_molmoact2_to_hf import save
from olmo.train.checkpointer import MODEL_FILENAME

RELEASED_CHECKPOINT = "allenai/MolmoAct2-LIBERO"


def _tiny_release_config(bi_directional_attn):
    cfg = _apply_lerobot_molmoact2_defaults(get_hf_model_config(RELEASED_CHECKPOINT))
    llm = replace(cfg.llm, d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, n_layers=3, mlp_hidden_size=128)
    vit = replace(
        cfg.vision_backbone.vit,
        image_emb_dim=32, image_num_heads=4, image_num_key_value_heads=4, image_head_dim=8,
        image_mlp_dim=64, image_num_layers=10,
    )
    action_expert = replace(
        cfg.action_expert, num_layers=3, hidden_size=32, num_heads=4, ffn_multiple_of=8, timestep_embed_dim=16
    )
    stats = {"q01": [-1.0], "q99": [1.0], "mask": [True]}
    return replace(
        cfg,
        bi_directional_attn=bi_directional_attn,
        llm=llm,
        vision_backbone=replace(cfg.vision_backbone, vit=vit),
        action_expert=action_expert,
        robot_processor=RobotProcessorConfig(metadata_by_tag={"toy": {"action_stats": stats, "state_stats": stats}}),
    )


@pytest.fixture(scope="module", params=[None, "image_tokens"], ids=["causal", "bidirectional-image-tokens"])
def exported(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("export")
    cfg = _tiny_release_config(request.param)
    torch.manual_seed(0)
    source = cfg.build_model()
    source.reset_parameters()
    # The training init (small or zero weights) lets almost nothing of the image through a tiny model.
    with torch.no_grad():
        for param in source.parameters():
            if param.ndim >= 2:
                param.normal_(std=param.shape[-1] ** -0.5)
            elif not param.any():
                param.normal_(std=0.02)
    source.eval()

    (root / "source").mkdir()
    torch.save(source.state_dict(), root / "source" / MODEL_FILENAME)
    OmegaConf.save(OmegaConf.create({"model": OmegaConf.structured(cfg)}), root / "source" / "config.yaml")
    save(str(root / "source"), str(root / "hf"), "sdpa", None, "5GB")

    hf_model = AutoModelForImageTextToText.from_pretrained(root / "hf", trust_remote_code=True, dtype=torch.float32)
    processor = AutoProcessor.from_pretrained(root / "hf", trust_remote_code=True)
    return cfg, source, hf_model.eval(), processor


@pytest.fixture(scope="module", params=[1, 2], ids=["one-image", "two-images"])
def inputs(request, exported):
    cfg, _, _, processor = exported
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(request.param)]
    question = "pick up the black bowl"

    preprocessor = cfg.build_preprocessor(for_inference=True, is_training=False, max_seq_len=2048)
    collator = cfg.build_collator(preprocessor.get_output_shapes(), pad_mode=None, include_metadata=False)
    example = {"style": "demo", "question": question, "image": images if len(images) > 1 else images[0]}
    source_batch = collator([preprocessor(example)])

    content = [dict(type="image", image=Image.fromarray(image)) for image in images]
    content.append(dict(type="text", text=f"demo: {question}"))  # the training code puts the style in front
    hf_batch = processor.apply_chat_template(
        [dict(role="user", content=content)],
        tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    )
    # The exported model lets image tokens attend to each other exactly when it gets `token_type_ids`.
    if cfg.bi_directional_attn is None:
        del hf_batch["token_type_ids"]
    return source_batch, hf_batch


def test_same_tokens(inputs):
    source_batch, hf_batch = inputs
    assert source_batch["input_ids"].tolist() == hf_batch["input_ids"].tolist()


def _source_inputs(batch):
    keys = ("input_ids", "attention_mask", "position_ids", "response_mask", "images", "image_masks",
            "token_pooling", "low_res_token_pooling")
    return {key: batch[key] for key in keys if batch.get(key) is not None}


def test_same_logits(exported, inputs):
    _, source, hf_model, _ = exported
    source_batch, hf_batch = inputs
    with torch.no_grad():
        expected = source(**_source_inputs(source_batch)).logits
        actual = hf_model(**hf_batch, use_cache=False).logits
        blank = hf_model(**{**hf_batch, "pixel_values": 0 * hf_batch["pixel_values"]}, use_cache=False).logits
    assert (actual - blank).abs().max() > 0.1  # otherwise the comparison says nothing about the vision part
    torch.testing.assert_close(actual[..., : expected.shape[-1]], expected, atol=1e-4, rtol=1e-4)


def test_same_actions(exported, inputs):
    _, source, hf_model, _ = exported
    source_batch, hf_batch = inputs
    expected = source.generate_actions(
        **_source_inputs(source_batch), num_steps=4, generator=torch.Generator().manual_seed(0)
    )
    actual = hf_model.model.generate_actions_from_inputs(
        **hf_batch, num_steps=4, generator=torch.Generator().manual_seed(0)
    )
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
