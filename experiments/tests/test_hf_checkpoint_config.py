import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from launch_scripts.lerobot_utils.hf import get_hf_model_config
from olmo.hf_model import configuration_molmoact2
from olmo.hf_model.convert_molmoact2_to_hf import _validate_release_config
from olmo.train.run_trainer import _keep_saved_image_attention
from tests.test_hf_model_molmoact2 import _tiny_config


def test_training_from_hf_checkpoint_keeps_bidirectional_image_attention(tmp_path):
    config = _tiny_config()
    config.text_config.additional_vocab_size = 0
    config.auto_map = {"AutoConfig": "configuration_molmoact2.MolmoAct2Config"}
    config.save_pretrained(tmp_path)
    shutil.copy(configuration_molmoact2.__file__, Path(tmp_path, "configuration_molmoact2.py"))
    Path(tmp_path, "processor_config.json").write_text(
        json.dumps({"image_processor": {"crop_mode": "resize"}, "video_processor": {"max_fps": [2]}})
    )

    assert get_hf_model_config(str(tmp_path)).bi_directional_attn == "image_tokens"


@pytest.mark.parametrize(("mode", "warns"), [("image_tokens", False), (None, True), ("within_image", True)])
def test_export_warns_when_the_image_attention_changes(caplog, mode, warns):
    config = SimpleNamespace(
        model_name="molmoact2",
        state_format="discrete",
        add_action_expert=True,
        action_expert=object(),
        bi_directional_attn=mode,
    )
    with caplog.at_level(logging.WARNING):
        _validate_release_config(config)

    assert ("bi_directional_attn" in caplog.text) == warns


@pytest.mark.parametrize(
    ("saved", "reset_opt", "reset_train", "expected"),
    [
        ("null", False, False, None),
        ("null", True, False, None),
        ("null", False, True, None),
        ("null", True, True, "image_tokens"),
        ("image_tokens", False, False, "image_tokens"),
    ],
)
def test_continued_run_keeps_its_image_attention(tmp_path, saved, reset_opt, reset_train, expected):
    Path(tmp_path, "config.yaml").write_text(f"model:\n  bi_directional_attn: {saved}\n")
    model_cfg = SimpleNamespace(bi_directional_attn="image_tokens")

    _keep_saved_image_attention(model_cfg, str(tmp_path), reset_opt, reset_train)

    assert model_cfg.bi_directional_attn == expected


def test_new_run_keeps_the_configured_image_attention(tmp_path):
    model_cfg = SimpleNamespace(bi_directional_attn="image_tokens")

    _keep_saved_image_attention(model_cfg, None, False, False)
    _keep_saved_image_attention(model_cfg, str(tmp_path), False, False)

    assert model_cfg.bi_directional_attn == "image_tokens"
