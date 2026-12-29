from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.policies.molmoact2.modeling_molmoact2 import (
    MolmoAct2InferenceResult,
    MolmoAct2Policy,
    _disable_inference_token_bias,
)
from lerobot.policies.molmoact2 import hf_backend
from lerobot.policies.molmoact2.hf_backend import (
    MolmoAct2HFBackend,
    _load_discrete_action_processor_from_path,
)


def test_hf_policy_preserves_native_observation_image_order():
    first = np.full((2, 2, 3), 1, dtype=np.uint8)
    second = np.full((2, 2, 3), 2, dtype=np.uint8)
    obs = {
        "observation.images.image2": first,
        "observation.images.image": second,
    }

    images = MolmoAct2HFBackend._extract_images(obs)

    assert [int(image[0, 0, 0]) for image in images] == [1, 2]


def test_disable_inference_token_bias_removes_legacy_nonpersistent_bias():
    token_bias = object()
    model = SimpleNamespace(transformer=SimpleNamespace(token_bias=token_bias))

    assert _disable_inference_token_bias(model)
    assert model.transformer.token_bias is None
    assert not _disable_inference_token_bias(model)


def test_native_chunk_api_returns_environment_space_actions_once():
    class RobotProcessor:
        def __init__(self):
            self.calls = 0

        def unnormalize_action(self, actions, repo_id):
            assert repo_id == "libero"
            self.calls += 1
            return actions + 10.0

    robot_processor = RobotProcessor()
    handles = SimpleNamespace(
        n_obs_steps=1,
        norm_tag="libero",
        robot_processor=robot_processor,
    )
    normalized = torch.tensor([[[0.0, 1.0, 99.0], [2.0, 3.0, 99.0]]])
    policy = SimpleNamespace(
        _hf_backend=None,
        _handles=handles,
        _obs_to_example=lambda observation: observation,
        _combine_history_examples=lambda examples, handles, norm_tag: {},
        _resolve_style_for_inference=lambda handles: "robot_action",
        _collate_example=lambda example, handles: {},
        _call_generate_inference_result=lambda *args, **kwargs: (
            MolmoAct2InferenceResult(style="robot_action", actions=normalized),
            0.01,
        ),
        _maybe_log_generated_text=lambda *args, **kwargs: None,
        _resolve_n_action_steps_for_tag=lambda *args, **kwargs: 2,
        _resolve_action_dim_for_tag=lambda *args, **kwargs: 2,
    )

    result = MolmoAct2Policy.generate_inference_result_from_observations(
        policy,
        [{}],
        norm_tag="libero",
    )

    torch.testing.assert_close(
        result.actions,
        torch.tensor([[[10.0, 11.0], [12.0, 13.0]]]),
    )
    assert robot_processor.calls == 1


@pytest.mark.parametrize("instruction", ["Put the cup on the table.", "Open the drawer. Close it!", "fold the towel"])
def test_native_policy_gives_the_model_the_instruction_text_of_training(instruction):
    from olmo.data.lerobot_wrapper import _normalize_question_text

    policy = object.__new__(MolmoAct2Policy)
    handles = SimpleNamespace(
        add_control_tokens=False,
        add_setup_tokens=False,
        default_style="robot_action",
        inference_action_mode="continuous",
        norm_tag="",
        num_state_tokens=256,
        robot_processor=None,
        state_format="discrete",
    )

    def messages(text):
        example = {"image": np.zeros((2, 2, 3), dtype=np.uint8), "state": np.zeros(2), "prompt": text}
        return policy._combine_history_examples([example], handles)["messages"]

    assert str(messages(instruction)) == str(messages(_normalize_question_text(instruction)))


def test_hf_backend_loads_custom_action_processor_without_model_config(tmp_path, monkeypatch):
    (tmp_path / "processor_config.json").write_text(
        '{"auto_map":{"AutoProcessor":"processing_action_tokenizer.UniversalActionProcessor"},'
        '"processor_class":"UniversalActionProcessor","scale":10,"vocab_size":2048}',
        encoding="utf-8",
    )
    (tmp_path / "processing_action_tokenizer.py").write_text(
        "class UniversalActionProcessor:\n"
        "    def __init__(self, tokenizer, **kwargs):\n"
        "        self.tokenizer = tokenizer\n"
        "        self.bpe_tokenizer = tokenizer\n"
        "        self.scale = kwargs['scale']\n"
        "        self.vocab_size = kwargs['vocab_size']\n"
        "        self.kwargs = kwargs\n",
        encoding="utf-8",
    )
    tokenizer = object()
    calls = []

    def fake_from_pretrained(path, **kwargs):
        calls.append((path, kwargs))
        return tokenizer

    monkeypatch.setattr(
        hf_backend.PreTrainedTokenizerFast,
        "from_pretrained",
        fake_from_pretrained,
    )

    processor = _load_discrete_action_processor_from_path(tmp_path)

    assert processor.tokenizer is tokenizer
    assert processor.kwargs == {"scale": 10, "vocab_size": 2048}
    assert calls == [(str(tmp_path), {"local_files_only": True, "token": None})]


def test_standalone_inference_runs_the_policy_on_raw_observations(monkeypatch, tmp_path, capsys):
    from PIL import Image
    from scripts import inference_molmoact2

    calls = {}

    class FakePolicy:
        def __init__(self, config):
            calls["config"] = config
            self._handles = SimpleNamespace(n_obs_steps=1)

        def eval(self):
            return self

        def generate_action_chunk_from_observations(self, observations, *, norm_tag):
            calls["observations"], calls["norm_tag"] = observations, norm_tag
            return torch.zeros(1, 10, 7), None, "robot_action"

    paths = []
    for value in (10, 20):
        paths.append(str(tmp_path / f"{value}.png"))
        Image.new("RGB", (4, 4), (value,) * 3).save(paths[-1])
    monkeypatch.setattr(inference_molmoact2, "MolmoAct2Policy", FakePolicy)
    monkeypatch.setattr(
        "sys.argv",
        ["inference_molmoact2.py", "--checkpoint", "ckpt", "--images", *paths, "--prompt", "pick up the cup"]
        + ["--state", "0.5", "2.0", "--norm_tag", "libero", "--num_steps", "4"],
    )

    inference_molmoact2.main()

    (obs,) = calls["observations"]
    images = [value for key, value in obs.items() if key.startswith("observation.images")]
    assert [int(image[0, 0, 0]) for image in images] == [10, 20]
    np.testing.assert_array_equal(obs["observation.state"], np.asarray([0.5, 2.0], dtype=np.float32))
    assert obs["task"] == "pick up the cup"
    assert calls["norm_tag"] == calls["config"].norm_tag == "libero"
    assert calls["config"].num_steps == 4
    assert "(1, 10, 7)" in capsys.readouterr().out


def test_standalone_inference_groups_images_by_observation_step():
    from scripts.inference_molmoact2 import _build_observations

    images = [np.full((2, 2, 3), value, dtype=np.uint8) for value in range(4)]
    state = np.asarray([[1.0], [2.0]], dtype=np.float32)

    observations = _build_observations(images, "task", state)

    seen = [[int(v[0, 0, 0]) for k, v in obs.items() if k.startswith("observation.images")] for obs in observations]
    assert seen == [[0, 1], [2, 3]]
    assert [float(obs["observation.state"][0]) for obs in observations] == [1.0, 2.0]
    with pytest.raises(ValueError, match="3 images for 2 observation steps"):
        _build_observations(images[:3], "task", state)


def test_standalone_inference_rejects_other_history_length_than_the_checkpoint(monkeypatch):
    from scripts import inference_molmoact2

    policy = SimpleNamespace(_handles=SimpleNamespace(n_obs_steps=1), eval=lambda: None)
    monkeypatch.setattr(inference_molmoact2, "MolmoAct2Policy", lambda config: policy)
    argv = "x --checkpoint c --images i --state 0 1 --norm_tag libero --n_obs_steps 2".split()
    monkeypatch.setattr("sys.argv", argv)

    with pytest.raises(ValueError, match="n_obs_steps=1"):
        inference_molmoact2.main()
