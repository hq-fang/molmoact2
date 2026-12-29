from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from launch_scripts.train_lerobot import _apply_depth_gate_args, get_model
from olmo.models.molmoact2.molmoact2 import MolmoAct2Config
from olmo.preprocessing.multicrop_preprocessor import MultiCropConfig


def _args(gate=None, per_layer=None, init_bias=None):
    return SimpleNamespace(
        action_expert_depth_gate=gate,
        action_expert_depth_gate_per_layer=per_layer,
        action_expert_depth_gate_init_bias=init_bias,
    )


def _gate(cfg):
    return (
        cfg.action_expert_depth_gate,
        cfg.action_expert_depth_gate_per_layer,
        cfg.action_expert_depth_gate_init_bias,
    )


@pytest.mark.parametrize(
    ("checkpoint", "args", "expected"),
    [
        pytest.param((True, True, -2.0), _args(), (True, True, -2.0), id="gated-checkpoint-is-kept"),
        pytest.param((False, False, -4.0), _args(), (False, False, -4.0), id="ungated-checkpoint-is-kept"),
        pytest.param((False, False, -4.0), _args(True, True), (True, True, -4.0), id="flags-add-a-gate"),
        pytest.param((True, True, -4.0), _args(False), (False, False, -4.0), id="flag-removes-the-gate"),
    ],
)
def test_depth_gate_args_only_override_when_given(checkpoint, args, expected):
    cfg = MolmoAct2Config(
        action_expert_depth_gate=checkpoint[0],
        action_expert_depth_gate_per_layer=checkpoint[1],
        action_expert_depth_gate_init_bias=checkpoint[2],
    )

    _apply_depth_gate_args(cfg, args)

    assert _gate(cfg) == expected


def test_per_layer_flag_without_a_gate_is_rejected():
    with pytest.raises(ValueError, match="requires --action_expert_depth_gate=true"):
        _apply_depth_gate_args(MolmoAct2Config(), _args(per_layer=True))


def _gated_config_without_action_expert():
    return MolmoAct2Config(
        action_expert_depth_gate=True,
        action_expert_depth_gate_per_layer=True,
        add_action_expert=False,
    )


@pytest.mark.parametrize("args", [_args(), _args(False), _args(False, False)])
def test_disabling_the_action_expert_drops_the_inherited_gate(args):
    cfg = _gated_config_without_action_expert()

    _apply_depth_gate_args(cfg, args)

    assert _gate(cfg)[:2] == (False, False)


@pytest.mark.parametrize("args", [_args(True), _args(per_layer=True), _args(True, True)])
def test_gate_flags_without_an_action_expert_are_rejected(args):
    with pytest.raises(ValueError, match="require --add_action_expert=true"):
        _apply_depth_gate_args(_gated_config_without_action_expert(), args)


def test_local_checkpoint_keeps_its_gate(tmp_path):
    saved = MolmoAct2Config(
        action_expert_depth_gate=True,
        action_expert_depth_gate_per_layer=True,
        action_expert_depth_gate_init_bias=-2.0,
    )
    saved.mm_preprocessor.image = MultiCropConfig()
    (tmp_path / "model.yaml").write_text(OmegaConf.to_yaml(saved, resolve=True), encoding="utf-8")

    assert _gate(get_model(str(tmp_path), "video")) == (True, True, -2.0)
