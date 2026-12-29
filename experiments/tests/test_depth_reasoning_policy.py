from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch

from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
from olmo.models.molmoact2.molmoact2 import MolmoAct2


def test_resolve_style_for_inference_rejects_depth_style_when_disabled():
    handles = SimpleNamespace(
        default_style="robot_depth_action",
        enable_depth_reasoning=False,
        depth_start_token_id=1,
        depth_end_token_id=2,
        depth_token_id_to_bin={3: 0},
    )

    with pytest.raises(ValueError, match="enable_depth_reasoning"):
        MolmoAct2Policy._resolve_style_for_inference(handles)


def test_depth_conditioned_actions_match_the_signature_of_the_model():
    model = create_autospec(MolmoAct2, instance=True)
    model.generate.return_value = SimpleNamespace(token_ids=torch.tensor([[[1, 3, 2]]]), attn_key_values=[])
    handles = SimpleNamespace(
        depth_end_token_id=2,
        depth_start_token_id=1,
        depth_token_id_to_bin={3: 7},
        device=torch.device("cpu"),
        model=model,
        num_steps=10,
    )
    policy = object.__new__(MolmoAct2Policy)

    actions, _, depth_bins = policy._generate_depth_conditioned_actions({"input_ids": torch.tensor([[5, 6]])}, handles)

    assert actions is model.generate_actions.return_value
    assert depth_bins.tolist() == [[7]]
    assert model.generate_actions.call_args.kwargs["input_ids"].tolist() == [[5, 6, 1, 3, 2]]
