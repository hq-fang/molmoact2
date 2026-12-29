import numpy as np
import pytest

from olmo import tokenizer
from olmo.preprocessing.multimodal_collator import MMCollator

SPECIAL_TOKENS = {token: 1000 + i for i, token in enumerate(tokenizer.EXTRA_TOKENS)}


def _example(length, codes=None, action=True):
    example = {
        "input_tokens": np.arange(length),
        "target_tokens": np.arange(length),
        "loss_masks": np.ones(length, dtype=np.float32),
        "position_ids": np.arange(length),
    }
    if action:
        example["actions"] = np.zeros((10, 7), dtype=np.float32)
    if codes is not None:
        example["depth_buffer_codes"] = np.asarray(codes)
        example["depth_updated_mask"] = np.ones(len(codes), dtype=np.bool_)
    return example


def test_action_only_and_depth_examples_share_a_batch():
    batch = MMCollator(SPECIAL_TOKENS, {}, include_metadata=False)([_example(4), _example(6, codes=[3, 5]), _example(5)])

    assert batch["depth_buffer_codes"].tolist() == [[-1, -1], [3, 5], [-1, -1]]
    assert batch["depth_updated_mask"].tolist() == [[False, False], [True, True], [False, False]]
    assert batch["actions"].shape == (3, 10, 7)


def test_missing_actions_are_still_an_error():
    with pytest.raises(ValueError, match="missing key 'actions'"):
        MMCollator(SPECIAL_TOKENS, {}, include_metadata=False)([_example(4), _example(4, action=False)])
