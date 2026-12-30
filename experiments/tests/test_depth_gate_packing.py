import pytest
import torch

from olmo.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from olmo.models.molmoact2.molmoact2 import MolmoAct2


def _gate_and_values(values, depth_mask, valid, subsegment_ids):
    torch.manual_seed(1)
    head = torch.nn.Linear(values.shape[-1], 1)
    members = MolmoAct2._depth_gate_example_members(subsegment_ids, valid)
    gate = MolmoAct2._depth_gate_from_source(
        None,
        head,
        source=values,
        depth_mask=depth_mask,
        encoder_attention_mask=valid,
        example_members=members,
    )
    return gate, values * MolmoAct2._depth_gate_scale(gate, depth_mask, members, values)


def test_packed_examples_get_the_gate_they_get_alone():
    torch.manual_seed(0)
    lengths = (5, 7, 4)
    values = [torch.randn(1, n, 8) for n in lengths]
    depth = [torch.arange(n)[None] >= n - 2 for n in lengths]
    valid = [torch.ones(1, n, dtype=torch.bool) for n in lengths]
    alone = [_gate_and_values(v, d, m, None) for v, d, m in zip(values, depth, valid)]

    # Row 0 packs examples 0 and 1, row 1 packs example 2 and is padded.
    row0 = [torch.cat(x[:2], dim=1) for x in (values, depth, valid)]
    ids0 = torch.cat([torch.full((1, n), i * EXAMPLE_SUBSEGMENT_INCREMENT) for i, n in enumerate(lengths[:2])], dim=1)
    pad = row0[0].shape[1] - lengths[2]
    row1 = [torch.nn.functional.pad(x[2], (0, 0, 0, pad) if x[2].ndim == 3 else (0, pad)) for x in (values, depth, valid)]
    ids1 = torch.nn.functional.pad(torch.zeros(1, lengths[2], dtype=torch.long), (0, pad), value=-1)
    gate, gated = _gate_and_values(*[torch.cat(x) for x in zip(row0, row1)], torch.cat([ids0, ids1]))

    assert gate.shape == (2, 2)
    for packed, (single, _) in zip((gate[0, 0], gate[0, 1], gate[1, 0]), alone):
        torch.testing.assert_close(packed, single[0, 0])
    torch.testing.assert_close(gated[0], torch.cat([alone[0][1], alone[1][1]], dim=1)[0])
    torch.testing.assert_close(gated[1, : lengths[2]], alone[2][1][0])

    members = MolmoAct2._depth_gate_example_members(torch.cat([ids0, ids1]), None)
    expected_mean = torch.stack([single[0, 0] for single, _ in alone]).mean()
    torch.testing.assert_close(MolmoAct2._mean_depth_gate([gate, gate], members), expected_mean)


INC = EXAMPLE_SUBSEGMENT_INCREMENT


@pytest.mark.parametrize("with_mask", [True, False])
@pytest.mark.parametrize(
    ("subsegment_ids", "slots", "expected_mean"),
    [
        pytest.param([[0, 0, 0, -1], [-1, -1, -1, -1]], [[True], [False]], 0.1, id="row-of-padding"),
        pytest.param([[0, 0, INC, INC], [INC, INC, -1, -1]], [[True, True], [False, True]], 0.3, id="missing-first-example"),
        pytest.param([[-1, -1], [-1, -1]], [[False], [False]], 0.0, id="only-padding"),
    ],
)
def test_padding_belongs_to_no_example(subsegment_ids, slots, expected_mean, with_mask):
    subsegment_ids = torch.tensor(subsegment_ids)
    members = MolmoAct2._depth_gate_example_members(subsegment_ids, subsegment_ids >= 0 if with_mask else None)
    # Unused slots hold 0.9, which must not reach the mean.
    gate = torch.where(torch.tensor(slots), torch.tensor([[0.1, 0.4], [0.9, 0.4]])[:, : len(slots[0])], 0.9)

    assert members.any(dim=1).tolist() == slots
    torch.testing.assert_close(MolmoAct2._mean_depth_gate([gate, gate], members), torch.tensor(expected_mean))


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))],
)
def test_gated_values_keep_their_dtype_under_autocast(device, packed):
    values = torch.randn(1, 6, 8, device=device, dtype=torch.bfloat16)
    depth_mask = torch.arange(6, device=device)[None] % 3 == 2
    subsegment_ids = torch.tensor([[0, 0, 0, INC, INC, INC]], device=device) if packed else None
    with torch.autocast(device, dtype=torch.bfloat16):
        members = MolmoAct2._depth_gate_example_members(subsegment_ids, None)
        gate = torch.full((1, 2 if packed else 1), 0.25, device=device, dtype=torch.bfloat16)
        gated = values * MolmoAct2._depth_gate_scale(gate, depth_mask, members, values)

    assert gated.dtype == torch.bfloat16
    torch.testing.assert_close(gated, torch.where(depth_mask[..., None], values * 0.25, values))
