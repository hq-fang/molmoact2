from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from olmo.hf_model import inference
from olmo.hf_model.modeling_molmoact2 import MolmoAct2ForConditionalGeneration

MASK = torch.arange(121, dtype=torch.bfloat16).view(1, 1, 11, 11)


def _assert_own_memory(mask, expected):
    # Row 5 of an 11 x 11 bf16 mask starts 110 bytes into it, too little alignment for cuDNN.
    assert torch.equal(mask, expected)
    assert mask.storage_offset() == 0
    assert mask.untyped_storage().nbytes() == mask.numel() * 2


def test_graph_decode_step_passes_an_aligned_mask():
    manager = inference.DepthDecodeCudaGraphManager(SimpleNamespace(model=None))
    replay = SimpleNamespace(replay=lambda: None)
    graph = SimpleNamespace(
        positions=torch.arange(11),
        pre_graph=replay,
        post_graphs=[SimpleNamespace(attn_context=torch.empty(1), graph=replay)],
        stages=[None],
        cos=None,
        sin=None,
        output="hidden",
    )
    masks = []
    manager._get_depth_decode_graph = lambda *args, **kwargs: graph
    manager._run_depth_decode_attention_core = lambda *args, **kwargs: (
        masks.append(kwargs["attention_bias"]) or torch.zeros(1)
    )

    output, _ = manager.run(torch.tensor([[7]]), past_key_values=None, attention_bias=MASK, past_length=5)

    assert output == "hidden"
    _assert_own_memory(masks[0], MASK[:, :, 5:6, :6])


def test_decode_step_without_graph_passes_an_aligned_mask():
    captured = {}

    def transformer(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(last_hidden_state=torch.zeros(1, 1, 2), past_key_values=None)

    model = SimpleNamespace(
        depth_decode_cuda_graph_manager=SimpleNamespace(can_use=lambda *args, **kwargs: False),
        _embed_base_tokens=lambda ids: torch.zeros(1, ids.shape[1], 2),
        model=SimpleNamespace(transformer=transformer),
    )
    cache = SimpleNamespace(get_seq_length=lambda: 5)

    MolmoAct2ForConditionalGeneration._run_ar_decode_step(
        model, torch.tensor([[7]]), past_key_values=cache, attention_bias=MASK
    )

    _assert_own_memory(captured["attention_mask"], MASK[:, :, 5:6, :6])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuDNN attention needs CUDA.")
def test_decode_mask_works_with_cuda_attention():
    total, past = 659, 501
    query = torch.randn(1, 32, 1, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 32, past + 1, 128, device="cuda", dtype=torch.bfloat16)
    attention_bias = torch.zeros(1, 1, total, total, device="cuda", dtype=torch.bfloat16)

    mask = inference._decode_attention_bias(attention_bias, past, past + 1)
    output = F.scaled_dot_product_attention(query, key, key, attn_mask=mask)

    assert output.isfinite().all()
