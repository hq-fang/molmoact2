from types import SimpleNamespace

import torch

from olmo.hf_model.inference import _cache_max_len_int
from olmo.hf_model.modeling_molmoact2 import MolmoAct2ForConditionalGeneration
from tests.test_hf_model_molmoact2 import _tiny_config


def _tiny_model():
    torch.manual_seed(0)
    model = MolmoAct2ForConditionalGeneration(_tiny_config())
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.2)
    return model.eval()


def test_cached_decode_matches_full_forward():
    model = _tiny_model()
    ids = torch.randint(1, 100, (1, 9), generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        full = model(input_ids=ids, use_cache=False).logits
        out = model(input_ids=ids[:, :6], use_cache=True)
        steps = [out.logits[:, -1]]
        for i in range(6, 9):
            out = model(input_ids=ids[:, i : i + 1], past_key_values=out.past_key_values, use_cache=True)
            steps.append(out.logits[:, -1])

    torch.testing.assert_close(torch.stack(steps, dim=1), full[:, 5:], atol=1e-4, rtol=1e-4)


def test_cache_length_works_with_both_method_names():
    assert _cache_max_len_int(SimpleNamespace(get_max_cache_shape=lambda: 7)) == 7
    assert _cache_max_len_int(SimpleNamespace(get_max_length=lambda: 7)) == 7
