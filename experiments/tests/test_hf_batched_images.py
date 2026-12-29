import torch

from olmo.hf_model.modeling_molmoact2 import MolmoAct2ForConditionalGeneration
from tests.test_hf_model_molmoact2 import _tiny_config


def _tiny_model():
    torch.manual_seed(0)
    model = MolmoAct2ForConditionalGeneration(_tiny_config())
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.2)
    return model.eval()


def test_batched_rows_with_image_tokens_match_single_rows():
    model = _tiny_model()

    long_ids, short_ids = torch.randint(1, 100, (2, 8), generator=torch.Generator().manual_seed(0))
    long_image = torch.tensor([0, 1, 1, 1, 0, 0, 0, 0])
    short_image = torch.tensor([0, 1, 1, 0, 0, 0])
    short_ids = short_ids[:6]
    pad, ones = torch.zeros(2, dtype=torch.long), torch.ones(8, dtype=torch.long)
    batch = dict(
        input_ids=torch.stack([long_ids, torch.cat([pad, short_ids])]),
        attention_mask=torch.stack([ones, torch.cat([pad, ones[:6]])]),
        token_type_ids=torch.stack([long_image, torch.cat([pad, short_image])]),
    )

    with torch.no_grad():
        batched = model(**batch, use_cache=False).logits
        long = model(input_ids=long_ids[None], token_type_ids=long_image[None], use_cache=False).logits
        short = model(input_ids=short_ids[None], token_type_ids=short_image[None], use_cache=False).logits

    torch.testing.assert_close(batched[:1], long, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(batched[1:, 2:], short, atol=1e-4, rtol=1e-4)


def test_mask_longer_than_the_sequence_does_not_change_positions():
    model = _tiny_model()
    ids = torch.tensor([[5, 6, 7]])

    with torch.no_grad():
        plain = model(input_ids=ids, attention_mask=torch.ones(1, 3, dtype=torch.long), use_cache=False).logits
        longer = model(input_ids=ids, attention_mask=torch.tensor([[1, 1, 1, 0, 0]]), use_cache=False).logits

    torch.testing.assert_close(longer, plain, atol=0, rtol=0)
