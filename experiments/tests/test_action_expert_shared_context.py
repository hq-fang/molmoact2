import pytest
import torch

from olmo.nn.action_expert import ActionExpert, ActionExpertConfig

FLOW_SAMPLES = 3


def _expert_and_inputs(with_states):
    torch.manual_seed(0)
    config = ActionExpertConfig(max_horizon=4, max_action_dim=5, hidden_size=32, num_layers=2, num_heads=4)
    expert = ActionExpert(config, llm_dim=32, llm_kv_dim=16, llm_num_kv_heads=2, llm_num_layers=2)
    expert.reset_parameters()
    for param in expert.parameters():  # zero-initialized layers would hide the context
        if not param.any():
            torch.nn.init.normal_(param, std=0.1)
    contexts = 2
    inputs = dict(
        encoder_kv_states=[(torch.randn(contexts, 7, 16), torch.randn(contexts, 7, 16)) for _ in range(2)],
        encoder_attention_mask=torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool),
        state_embeddings=torch.randn(contexts, 1, 32) if with_states else None,
    )
    batch = contexts * FLOW_SAMPLES
    return expert, (torch.randn(batch, 4, 5), torch.rand(batch)), inputs


def _repeat(value):
    if value is None:
        return None
    if isinstance(value, list):
        return [tuple(_repeat(x) for x in pair) for pair in value]
    return value.repeat_interleave(FLOW_SAMPLES, dim=0)


@pytest.mark.parametrize("with_states", [False, True])
def test_flow_samples_share_one_context(with_states):
    expert, actions, context = _expert_and_inputs(with_states)

    results = []
    for inputs in (context, {key: _repeat(value) for key, value in context.items()}):
        expert.zero_grad()
        out = expert(*actions, **inputs)
        out.square().sum().backward()
        results.append((out.detach(), {n: p.grad.clone() for n, p in expert.named_parameters() if p.grad is not None}))

    (shared, shared_grads), (repeated, repeated_grads) = results
    torch.testing.assert_close(shared, repeated)
    assert shared_grads.keys() == repeated_grads.keys()
    assert shared_grads["context_k_proj.weight"].any()
    for name, grad in shared_grads.items():
        torch.testing.assert_close(grad, repeated_grads[name], rtol=1e-4, atol=1e-5, msg=name)


def test_context_batch_must_divide_the_action_batch():
    expert, (actions, timesteps), context = _expert_and_inputs(False)

    with pytest.raises(ValueError, match="not a multiple of the context batch"):
        expert(actions[:5], timesteps[:5], **context)
