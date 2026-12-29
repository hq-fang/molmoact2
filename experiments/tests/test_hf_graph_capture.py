from contextlib import nullcontext
from types import SimpleNamespace

import torch

from olmo.hf_model import inference


def test_cuda_graph_capture_makes_its_own_weight_casts(monkeypatch):
    stream = SimpleNamespace(wait_stream=lambda other: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: object())
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: nullcontext())
    linear = torch.nn.Linear(1, 1, bias=False)
    linear.weight.data.fill_(1)
    inputs = torch.ones(1, 1)

    # A new weight value shows whether a bf16 copy made earlier is used again.
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        _, output = inference._capture_cuda_graph(
            lambda: linear(inputs),
            torch.device("cpu"),
            after_warmup=lambda: linear.weight.data.fill_(2),
        )
        linear.weight.data.fill_(3)
        outside = linear(inputs)

    assert output.item() == 2
    assert outside.item() == 3
