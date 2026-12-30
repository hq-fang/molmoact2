from contextlib import nullcontext
from types import SimpleNamespace

import torch

from olmo.hf_model import inference
from olmo.hf_model.modeling_molmoact2 import ActionCudaGraphManager, DepthDecodeCudaGraphManager


def test_cuda_graph_capture_makes_its_own_weight_casts(monkeypatch):
    stream = SimpleNamespace(device=torch.device("cpu"), wait_stream=lambda other: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: object())
    monkeypatch.setattr(torch.cuda, "graph", lambda graph, stream: nullcontext())
    linear = torch.nn.Linear(1, 1, bias=False)
    linear.weight.data.fill_(1)
    inputs = torch.ones(1, 1)

    # A new weight value shows whether a bf16 copy made earlier is used again.
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        _, output = inference._capture_cuda_graph(
            lambda: linear(inputs),
            stream,
            after_warmup=lambda: linear.weight.data.fill_(2),
        )
        linear.weight.data.fill_(3)
        outside = linear(inputs)

    assert output.item() == 2
    assert outside.item() == 3


class _FakeStream:
    def __init__(self, device=None):
        self.device = device
        self.workspace = None

    def wait_stream(self, other):
        pass


class _FakeGraph:
    """Follows the rule of torch 2.12 to 2.14: destroying a graph frees the workspace of its stream."""

    def replay(self):
        assert self.workspace["alive"]

    def __del__(self):
        if self.stream.workspace is not None:
            self.stream.workspace["alive"] = False
            self.stream.workspace = None


def _fake_cuda(monkeypatch):
    default_stream = _FakeStream()

    def graph(graph, stream=default_stream):
        if stream.workspace is None:
            stream.workspace = {"alive": True}
        graph.stream, graph.workspace = stream, stream.workspace
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: default_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(inference, "_cuda_graph_key", lambda inputs, steps: inputs.key)
    monkeypatch.setattr(inference, "_clone_static_inputs", lambda inputs: inputs)
    monkeypatch.setattr(inference, "_copy_inputs_", lambda static_inputs, inputs: None)


def _run(manager, key):
    inputs = SimpleNamespace(key=key, trajectory=torch.zeros(1))
    manager.run_action_flow(inputs, 1, lambda static_inputs, steps: static_inputs.trajectory + 1)


def test_dropping_the_oldest_graph_leaves_the_others_their_workspace(monkeypatch):
    _fake_cuda(monkeypatch)
    manager = ActionCudaGraphManager(None)

    for key in "abcdebcdeab":
        _run(manager, key)


def test_dropping_the_graphs_of_one_manager_keeps_those_of_another(monkeypatch):
    _fake_cuda(monkeypatch)
    first, second = ActionCudaGraphManager(None), ActionCudaGraphManager(None)

    _run(first, "a")
    for key in "abcde":
        _run(second, key)
    _run(first, "a")


def test_new_decode_graphs_are_captured_after_the_old_ones_are_dropped(monkeypatch):
    manager = DepthDecodeCudaGraphManager(SimpleNamespace(model=None))
    manager.graph = SimpleNamespace(cache_key="old")
    seen = []
    monkeypatch.setattr(manager, "_depth_decode_key", lambda *args: "new")
    monkeypatch.setattr(manager, "_build_depth_decode_graph", lambda *args, **kwargs: seen.append(manager.graph))

    manager._get_depth_decode_graph(None, past_length=0, attention_bias=None)

    assert seen == [None]
