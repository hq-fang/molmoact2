from types import SimpleNamespace

import torch

from olmo.hf_model import inference


class _Graph:
    def __init__(self, static, output):
        self.static, self.output = static, output

    def replay(self):
        self.output.copy_(self.static.trajectory * 2)


def _manager(monkeypatch):
    captured = []

    def capture(fn, stream, after_warmup=None):
        captured.append(int(static[-1].trajectory.shape[0]))
        output = torch.zeros_like(static[-1].trajectory)
        return _Graph(static[-1], output), output

    static = []

    def clone(inputs):
        static.append(SimpleNamespace(trajectory=inputs.trajectory.clone()))
        return static[-1]

    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: SimpleNamespace(device=device))
    monkeypatch.setattr(inference, "_capture_cuda_graph", capture)
    monkeypatch.setattr(inference, "_clone_static_inputs", clone)
    monkeypatch.setattr(inference, "_copy_inputs_", lambda dst, src: dst.trajectory.copy_(src.trajectory))
    monkeypatch.setattr(inference, "_cuda_graph_key", lambda inputs, steps: (inputs.trajectory.shape, steps))
    return inference.ActionCudaGraphManager(model=None), captured


def _run(manager, length, value):
    out = manager.run_action_flow(SimpleNamespace(trajectory=torch.full((length,), float(value))), 10, None)
    assert out.tolist() == [2.0 * value] * length


def test_alternating_prompt_lengths_reuse_their_graphs(monkeypatch):
    manager, captured = _manager(monkeypatch)

    for value in range(3):
        for length in (5, 6, 7, 8):
            _run(manager, length, value)

    assert captured == [5, 6, 7, 8]


def test_the_graph_that_was_not_used_for_the_longest_time_is_dropped(monkeypatch):
    manager, captured = _manager(monkeypatch)

    for length in (5, 6, 7, 8, 5, 9, 5, 6):
        _run(manager, length, 1)

    assert captured == [5, 6, 7, 8, 9, 6]
    assert len(manager.action_flow_graphs) == 4
