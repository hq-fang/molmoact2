import torch

from olmo.train.distributed_checkpointing import (
    UnshardStrategy,
    save_model_and_optim_state,
    unshard_checkpoint,
)


def test_unshard_in_chunks(tmp_path):
    model = torch.nn.Sequential(*[torch.nn.Linear(8, 8, bias=False) for _ in range(3)])
    save_model_and_optim_state(tmp_path / "sharded", model)

    tensor_bytes = 8 * 8 * 4
    path, _ = unshard_checkpoint(
        tmp_path / "sharded",
        tmp_path / "unsharded",
        optim=False,
        unshard_strategy=UnshardStrategy.chunks(2 * tensor_bytes),
        quiet=True,
    )

    chunks = [torch.load(file) for file in sorted(path.iterdir())]
    assert [len(chunk) for chunk in chunks] == [2, 1]
    merged = {key: value for chunk in chunks for key, value in chunk.items()}
    assert merged.keys() == model.state_dict().keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(merged[key], value)
