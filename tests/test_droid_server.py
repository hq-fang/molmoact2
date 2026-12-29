import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from examples.droid import host_server_droid
from examples.droid.host_server_droid import Policy
from examples.yam import host_server_yam


class _RecordingModel:
    def __init__(self) -> None:
        self.kwargs = None

    def predict_action(self, **kwargs):
        if "action_mode" in kwargs:
            raise TypeError("unexpected keyword argument 'action_mode'")
        self.kwargs = kwargs
        return SimpleNamespace(actions=np.zeros((1, 15, 8), dtype=np.float32))


def _load_policy(server, snapshot):
    with (
        mock.patch.object(server, "snapshot_download", return_value=str(snapshot)),
        mock.patch.object(server, "AutoProcessor"),
        mock.patch.object(server, "AutoModelForImageTextToText") as auto_model,
    ):
        auto_model.from_pretrained.return_value = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
        return server.Policy("repo", "cpu", torch.bfloat16)


class DroidServerTest(unittest.TestCase):
    def test_policy_selects_continuous_inference_mode(self) -> None:
        model = _RecordingModel()
        policy = object.__new__(Policy)
        policy.processor = object()
        policy.model = model
        policy._lock = threading.Lock()

        image = np.zeros((16, 16, 3), dtype=np.uint8)
        actions = policy.predict(
            external_cam=image,
            wrist_cam=image,
            instruction="pick up the object",
            state=np.zeros(8, dtype=np.float32),
        )

        self.assertEqual(actions.shape, (15, 8))
        self.assertEqual(model.kwargs["inference_action_mode"], "continuous")
        self.assertNotIn("action_mode", model.kwargs)

    def test_policy_leaves_the_checkpoint_code_on_disk_alone(self) -> None:
        # The lines that the servers used to rewrite, in the snapshot and in the default modules cache.
        source = (
            "        trajectory = torch.randn(\n"
            "            device=device,\n            dtype=torch.float32,\n            generator=generator,\n        )\n"
            "        return value.detach().cpu().numpy().astype(np.float32, copy=False)\n"
        )
        for server in (host_server_droid, host_server_yam):
            with self.subTest(server=server.__name__), tempfile.TemporaryDirectory() as root:
                snapshot = Path(root, "snapshot")
                cached = Path(root, ".cache/huggingface/modules/transformers_modules/snapshot")
                files = [folder / "modeling_molmoact2.py" for folder in (snapshot, cached)]
                for file in files:
                    file.parent.mkdir(parents=True)
                    file.write_text(source)
                with mock.patch.dict(os.environ, {"HOME": root}):
                    _load_policy(server, snapshot)
                for file in files:
                    self.assertEqual(file.read_text(), source)

    def test_policy_keeps_the_input_handling_of_the_model(self) -> None:
        for server in (host_server_droid, host_server_yam):
            with self.subTest(server=server.__name__), tempfile.TemporaryDirectory() as root:
                policy = _load_policy(server, root)
                self.assertNotIn("_move_inputs_to_device", vars(policy.model))


if __name__ == "__main__":
    unittest.main()
