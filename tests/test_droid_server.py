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

    def test_policy_uses_the_checkpoint_code_unchanged(self) -> None:
        for server in (host_server_droid, host_server_yam):
            with self.subTest(server=server.__name__), tempfile.TemporaryDirectory() as root:
                modeling = Path(root, "modeling_molmoact2.py")
                modeling.write_text("dtype=torch.float32,\n")
                with (
                    mock.patch.object(server, "snapshot_download", return_value=root),
                    mock.patch.object(server, "AutoProcessor"),
                    mock.patch.object(server, "AutoModelForImageTextToText") as auto_model,
                ):
                    auto_model.from_pretrained.return_value = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
                    policy = server.Policy("repo", "cpu", torch.bfloat16)

                self.assertEqual(modeling.read_text(), "dtype=torch.float32,\n")
                self.assertNotIn("_move_inputs_to_device", vars(policy.model))


if __name__ == "__main__":
    unittest.main()
