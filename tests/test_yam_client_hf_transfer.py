import os
import subprocess
import sys
import unittest
from pathlib import Path

YAM_FOLDER = Path(__file__).resolve().parents[1] / "examples" / "yam"


class YamClientHfTransferTest(unittest.TestCase):
    def test_client_enables_hf_transfer_unless_the_user_disabled_it(self) -> None:
        code = "import molmoact_client; from huggingface_hub import constants; print(constants.HF_HUB_ENABLE_HF_TRANSFER)"
        for value, expected in ((None, "True"), ("0", "False")):
            with self.subTest(value=value):
                env = {k: v for k, v in os.environ.items() if k != "HF_HUB_ENABLE_HF_TRANSFER"}
                if value is not None:
                    env["HF_HUB_ENABLE_HF_TRANSFER"] = value
                out = subprocess.run(
                    [sys.executable, "-c", code], cwd=YAM_FOLDER, env=env, capture_output=True, text=True, check=True
                )
                self.assertEqual(out.stdout.strip().splitlines()[-1], expected)


if __name__ == "__main__":
    unittest.main()
