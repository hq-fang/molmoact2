import os
import subprocess
import sys
import unittest


class ServerHfTransferTest(unittest.TestCase):
    def test_servers_enable_hf_transfer_unless_the_user_disabled_it(self) -> None:
        code = "import {}; from huggingface_hub import constants; print(constants.HF_HUB_ENABLE_HF_TRANSFER)"
        for module in ("examples.droid.host_server_droid", "examples.yam.host_server_yam"):
            for value, expected in ((None, "True"), ("0", "False")):
                with self.subTest(module=module, value=value):
                    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_ENABLE_HF_TRANSFER"}
                    if value is not None:
                        env["HF_HUB_ENABLE_HF_TRANSFER"] = value
                    out = subprocess.run(
                        [sys.executable, "-c", code.format(module)],
                        env=env, capture_output=True, text=True, check=True,
                    )
                    self.assertEqual(out.stdout.strip().splitlines()[-1], expected)


if __name__ == "__main__":
    unittest.main()
