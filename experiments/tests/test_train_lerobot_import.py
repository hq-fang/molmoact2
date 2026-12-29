import subprocess
import sys


def test_train_lerobot_imports_without_debugpy():
    code = "import sys; sys.modules['debugpy'] = None; import launch_scripts.train_lerobot"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr[-2000:]
