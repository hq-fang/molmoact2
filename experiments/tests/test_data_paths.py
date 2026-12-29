import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PATH_VARIABLES = ("SPATIAL_DATA_HOME", "WEB_DATA_HOME", "PIXMO_IMAGE_DIR")
PATHS = """
import olmo.data.dataset as d, olmo.data.molmo_hardcodes as h
import olmo.data.get_dataset as g
g.LLaVAVideo178K = lambda *a, **k: k["id_source"]
print(d.WEB_DATA_HOME, h.PIXMO_IMAGES, g.get_dataset_by_name("video_caps_human_baseline", "train"))
"""
SPATIAL = "from olmo.data.spatial_datasets import SAT; print(SAT.PATH)"


def _run(code, cwd, **env):
    base = {key: value for key, value in os.environ.items() if key not in PATH_VARIABLES}
    python_path = os.pathsep.join([str(REPO_ROOT), base.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=cwd,
        env={**base, "PYTHONPATH": python_path, "MOLMO_DATA_DIR": str(cwd), **env},
    )


def test_data_paths_follow_the_environment(tmp_path):
    default = _run(PATHS, tmp_path)
    assert default.returncode == 0, default.stderr[-2000:]
    assert default.stdout.split() == [
        f"{tmp_path}/torch_datasets/webolmo",
        f"{tmp_path}/torch_datasets/pixmo_images",
        f"{tmp_path}/video_datasets/video_captions/llava_baseline_caps_36k.parquet",
    ]
    assert _run(PATHS, tmp_path, WEB_DATA_HOME="/web").stdout.split()[0] == "/web"
    assert _run(SPATIAL, tmp_path, SPATIAL_DATA_HOME="/spatial").stdout.strip() == "/spatial/SAT"


def test_unset_spatial_home_never_reads_the_working_directory(tmp_path):
    (tmp_path / "SAT").mkdir()
    (tmp_path / "SAT" / "SAT_train.parquet").touch()

    result = _run("from olmo.data.spatial_datasets import SAT; SAT('train')", tmp_path)

    assert result.returncode != 0
    assert "ValueError: Set SPATIAL_DATA_HOME to the folder that contains 'SAT'." in result.stderr
