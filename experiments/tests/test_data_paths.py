import os
import re
import subprocess
import sys
from pathlib import Path

import olmo.data

CODE = """
import olmo.data.dataset as d, olmo.data.molmo_hardcodes as h, olmo.data.spatial_datasets as s
import olmo.data.get_dataset as g
g.LLaVAVideo178K = lambda *a, **k: k["id_source"]
print(d.WEB_DATA_HOME, h.PIXMO_IMAGES, repr(s.SPATIAL_DATA_HOME), g.get_dataset_by_name("video_caps_human_baseline", "train"))
"""


def _run(tmp_path, **env):
    result = subprocess.run(
        [sys.executable, "-c", CODE],
        capture_output=True,
        text=True,
        env={**{k: v for k, v in os.environ.items() if k not in ("SPATIAL_DATA_HOME", "WEB_DATA_HOME", "PIXMO_IMAGE_DIR")},
             "MOLMO_DATA_DIR": str(tmp_path), **env},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout.split()


def test_data_paths_follow_the_environment(tmp_path):
    web, images, spatial, captions = _run(tmp_path)

    assert web == f"{tmp_path}/torch_datasets/webolmo"
    assert images == f"{tmp_path}/torch_datasets/pixmo_images"
    assert spatial == "''"
    assert captions == f"{tmp_path}/video_datasets/video_captions/llava_baseline_caps_36k.parquet"
    assert _run(tmp_path, SPATIAL_DATA_HOME="/spatial", WEB_DATA_HOME="/web")[::2] == ["/web", "'/spatial'"]


def test_data_code_has_no_internal_mount_paths():
    for path in Path(olmo.data.__path__[0]).glob("*.py"):
        code = "\n".join(line.split("#", 1)[0] for line in path.read_text(encoding="utf-8").splitlines())
        code = re.sub(r'""".*?"""', "", code, flags=re.DOTALL)
        assert "/weka/" not in code, path.name
