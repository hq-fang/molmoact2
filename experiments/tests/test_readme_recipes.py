"""Every `train_lerobot.py` command in the README must pass the checks the trainer runs on its arguments."""
import re
import shlex
import sys
from pathlib import Path

import pytest

from launch_scripts import train_lerobot
from launch_scripts.data_mixtures import MOLMOACT2_LEROBOT_MIXTURES

README = Path(__file__).resolve().parents[1] / "README.md"
SCRIPT = "launch_scripts/train_lerobot.py"
# These commands load multimodal data next to the robot data, and no built-in mixture has a multimodal part yet.
NEED_MULTIMODAL_MIXTURE = {"molmoact2-posttrain", "molmoact2-posttrain-depth"}


class _PlanAccepted(Exception):
    """Raised in place of the first step after the argument and data-plan checks."""


def _readme_recipes():
    recipes = []
    for block in re.findall(r"```bash\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL):
        if SCRIPT not in block:
            continue
        name = re.search(r'EXP_NAME="([^"]+)"', block).group(1)
        command = block.replace("\\\n", " ").split(SCRIPT, 1)[1]
        marks = ()
        if name in NEED_MULTIMODAL_MIXTURE:
            marks = pytest.mark.xfail(raises=ValueError, strict=True, reason="no built-in mixture has a VLM subset")
        recipes.append(pytest.param(shlex.split(command), id=name, marks=marks))
    return recipes


def test_readme_has_training_recipes():
    assert len(_readme_recipes()) >= 8


@pytest.mark.parametrize("argv", _readme_recipes())
def test_readme_recipe_passes_plan_checks(argv, monkeypatch):
    def accept(_args):
        raise _PlanAccepted

    monkeypatch.setitem(MOLMOACT2_LEROBOT_MIXTURES, "my_robot", MOLMOACT2_LEROBOT_MIXTURES["libero"])
    monkeypatch.setattr(train_lerobot, "prepare_torchrun_environment", lambda: None)
    monkeypatch.setattr(train_lerobot, "_set_lerobot_environment_from_args", accept)
    monkeypatch.setattr(sys, "argv", [SCRIPT, *argv])

    with pytest.raises(_PlanAccepted):
        train_lerobot.main()
