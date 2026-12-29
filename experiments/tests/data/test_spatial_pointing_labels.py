import json

import numpy as np
import pytest

from olmo.data import spatial_datasets
from olmo.data.spatial_datasets import RefSpatialPoint, RoboPoint
from olmo.models.molmo.data_formatter import DataFormatter

ROBOPOINT_FORMAT = (
    " Your answer should be formatted as a list of tuples, i.e. [(x1, y1), (x2, y2), ...], where each tuple "
    "contains the x and y coordinates of a point satisfying the conditions above. The coordinates should be "
    "between 0 and 1, indicating the normalized pixel locations of the points in the image."
)


def _row(question, answer, **kwargs):
    return dict(conversations=[dict(value=question), dict(value=answer)], **kwargs)


def _example(cls, row, tmp_path, monkeypatch, rng=None, **kwargs):
    monkeypatch.setattr(spatial_datasets, "SPATIAL_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(cls, "PATH", str(tmp_path))
    if cls is RoboPoint:
        path = tmp_path / "robopoint_1432k.json"
    else:
        path = tmp_path / "2D" / "choice_qa.json"
        path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps([row]))
    return cls("train", **kwargs).get(0, rng or np.random.RandomState(0))


def _conversation(example):
    formatter = DataFormatter(
        prompt_templates="uber_model_v2", message_format="qwen3", system_prompt="demo_or_style_v2",
        pointing_format="html-v2")
    example = dict(example, image=np.zeros((480, 640, 3), np.uint8))
    return formatter(example, True, False, np.random.RandomState(0))[0]


def test_robopoint_prompt_is_the_original_question(tmp_path, monkeypatch):
    question = "The image features an item encircled by a red rectangle. Locate several spots to the left of the item."
    row = _row("<image>\n" + question + ROBOPOINT_FORMAT, "[(0.25, 0.5)]", id="a_left", image="a.png")

    prompt, answer = _conversation(_example(RoboPoint, row, tmp_path, monkeypatch, task_type="pointing"))

    assert question in prompt
    assert "above" not in prompt and "tuples" not in prompt
    assert "250 500" in answer


def test_robopoint_detection_names_the_object(tmp_path, monkeypatch):
    question = "<image>\nFind all instances of ski pole. Format the result as a list of tuples, i.e. [(x1, y1, w1, h1)]."
    # Centre, width and height; the second box ends a rounding error outside of the image
    row = _row(question, "[(0.5, 0.6, 0.2, 0.4), (0.95, 0.5, 0.11, 0.2)]", id="a", image="a.png")

    example = _example(RoboPoint, row, tmp_path, monkeypatch, task_type="detection")

    assert example["label"] == "ski pole"
    np.testing.assert_allclose(example["boxes"], [[40, 40, 60, 80], [89.5, 40, 100, 60]], rtol=1e-5)


def test_robopoint_flat_box_is_a_text_answer(tmp_path, monkeypatch):
    row = _row("<image>\nGive the box of the red cup.", "[0.1, 0.2, 0.3, 0.4]", id="a", image="a.png")

    example = _example(RoboPoint, row, tmp_path, monkeypatch)

    assert example["question"] == "Give the box of the red cup."
    assert example["answer"] == "[0.1, 0.2, 0.3, 0.4]"
    assert example["style"] == "user_qa"


def test_robopoint_text_question_without_an_image(tmp_path, monkeypatch):
    row = _row("What is a customer segment?", "A group of customers.", id="a", model="")

    example = _example(RoboPoint, row, tmp_path, monkeypatch, task_type="qa")

    assert "image" not in example
    formatter = DataFormatter(prompt_templates="uber_model_v2", message_format="qwen3", system_prompt="demo_or_style_v2")
    prompt, answer = formatter(example, True, False, np.random.RandomState(0))[0]
    assert "What is a customer segment?" in prompt and "A group of customers." in answer


@pytest.mark.parametrize(("question", "answer", "expected", "label"), [
    (
        "Which point is farther to the camera? (A) (0.337, 0.394) (B) (0.650, 0.995)", "(A) (0.337, 0.394)",
        "Which point is farther to the camera? (A) (0.337, 0.394) (B) (0.650, 0.995)", "farther point",
    ),
    (
        "Is point (0.427, 0.672) closer or farther from the camera than point (0.081, 0.498)? (A) farther (B) closer",
        "(A) Point (0.427, 0.672) is positioned farther from the camera compared to point (0.081, 0.498).",
        "Which point is farther from the camera, (0.427, 0.672) or (0.081, 0.498)?", "farther point",
    ),
    (
        "Considering the positions of point (0.404, 0.232) and point (0.545, 0.805), is point (0.404, 0.232) "
        "closer or farther from the camera than point (0.545, 0.805)? (A) farther (B) closer",
        "(B) Point (0.404, 0.232).",
        "Which point is closer to the camera, (0.404, 0.232) or (0.545, 0.805)?", "closer point",
    ),
])
def test_refspatial_prompt_agrees_with_the_answer(question, answer, expected, label, tmp_path, monkeypatch):
    row = _row(question, answer, id="a", image=["a.png"])

    example = _example(RefSpatialPoint, row, tmp_path, monkeypatch, subset="2D")

    assert example["question"] == expected
    assert example["label"] == label
    prompt, _ = _conversation(example)
    assert expected in prompt


def test_refspatial_answer_has_no_fixed_place_in_the_question(tmp_path, monkeypatch):
    question = "Is point (0.427, 0.672) closer or farther from the camera than point (0.081, 0.498)? (A) farther (B) closer"
    row = _row(question, "(A) Point (0.427, 0.672).", id="a", image=["a.png"])
    rng = np.random.RandomState(0)

    examples = [_example(RefSpatialPoint, row, tmp_path, monkeypatch, rng=rng, subset="2D") for _ in range(20)]

    assert {example["question"] for example in examples} == {
        "Which point is farther from the camera, (0.427, 0.672) or (0.081, 0.498)?",
        "Which point is farther from the camera, (0.081, 0.498) or (0.427, 0.672)?",
    }
    assert all(example["points"].round(1).tolist() == examples[0]["points"].round(1).tolist() for example in examples)
