import json

import numpy as np
import pytest

from olmo.data import spatial_datasets
from olmo.data.spatial_datasets import SenseNovaSI, VSI590K, get_answer_idx_from_letter
from olmo.models.molmo.data_formatter import DataFormatter


@pytest.mark.parametrize(("answer", "expected"), [
    ("A", 0), ("C.", 2), ("D. chair", 3), ("(B)", 1), ("(B) chair", 1), (" B ", 1), ("A: left", 0),
    ("0.99", None), ("chair", None), ("Back", None), ("A chair", None), ("E", None), ("", None), (None, None),
])
def test_answer_letter(answer, expected):
    assert get_answer_idx_from_letter(answer, ["a", "b", "c", "d"]) == expected


def _example(cls, name, row, tmp_path, monkeypatch, **kwargs):
    monkeypatch.setattr(spatial_datasets, "SPATIAL_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(cls, "PATH", str(tmp_path))
    (tmp_path / name).write_text(json.dumps(row) + "\n")
    return cls("train", **kwargs).get(0, np.random.RandomState(0))


def _sensenova(question, answer, tmp_path, monkeypatch):
    row = dict(id="a", image=["a.jpg"], conversations=[dict(value=question), dict(value=answer)])
    example = _example(SenseNovaSI, "SenseNova-SI-800K.jsonl", row, tmp_path, monkeypatch)
    formatter = DataFormatter(prompt_templates="uber_model_v2", message_format="qwen3", system_prompt="demo_or_style_v2")
    example["image"] = [np.zeros((64, 64, 3), np.uint8)]
    return formatter(example, True, False, np.random.RandomState(0))[0]


def test_sensenova_open_question_keeps_its_answer(tmp_path, monkeypatch):
    prompt, answer = _sensenova(
        "<image> What is the closest distance from `chair` to the camera, expressed in meters?", "0.99",
        tmp_path, monkeypatch)
    assert "0.99" in answer
    assert "options" not in prompt.lower()


def test_sensenova_choice_keeps_its_letter(tmp_path, monkeypatch):
    prompt, answer = _sensenova(
        "<image> Where is the camera?\nA. left B. right C. front D. back\nAnswer with the option's letter.", "C. front",
        tmp_path, monkeypatch)
    assert "A. left B. right" in prompt
    assert "C" in answer


def test_vsi_answer_without_a_letter_stays_text(tmp_path, monkeypatch):
    row = dict(
        video="a.mp4", question_type="t",
        conversations=[dict(value="<image>\nWhich one?\nOptions:\nA. chair\nB. table"), dict(value="chair")])
    example = _example(VSI590K, "vsi_590k.jsonl", row, tmp_path, monkeypatch)
    assert example["message_list"][0]["answer"] == "chair"
