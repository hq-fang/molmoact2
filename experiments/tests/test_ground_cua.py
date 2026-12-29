import json

import datasets

from olmo.data import pixmo_datasets


def test_load_splits_long_message_lists(tmp_path, monkeypatch):
    monkeypatch.setattr(pixmo_datasets, "WEB_DATA_HOME", str(tmp_path))
    (tmp_path / "GroundCUA").mkdir()
    examples = [{"image": "a.png", "question": f"q{i}", "answer": "x"} for i in range(5)]
    (tmp_path / "GroundCUA" / "formatted_data.json").write_text(json.dumps({"data": examples}))

    data = pixmo_datasets.GroundCUA(max_msg_per_screenshot=2).data

    questions = [[msg["question"] for msg in ex["message_list"]] for ex in data]
    assert max(len(q) for q in questions) == 2
    assert sorted(q for group in questions for q in group) == [f"q{i}" for i in range(5)]


def test_download_with_several_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(pixmo_datasets, "WEB_DATA_HOME", str(tmp_path))
    raw = datasets.Dataset.from_list(
        [{"image_path": f"missing_{i}.png", "bbox": [0, 0, 1, 1], "text": "t"} for i in range(3)]
    )
    datasets.DatasetDict({"train": raw}).save_to_disk(str(tmp_path / "GroundCUA"))

    pixmo_datasets.GroundCUA.download(n_procs=2)

    saved = json.loads((tmp_path / "GroundCUA" / "formatted_data.json").read_text())
    assert saved["data"] == []
