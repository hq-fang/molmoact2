import json
from pathlib import Path

import pytest

from olmo.data.lerobot_wrapper import _resolve_depth_dataset_root
from scripts.generate_depth_annotation import default_output_root, resolve_dataset, setup_output_dataset


def test_default_output_root_uses_depth_root(monkeypatch, tmp_path: Path):
    dataset_root = tmp_path / "lerobot" / "owner" / "dataset"
    depth_root = tmp_path / "depth"
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(depth_root))

    assert (
        default_output_root(dataset_root, "owner/dataset", None)
        == depth_root / "owner" / "dataset"
    )


def test_default_output_root_falls_back_to_suffixed_neighbor(monkeypatch, tmp_path: Path):
    dataset_root = tmp_path / "lerobot" / "dataset"
    monkeypatch.delenv("LEROBOT_DEPTH_DATA_ROOT", raising=False)

    assert default_output_root(dataset_root, "dataset", None) == dataset_root.with_name("dataset_depth")


def test_default_output_root_honors_explicit_output_dir(monkeypatch, tmp_path: Path):
    dataset_root = tmp_path / "lerobot" / "dataset"
    output_root = tmp_path / "custom"
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(tmp_path / "depth"))

    assert default_output_root(dataset_root, "dataset", str(output_root)) == output_root.resolve()


def test_local_dataset_is_written_where_training_looks(monkeypatch, tmp_path: Path):
    dataset_root = tmp_path / "lerobot" / "owner" / "dataset"
    dataset_root.mkdir(parents=True)
    depth_root = tmp_path / "depth"
    monkeypatch.setenv("LEROBOT_DATA_ROOT", str(tmp_path / "lerobot"))
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(depth_root))

    location = resolve_dataset(str(dataset_root), None, None)

    assert location.repo_id == "owner/dataset"
    assert location.output_root == _resolve_depth_dataset_root(str(depth_root), "owner/dataset")


def test_local_dataset_outside_the_data_root_keeps_its_folder_name(monkeypatch, tmp_path: Path):
    dataset_root = tmp_path / "elsewhere" / "dataset"
    dataset_root.mkdir(parents=True)
    monkeypatch.setenv("LEROBOT_DATA_ROOT", str(tmp_path / "lerobot"))
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(tmp_path / "depth"))

    assert resolve_dataset(str(dataset_root), None, None).output_root == tmp_path / "depth" / "dataset"


def _dataset(root: Path) -> Path:
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"features": {}}), encoding="utf-8")
    return root


def _overwrite(dataset_root: Path, output_root: Path) -> None:
    setup_output_dataset(
        dataset_root,
        output_root,
        {"features": {}},
        "observation.images.image",
        grid_size=100,
        vae_image_size=320,
        threshold=0.996,
        depth_input_size=518,
        overwrite=True,
    )


def test_dataset_at_the_data_root_does_not_replace_the_depth_root(monkeypatch, tmp_path: Path):
    dataset_root = _dataset(tmp_path / "lerobot")
    sibling = tmp_path / "depth" / "owner" / "other" / "data"
    sibling.mkdir(parents=True)
    monkeypatch.setenv("LEROBOT_DATA_ROOT", str(dataset_root))
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(tmp_path / "depth"))

    location = resolve_dataset(str(dataset_root), None, None)
    _overwrite(location.root, location.output_root)
    _overwrite(location.root, location.output_root)

    assert location.output_root == tmp_path / "depth" / "lerobot"
    assert sibling.exists()


@pytest.mark.parametrize("output", ["lerobot/owner/dataset", "lerobot/owner/dataset/depth", "lerobot/owner", "lerobot", "depth", "."])
def test_dangerous_output_folders_are_refused(monkeypatch, tmp_path: Path, output: str):
    dataset_root = _dataset(tmp_path / "lerobot" / "owner" / "dataset")
    sibling = tmp_path / "depth" / "owner" / "other"
    sibling.mkdir(parents=True)
    monkeypatch.setenv("LEROBOT_DATA_ROOT", str(tmp_path / "lerobot"))
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(tmp_path / "depth"))

    with pytest.raises(ValueError, match="choose another --output-dir"):
        _overwrite(dataset_root, resolve_dataset(str(dataset_root), str(tmp_path / output), None).output_root)

    assert (dataset_root / "meta" / "info.json").exists()
    assert sibling.exists()
