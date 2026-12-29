import json
import os
import sys
from pathlib import Path

import pytest

from olmo.data.lerobot_wrapper import _resolve_depth_dataset_root
from scripts import generate_depth_annotation as script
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


def _setup(dataset_root: Path, output_root: Path) -> None:
    setup_output_dataset(
        dataset_root,
        output_root,
        {"features": {}},
        "observation.images.image",
        grid_size=100,
        vae_image_size=320,
        threshold=0.996,
        depth_input_size=518,
    )


def test_dataset_at_the_data_root_does_not_replace_the_depth_root(monkeypatch, tmp_path: Path):
    dataset_root = _dataset(tmp_path / "lerobot")
    sibling = tmp_path / "depth" / "owner" / "other" / "data"
    sibling.mkdir(parents=True)
    monkeypatch.setenv("LEROBOT_DATA_ROOT", str(dataset_root))
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(tmp_path / "depth"))

    location = resolve_dataset(str(dataset_root), None, None)
    _setup(location.root, location.output_root)
    _setup(location.root, location.output_root)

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
        _setup(dataset_root, resolve_dataset(str(dataset_root), str(tmp_path / output), None).output_root)

    assert (dataset_root / "meta" / "info.json").exists()
    assert sibling.exists()


def _annotatable(root: Path, files: list[str]) -> Path:
    info = {"features": {"image": {"dtype": "image"}}}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    for name in files:
        path = root / "data" / "chunk-000" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return root


def test_overwrite_writes_files_again_and_deletes_nothing(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LEROBOT_DATA_ROOT", str(tmp_path / "lerobot"))
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(tmp_path / "depth"))
    monkeypatch.setattr(script, "resolve_checkpoint", lambda path, default: default)
    monkeypatch.setattr(script, "load_models", lambda *args: (None, None))
    run = 0

    def annotate(*, output_path, **kwargs):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(f"run {run}", encoding="utf-8")

    monkeypatch.setattr(script, "process_parquet_file", annotate)

    def annotate_dataset(root: Path, *args: str) -> None:
        nonlocal run
        run += 1
        monkeypatch.setattr(
            sys, "argv", ["generate_depth_annotation.py", str(root), "--camera-key", "image", "--overwrite", *args])
        script.main()

    # `owner` lies outside of the data root, so its annotation goes to the folder that holds the one of `owner/nested`
    outer = _annotatable(tmp_path / "elsewhere" / "owner", ["file-000.parquet", "file-001.parquet"])
    nested = _annotatable(tmp_path / "lerobot" / "owner" / "nested", ["file-000.parquet"])
    annotate_dataset(outer)
    annotate_dataset(nested)
    foreign = tmp_path / "depth" / "owner" / "notes" / "result.txt"
    foreign.parent.mkdir()
    foreign.write_text("keep", encoding="utf-8")
    annotate_dataset(outer, "--max-files", "1")

    data = tmp_path / "depth" / "owner" / "data" / "chunk-000"
    assert (data / "file-000.parquet").read_text(encoding="utf-8") == "run 3"
    assert (data / "file-001.parquet").read_text(encoding="utf-8") == "run 1"
    nested_file = tmp_path / "depth" / "owner" / "nested" / "data" / "chunk-000" / "file-000.parquet"
    assert nested_file.read_text(encoding="utf-8") == "run 2"
    assert foreign.read_text(encoding="utf-8") == "keep"


def test_overwrite_keeps_the_data_of_a_foreign_output_folder(tmp_path: Path):
    dataset_root = _dataset(tmp_path / "dataset")
    foreign = _annotatable(tmp_path / "foreign", ["file-000.parquet"])
    _setup(dataset_root, foreign)
    assert (foreign / "data" / "chunk-000" / "file-000.parquet").exists()


@pytest.mark.parametrize("source", ["elsewhere/owner", "depth/external/owner"])
def test_output_folder_does_not_lead_into_another_source(monkeypatch, tmp_path: Path, source: str):
    monkeypatch.setenv("LEROBOT_DATA_ROOT", str(tmp_path / "lerobot"))
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(tmp_path / "depth"))
    first = _dataset(tmp_path / source)
    (first / "videos").mkdir()
    _setup(first, tmp_path / "depth" / "owner")
    assert (tmp_path / "depth" / "owner" / "videos").is_symlink()

    for name in ("videos", "videos/nested"):
        second = _dataset(tmp_path / "lerobot" / "owner" / name)
        for output_dir in (None, str(tmp_path / "depth" / "owner" / name)):
            with pytest.raises(ValueError, match="is a link to"):
                resolve_dataset(str(second), output_dir, None)
    assert list((first / "videos").iterdir()) == []


@pytest.mark.parametrize("folder", ["videos", "data/chunk-000", "meta"])
def test_output_folder_inside_another_dataset_is_refused(tmp_path: Path, folder: str):
    other = _dataset(tmp_path / "other")
    before = (other / "meta" / "info.json").read_text(encoding="utf-8")
    (other / folder).mkdir(parents=True, exist_ok=True)
    (tmp_path / "link").symlink_to(other / folder)
    dataset_root = _dataset(tmp_path / "dataset")
    for output_dir in (other / folder, other / folder / "new", tmp_path / "link"):
        with pytest.raises(ValueError, match="lies inside the dataset"):
            _setup(dataset_root, resolve_dataset(str(dataset_root), str(output_dir), None).output_root)
    assert (other / "meta" / "info.json").read_text(encoding="utf-8") == before
    assert [path.name for path in other.rglob("*") if path.is_file()] == ["info.json"]


def test_files_that_are_hard_links_are_replaced(tmp_path: Path):
    dataset_root = _dataset(tmp_path / "dataset")
    outside = tmp_path / "info.json"
    outside.write_text("keep", encoding="utf-8")
    (tmp_path / "output" / "meta").mkdir(parents=True)
    os.link(outside, tmp_path / "output" / "meta" / "info.json")
    _setup(dataset_root, tmp_path / "output")
    assert outside.read_text(encoding="utf-8") == "keep"
    assert "depth_codes" in json.loads((tmp_path / "output" / "meta" / "info.json").read_text())["features"]
    assert sorted(path.name for path in (tmp_path / "output").rglob("*")) == ["info.json", "meta"]


def test_depth_root_can_be_a_link(monkeypatch, tmp_path: Path):
    (tmp_path / "disk").mkdir()
    (tmp_path / "depth").symlink_to(tmp_path / "disk")
    monkeypatch.setenv("LEROBOT_DEPTH_DATA_ROOT", str(tmp_path / "depth"))
    dataset_root = _dataset(tmp_path / "dataset")
    _setup(dataset_root, resolve_dataset(str(dataset_root), None, None).output_root)
    assert (tmp_path / "disk" / "dataset" / "meta" / "info.json").exists()


@pytest.mark.parametrize("link", ["meta", "meta/info.json", "data", "data/chunk-000/file-000.parquet", "README.md"])
def test_links_in_the_output_folder_are_not_written_through(tmp_path: Path, link: str):
    dataset_root = _dataset(tmp_path / "dataset")
    outside = tmp_path / "outside"
    if link in ("meta", "data"):
        outside.mkdir()
    else:
        outside.write_text("keep", encoding="utf-8")
    path = tmp_path / "output" / link
    path.parent.mkdir(parents=True)
    path.symlink_to(outside)

    with pytest.raises(ValueError, match="is a link to"):
        _setup(dataset_root, tmp_path / "output")

    assert list(outside.iterdir()) == [] if outside.is_dir() else outside.read_text(encoding="utf-8") == "keep"
