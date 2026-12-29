import json
import random
import tarfile
import zipfile

import datasets
import numpy as np
import pytest

from launch_scripts.sft import get_training_mixture
from olmo.data import academic_video_track_datasets, molmo2_datasets, molmo2_video_track_datasets, utils
from olmo.data.dataset import Dataset
from olmo.data.get_dataset import (
    MOLMO2_VIDEO_DATASETS, get_dataset_by_name, get_dataset_class_by_name
)
from olmo.data.video_loader import VideoFrames
from olmo.models.molmo.data_formatter import DataFormatter
from scripts.download_datasets import DATASET_GROUPS


@pytest.fixture(autouse=True)
def _data_dir(monkeypatch):
    monkeypatch.setenv("MOLMO_DATA_DIR", "/unused/molmo-data")


def _mixture_names(mixture):
    return [dataset.dataset_name for group in get_training_mixture(mixture) for dataset in group.datasets]


@pytest.mark.parametrize("mixture", ["molmo2", "molmo2_embodied_spatial_mix_50", "spatial-all-v4"])
def test_mixture_names_resolve(mixture):
    for name in _mixture_names(mixture):
        assert issubclass(get_dataset_class_by_name(name), Dataset), name


@pytest.mark.parametrize("group", ["video_tracking", "video_pointing"])
def test_download_group_names_resolve(group):
    for name in DATASET_GROUPS[group]:
        assert issubclass(get_dataset_class_by_name(name), Dataset), name


def test_public_video_datasets_can_be_downloaded():
    for name in MOLMO2_VIDEO_DATASETS:
        download = get_dataset_class_by_name(name).download
        assert download.__func__ is not Dataset.download.__func__, name


@pytest.mark.parametrize("cls", [
    molmo2_video_track_datasets.Molmo2VideoTrackInstruction, molmo2_video_track_datasets.Molmo2VideoTrack])
def test_track_download_visits_each_video_source_once(cls, monkeypatch):
    rows = datasets.Dataset.from_list([
        dict(video="v", clip="v_0", fps=6, video_dataset="mose", start_frame=0, end_frame=5)])
    monkeypatch.setattr(molmo2_video_track_datasets, "_load_hf_dataset", lambda *args, **kwargs: rows)
    seen = {}
    for name, source in molmo2_video_track_datasets.get_video_source(cls.SOURCES).items():
        monkeypatch.setattr(source, "download", lambda clips, n_procs, split, name=name: seen.update({name: clips}))
    cls.download(n_procs=1)
    assert sorted(seen) == sorted(cls.SOURCES)
    assert list(seen["mose"]) == ["v_0"]


@pytest.mark.parametrize("name", ["TNL2K", "WebUAV", "GOT10k", "VastTrack"])
def test_missing_archive_is_named(name, tmp_path, monkeypatch, caplog):
    cls = getattr(academic_video_track_datasets, name)
    monkeypatch.setattr(cls, "VIDEO_HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="Missing"):
        cls.download()
    assert cls.MANUAL_DOWNLOAD_INSTRUCTION in caplog.text


@pytest.mark.parametrize("task", ["track", "ground", "single_point_track"])
def test_tracking_example_is_formatted(task, tmp_path, monkeypatch):
    cls = get_dataset_class_by_name(f"mevis_{task}")
    monkeypatch.setattr(cls, "LOCAL_DIR", str(tmp_path / "tracking"))
    monkeypatch.setattr(cls, "VIDEO_HOME", str(tmp_path / "videos"))
    frames = [
        dict(frame=frame, time=frame / 6, points=[dict(id="7", point=[10.0 + frame, 20.0], occluded=False)])
        for frame in (0, 6, 12)
    ]
    datasets.Dataset.from_list([
        dict(id="a", video="clip", expression="the red car", fps=6, sampling_fps=1, width=100, height=50,
             mask_id=["7"], frame_trajectories=frames)
    ]).save_to_disk(cls._get_local_dir(task, "train"))

    dataset = get_dataset_by_name(f"mevis_{task}", "train")
    example = dataset.get(0, np.random.RandomState(0))

    assert len(dataset) == 1
    assert example["video"] == str(tmp_path / "videos" / "train" / "videos" / "clip.mp4")
    assert example["metadata"]["sampler_overrides"]["candidate_sampling_fps"] == [1, 2, 3, 6]
    example["video"] = VideoFrames(np.zeros((3, 50, 100, 3), np.uint8), np.arange(3.0), target_fps=1)
    # `single_point_track` draws the frame of the given point with `random`; not the last one here
    random.seed(0)
    formatter = DataFormatter(
        prompt_templates="uber_model_v2", message_format="qwen3", system_prompt="demo_or_style_v2",
        pointing_format="html-v2")
    (prompt, answer), = formatter(example, True, False, np.random.RandomState(0))[0]
    assert "the red car" in prompt
    assert "the red car" in answer
    # `track` answers with every sampled frame, `ground` with the first and the last one, and
    # `single_point_track` with the frames after the one that the prompt gives the point for
    given = [time for time in range(3) if task == "single_point_track" and f'"{time}.0 ' in prompt]
    expected = {"track": [0, 1, 2], "ground": [0, 2]}.get(task) or list(range(given[0] + 1, 3))
    assert [time for time in range(3) if f"{time}.0 1 " in answer] == expected


def _koala_download(tmp_path, monkeypatch, members):
    archive = tmp_path / "koala_meta.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, content in members.items():
            zf.writestr(name, content)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kwargs: str(archive))
    monkeypatch.setattr(molmo2_datasets, "VIDEO_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(molmo2_datasets, "_KOALA_META_DIR", str(tmp_path / "koala_meta"))
    monkeypatch.setattr(molmo2_datasets, "_koala_yt_to_filename", None)
    return archive


def test_koala_archive_installs_only_its_metadata(tmp_path, monkeypatch):
    cache = tmp_path / ".molmo2_indices" / "youtube_cc.pkl"
    cache.parent.mkdir()
    cache.write_bytes(b"ours")
    archive = _koala_download(tmp_path, monkeypatch, {
        "meta/clip_0.json": json.dumps(dict(url="https://www.youtube.com/watch?v=abc")),
        "meta/index.pkl": "foreign",
        "meta/../.molmo2_indices/youtube_cc.pkl": "foreign",
        ".molmo2_indices/youtube_cc.pkl": "foreign",
        "molmo2_preprocessed.pkl": "foreign",
    })

    assert molmo2_datasets._get_koala_lookup() == {"abc": "clip_0"}

    assert cache.read_bytes() == b"ours"
    assert not archive.exists()
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == [
        ".molmo2_indices/youtube_cc.pkl", "koala_meta/clip_0.json"]


@pytest.mark.parametrize("members", [
    {"other/clip_0.json": "{}"}, {"meta/clip_0.json": "{}", "meta/clip_1.json": "not json"}])
def test_bad_koala_archive_installs_nothing(tmp_path, monkeypatch, members):
    archive = _koala_download(tmp_path, monkeypatch, members)
    with pytest.raises(ValueError):
        molmo2_datasets._download_koala_meta()
    assert list(tmp_path.iterdir()) == [archive]


@pytest.mark.parametrize(("name", "archives"), [
    ("TNL2K", ["TNL2k_train_subset_p1.zip", "TNL2k_train_subset_p13.zip"]), ("VastTrack", ["part-1.zip", "part-82.zip"])])
def test_every_archive_of_a_dataset_is_extracted(name, archives, tmp_path, monkeypatch):
    cls = getattr(academic_video_track_datasets, name)
    monkeypatch.setattr(cls, "VIDEO_HOME", str(tmp_path))
    monkeypatch.setattr(cls, "_load_all_dataset_and_fps", lambda *args, **kwargs: {})
    (tmp_path / "zip_files").mkdir()
    for archive in archives:
        with zipfile.ZipFile(tmp_path / "zip_files" / archive, "w") as zf:
            zf.writestr(f"{archive}/00001.jpg", "frame")
    cls.download()
    assert sorted(path.name for path in (tmp_path / "train").iterdir()) == sorted(archives)


def test_cleanup_removes_only_its_own_videos(tmp_path, monkeypatch):
    source = molmo2_video_track_datasets.MOSESource
    monkeypatch.setattr(source, "VIDEO_HOME", str(tmp_path))
    monkeypatch.setattr(source, "_prepare_annotation_dir", lambda *args: None)
    (tmp_path / "MOSE_release" / "train" / "JPEGImages" / "new").mkdir(parents=True)
    own = tmp_path / "full_videos" / "train" / "own.mp4"
    own.parent.mkdir(parents=True)
    own.touch()
    monkeypatch.setattr(source, "_create_videos", lambda items, n: [open(i["output_path"], "w").close() for i in items])
    monkeypatch.setattr(source, "_create_clips", lambda items, n: None)
    source.download({"new": 6})
    assert list(own.parent.iterdir()) == [own]


def test_video_name_that_leads_out_of_the_folder_is_refused(tmp_path, monkeypatch):
    item = dict(frames_dir=str(tmp_path), output_path=str(tmp_path / "home" / "videos" / "../../video.mp4"), fps=6)
    for cls, name in [(academic_video_track_datasets.TNL2K, "_create_videos"),
                      (molmo2_video_track_datasets.MOSESource, "_create_videos"),
                      (molmo2_video_track_datasets.MOSESource, "_create_clips")]:
        monkeypatch.setattr(cls, "VIDEO_HOME", str(tmp_path / "home"))
        with pytest.raises(ValueError, match="leads out of"):
            getattr(cls, name)([item])


def test_frames_are_not_written_outside_of_the_folder(tmp_path, monkeypatch):
    for cls in (academic_video_track_datasets.ViCaS, molmo2_video_track_datasets.SAVSource):
        monkeypatch.setattr(cls, "VIDEO_HOME", str(tmp_path / "home"))
        with pytest.raises(ValueError, match="leads out of"):
            cls._extract_videos_to_frames([dict(video_path="video.mp4", out_folder=str(tmp_path / "frames"))])


def test_masks_are_not_written_through_a_link(tmp_path, monkeypatch):
    home, outside = tmp_path / "MeViS", tmp_path / "outside"
    masks = home / "valid_u" / "MasksRLE"
    for folder in (masks, outside, home / "MeViS_release" / "valid_u"):
        folder.mkdir(parents=True)
    (home / "MeViS_release" / "valid_u" / "mask_dict.json").write_text('{"7": ["rle"]}')
    monkeypatch.setattr(academic_video_track_datasets.Mevis, "VIDEO_HOME", str(home))

    def precompute(video):
        rows = [dict(video=video, qid="query", anno_id=[7])] * 793
        monkeypatch.setattr(academic_video_track_datasets, "_load_hf_dataset", lambda *args, **kwargs: rows)
        academic_video_track_datasets.Mevis._precompute_gt_masks_for_split("valid_u")

    (masks / "manual").symlink_to(outside)
    # An archive cannot add a second link that leads there
    with tarfile.open(tmp_path / "a.tar", "w") as tar:
        link = tarfile.TarInfo("video")
        link.type, link.linkname = tarfile.SYMTYPE, "manual"
        tar.addfile(link)
    with pytest.raises(ValueError, match="'video', which is a link"):
        utils.extract_tar(str(tmp_path / "a.tar"), str(masks))
    assert [path.name for path in masks.iterdir()] == ["manual"]

    (masks / "video").symlink_to("manual")
    for name in ("manual", "video"):
        with pytest.raises(ValueError, match="leads out of"):
            precompute(name)
    assert list(outside.iterdir()) == []
    precompute("other")
    assert json.loads((masks / "other" / "query.json").read_text()) == {"0": ["rle"]}
