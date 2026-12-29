import inspect
import json
import random
import subprocess
import tarfile
import zipfile
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import pytest

from launch_scripts.sft import get_training_mixture
from olmo.data import academic_image_datasets, academic_video_datasets, academic_video_track_datasets
from olmo.data import dataset as dataset_module
from olmo.data import molmo2_datasets, molmo2_video_track_datasets, utils
from olmo.data.dataset import Dataset
from olmo.data.get_dataset import (
    MOLMO2_DATASETS, get_dataset_by_name, get_dataset_class_by_name
)
from olmo.data.video_loader import VideoFrames
from olmo.models.molmo.data_formatter import DataFormatter
from scripts import extract_coin_clips, extract_epic_kitchens_clips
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
    for name in MOLMO2_DATASETS:
        download = get_dataset_class_by_name(name).download
        assert download.__func__ is not Dataset.download.__func__, name


def test_molmo2_mixture_can_be_downloaded():
    for name in _mixture_names("molmo2"):
        download = get_dataset_class_by_name(name).download
        assert download.__func__ is not Dataset.download.__func__, name
        inspect.signature(download).bind(n_procs=1)


def _hf_rows(monkeypatch, rows):
    names = []

    def load_dataset(path, name=None, **kwargs):
        names.append(name)
        return {"train": datasets.Dataset.from_list(rows)}

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    return names


def test_tally_qa_image_path(monkeypatch):
    monkeypatch.setattr(dataset_module, "DATA_HOME", "/data")
    question = dict(question="How many?", answer="2", style="tally_qa")
    _hf_rows(monkeypatch, [
        {"image": image, "message_list": [question], "metadata/image_id": 4}
        for image in ("/build/machine/torch_datasets/images/vg/4.jpg", "images/coco/4.jpg")
    ])
    dataset = get_dataset_by_name("tally_qa", "train")
    first, second = [dataset.get(i, np.random) for i in range(2)]
    assert first == dict(image="/data/images/vg/4.jpg", message_list=[question], metadata=dict(image_id=4))
    assert second["image"] == "/data/images/coco/4.jpg"


def test_a_okvqa_splits(monkeypatch):
    monkeypatch.setattr(academic_image_datasets, "DATA_HOME", "/data")
    names = _hf_rows(monkeypatch, [{
        "image": "images/coco/1.jpg", "metadata/image_id": 1,
        "message_list": [
            dict(question=f"q{i}", question_id=f"id{i}", choices=["a", "b"], answer_idx=1,
                 direct_answers=["b"], difficult_direct_answer=i == 0)
            for i in range(3)
        ],
    }])
    train = get_dataset_by_name("a_okvqa_da", "train")
    assert [m["question"] for m in train.get(0, np.random)["message_list"]] == ["q0", "q1", "q2"]
    validation = get_dataset_by_name("a_okvqa_da", "validation")
    assert [validation.get(i, np.random)["question"] for i in range(len(validation))] == ["q1", "q2"]
    choices = get_dataset_by_name("a_okvqa_mc", "validation")
    assert len(choices) == 3
    assert choices.get(0, np.random) == dict(
        image="/data/images/coco/1.jpg", question="q0", options=["a", "b"], answer_idx=1,
        style="a_okvqa_mc", metadata=dict(image_id=1, example_id="id0"))
    assert names == ["train", "val", "val"]


def test_clevrer_groups_questions(tmp_path, monkeypatch):
    cls = academic_video_datasets.CLEVRER
    monkeypatch.setattr(cls, "HOME", str(tmp_path))
    monkeypatch.setattr(cls, "download", classmethod(lambda cls, n_procs=None: None))
    questions = [dict(question=f"q{i}", answer="yes") for i in range(12)]
    (tmp_path / "train.json").write_text(json.dumps([dict(video_filename="video_01002.mp4", questions=questions)]))
    dataset = get_dataset_by_name("clevrer", "train")
    assert [len(dataset.get(i, np.random)["message_list"]) for i in range(len(dataset))] == [6, 6]
    assert dataset.get(1, np.random)["video"] == str(tmp_path / "video_01000-02000" / "video_01002.mp4")


def test_clevrer_downloads_questions_and_videos(tmp_path, monkeypatch):
    cls = academic_video_datasets.CLEVRER
    monkeypatch.setattr(cls, "HOME", str(tmp_path))
    first = {"train": 0, "validation": 10000, "test": 15000}
    urls = []

    def download_file(url, filename):
        urls.append(url)
        split = url.rsplit("/", 1)[-1].split(".")[0].replace("video_", "")
        if url.endswith(".json"):
            questions = [dict(question="q", answer="yes")]
            Path(filename).write_text(json.dumps([
                dict(video_filename=f"video_{first[split]:05d}.mp4", questions=questions)]))
        else:
            folder = f"video_{first[split]:05d}-{first[split] + 1000:05d}"
            with zipfile.ZipFile(filename, "w") as archive:
                archive.writestr(f"{folder}/video_{first[split]:05d}.mp4", "")

    monkeypatch.setattr(utils, "_download_file", download_file)
    for split in first:
        dataset = get_dataset_by_name("clevrer", split)
        assert Path(dataset.get(0, np.random)["video"]).exists()
    assert len(urls) == 6


def test_llava_archives_are_extracted_when_the_first_try_was_cut_off(tmp_path, monkeypatch):
    cls = academic_video_datasets.LLaVAVideoAcademic
    monkeypatch.setattr(cls, "data_path", str(tmp_path))
    folders = [config["config_name"] for config in cls.data_subset_config["configs"]]

    def snapshot(**kwargs):
        assert kwargs["allow_patterns"] == ["README.md"] + [f"{folder}/*" for folder in folders]
        (tmp_path / "README.md").touch()
        for folder in folders:
            (tmp_path / folder).mkdir(exist_ok=True)
            with tarfile.open(tmp_path / folder / "videos.tar.gz", "w:gz") as tar:
                tar.addfile(tarfile.TarInfo("video.mp4"))

    monkeypatch.setattr(academic_video_datasets, "snapshot_download", snapshot)
    with monkeypatch.context() as context:
        context.setattr(tarfile.TarFile, "extractall", lambda *args, **kwargs: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            cls.download()
    cls.download()
    assert all((tmp_path / folder / "video.mp4").exists() for folder in folders)


def test_kinetics_names_the_source_of_a_missing_file(tmp_path, monkeypatch):
    cls = academic_video_datasets.Kinetics710
    monkeypatch.setattr(cls, "root_path", str(tmp_path))
    (tmp_path / "kinetics_corrupt.parquet").touch()
    with pytest.raises(FileNotFoundError, match="follow the instructions on https://"):
        cls.download()


def test_epic_kitchens_extracts_clips_before_listing_the_missing_ones(tmp_path, monkeypatch):
    cls = academic_video_datasets.EpicKitchens
    home, clips = tmp_path / "epic", tmp_path / "clips"
    annotations = home / "epic-kitchens-100-annotations"
    annotations.mkdir(parents=True)
    monkeypatch.setattr(cls, "home", str(home))
    monkeypatch.setattr(cls, "clips_path", str(clips))
    monkeypatch.setattr(cls, "annotations_path", str(annotations))
    pd.DataFrame([
        dict(participant_id="P01", video_id=video, start_timestamp="00:00:01.00", stop_timestamp="00:00:02.50",
             narration="open door")
        for video in ("P01_01", "P01_02")
    ]).to_csv(annotations / "EPIC_100_train.csv", index=False)

    def extract(cmd):
        rows = pd.read_csv(cmd[cmd.index("--annotation-path") + 1])
        assert len(rows) == 2
        folder = clips / "P01" / "videos"
        folder.mkdir(parents=True)
        (folder / "P01_01_1.000_2.500.mp4").touch()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", extract)
    cls.download()
    dataset = get_dataset_by_name("epic_kitchens_qa", "train")
    assert [dataset.get(i, np.random)["video"] for i in range(len(dataset))] == [
        str(clips / "P01" / "videos" / "P01_01_1.000_2.500.mp4")]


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


def test_youcook2_reads_the_published_annotations(tmp_path, monkeypatch):
    cls = academic_video_datasets.Youcook2
    monkeypatch.setattr(cls, "home", str(tmp_path))
    monkeypatch.setattr(cls, "video_path", str(tmp_path / "videos"))
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "a.mkv").touch()
    annotation = dict(subset="training", annotations=[dict(segment=[1, 5], id=0, sentence="cut the onion")])
    (tmp_path / "youcookii_annotations_trainval.json").write_text(
        json.dumps(dict(database=dict(a=annotation, b=annotation))))
    cls.download()
    dataset = get_dataset_by_name("youcook2_all_qa", "train")
    videos = {dataset.get(i, np.random)["video"] for i in range(len(dataset))}
    assert videos == {str(tmp_path / "videos" / "a.mkv")}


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


def test_moments_in_time_label_that_leads_outside_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(academic_video_datasets.MomentsInTime, "video_dir", str(tmp_path / "raw"))
    (tmp_path / "raw" / "train-videos").mkdir(parents=True)
    pd.DataFrame([dict(label="../../outside", video_path="a.mp4")]).to_csv(tmp_path / "raw" / "train.csv")
    with pytest.raises(ValueError, match="leads out of"):
        academic_video_datasets.MomentsInTime.download()
    assert not (tmp_path / "outside").exists()


def test_clip_scripts_refuse_names_that_lead_outside(tmp_path, monkeypatch):
    for folder in ("videos/P01/videos", "coin/videos"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "outside.MP4").touch()
    row = dict(participant_id="P01", video_id="../../../outside", start_timestamp="00:00:01", stop_timestamp="00:00:02")
    with pytest.raises(ValueError, match="leads out of"):
        extract_epic_kitchens_clips.extract_clip(row, str(tmp_path / "videos"), str(tmp_path / "clips" / "P01"))

    (tmp_path / "coin" / "outside.mp4").touch()
    (tmp_path / "coin" / "COIN.json").write_text(json.dumps(
        dict(database={"../outside": dict(annotation=[dict(segment=[1, 2])])})))
    monkeypatch.setattr("sys.argv", ["extract_coin_clips.py", "--coin-dir", str(tmp_path / "coin")])
    with pytest.raises(ValueError, match="leads out of"):
        extract_coin_clips.main()
    assert not list(tmp_path.rglob("outside_*"))


def test_tvqa_clip_that_leads_outside_is_refused(tmp_path, monkeypatch):
    cls = academic_video_datasets.TVQA
    monkeypatch.setattr(cls, "HOME", str(tmp_path / "TVQA"))
    monkeypatch.setattr(cls, "FRAMES_DIR", str(tmp_path / "TVQA" / "frames"))
    monkeypatch.setattr(cls, "download", lambda self: None)
    (tmp_path / "TVQA" / "frames").mkdir(parents=True)
    row = dict(show_name="Castle", vid_name="../../../outside", ts="1.0-2.0")
    (tmp_path / "TVQA" / "tvqa_train.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="leads out of"):
        cls("train")
