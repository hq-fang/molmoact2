from types import SimpleNamespace

import pytest

from launch_scripts.data_mixtures import TAG_METADATA_BY_TAG
from launch_scripts.lerobot_utils.train_plan import (
    _validate_separate_vlm_dataloader_args,
    infer_max_action_dim_from_lerobot_metadata,
    infer_max_action_horizon_from_lerobot_metadata,
)
from launch_scripts.train_lerobot import get_lerobot_training_data_plan
from olmo.data import data_loader
from olmo.data.data_loader import DataLoaderConfig, DatasetWithArgs, KwargsMixture


def _rate_sum(mixture):
    return sum(float(item.rate) for item in mixture)


def test_requested_lerobot_mixtures_build_and_are_normalized():
    for name in (
        "pre_post_train",
        "droid",
        "libero",
        "libero_goal",
        "yam",
        "so100_so101",
    ):
        plan = get_lerobot_training_data_plan(name)
        assert plan.combined_mixture
        assert _rate_sum(plan.combined_mixture) == pytest.approx(1.0)


def test_removed_lerobot_mixture_names_are_rejected():
    for name in ("pretrain", "pretrain_v2"):
        with pytest.raises(NotImplementedError):
            get_lerobot_training_data_plan(name)


@pytest.mark.parametrize(
    ("name", "expected_max_action_horizon"),
    [
        ("libero_goal", 10),
        ("droid", 15),
        ("pre_post_train", 30),
    ],
)
def test_max_action_horizon_is_inferred_from_mixture_metadata(name, expected_max_action_horizon):
    plan = get_lerobot_training_data_plan(name)

    assert (
        infer_max_action_horizon_from_lerobot_metadata(
            plan.robot_mixture,
            tag_metadata_by_tag=TAG_METADATA_BY_TAG,
        )
        == expected_max_action_horizon
    )


def test_max_action_dim_is_inferred_from_mixture_metadata():
    plan = get_lerobot_training_data_plan("pre_post_train")

    assert (
        infer_max_action_dim_from_lerobot_metadata(
            plan.robot_mixture,
            tag_metadata_by_tag=TAG_METADATA_BY_TAG,
        )
        == 32
    )


def test_libero_goal_is_the_libero_mixture():
    libero = get_lerobot_training_data_plan("libero")
    libero_metadata = dict(TAG_METADATA_BY_TAG)
    libero_goal = get_lerobot_training_data_plan("libero_goal")

    assert libero_goal == libero
    assert dict(TAG_METADATA_BY_TAG) == libero_metadata


# Table 1 of the MolmoAct2 paper: share of each group in the multimodal data.
PAPER_VLM_WEIGHTS = {
    "spatial_image_qa": 0.11,
    "spatial_pointing": 0.11,
    "spatial_detection": 0.01,
    "spatial_video": 0.10,
    "spatial_multi_image": 0.09,
    "abstract_reasoning": 0.04,
    "image_academic": 0.115,
    "video_academic": 0.092,
    "image_pointing": 0.046,
    "video_pointing": 0.069,
    "tracking": 0.069,
    "demo": 0.069,
    "nlp": 0.08,
}


def test_pre_post_train_has_the_multimodal_data_of_the_paper():
    plan = get_lerobot_training_data_plan("pre_post_train")

    assert {group.name: group.rate for group in plan.vlm_mixture} == pytest.approx(PAPER_VLM_WEIGHTS)
    assert plan.vlm_loader_rate == 0.1
    assert _rate_sum(plan.robot_mixture) == pytest.approx(1.0)
    names = [dataset.dataset_name for group in plan.vlm_mixture for dataset in group.datasets]
    assert len(names) == len(set(names))
    assert "molmo2_hardcodes" not in names


def test_combined_pre_post_train_mixture_keeps_both_shares():
    plan = get_lerobot_training_data_plan("pre_post_train")
    robot = [group for group in plan.combined_mixture if group.name.startswith("lerobot:")]
    vlm = [group for group in plan.combined_mixture if not group.name.startswith("lerobot:")]

    assert _rate_sum(robot) == pytest.approx(0.9)
    assert _rate_sum(vlm) == pytest.approx(0.1)
    assert [group.datasets for group in robot] == [group.datasets for group in plan.robot_mixture]


@pytest.mark.parametrize("name", ["droid", "libero", "yam", "so100_so101"])
def test_fine_tuning_mixtures_are_robot_only(name):
    plan = get_lerobot_training_data_plan(name)

    assert plan.vlm_mixture is None
    assert plan.vlm_loader_rate is None
    assert plan.combined_mixture == plan.robot_mixture


def test_vlm_data_can_be_left_out():
    plan = get_lerobot_training_data_plan("pre_post_train", vlm_data=False)

    assert plan.vlm_mixture is None
    assert plan.combined_mixture == plan.robot_mixture
    args = SimpleNamespace(
        mixture="pre_post_train", separate_vlm_dataloader=True, vlm_seq_len=4200, vlm_data=False)
    with pytest.raises(ValueError, match="--vlm_data=false"):
        _validate_separate_vlm_dataloader_args(args, plan)


def test_loader_names_every_dataset_that_is_not_ready(monkeypatch):
    def get_dataset(name, split):
        if name != "ready":
            raise FileNotFoundError(f"no files for {name}\nlong instructions")
        return [0]

    monkeypatch.setattr(data_loader, "get_dataset_by_name", get_dataset)
    groups = [
        KwargsMixture(0.5, [DatasetWithArgs(name) for name in names], names[0])
        for names in (["ready", "first"], ["second"])
    ]
    config = DataLoaderConfig(kwargs_mixture=groups, split="train")
    with pytest.raises(RuntimeError) as error:
        config._build_mixture(None)
    assert "2 datasets" in str(error.value)
    assert "first: FileNotFoundError: no files for first\n" in str(error.value)
    assert "second: FileNotFoundError: no files for second" in str(error.value)
    assert "ready:" not in str(error.value)
