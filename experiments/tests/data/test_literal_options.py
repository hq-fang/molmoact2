import pytest

from olmo.data import academic_datasets


def _mmmu(options):
    row = dict(id="validation_Art_1", question="Which one?", question_type="multiple-choice", answer="B", options=options)
    row.update({f"image_{i}": None for i in range(1, 8)}, image_1="image")
    dataset = academic_datasets.MMMU.__new__(academic_datasets.MMMU)
    dataset.data, dataset.use_multi_image = [row], False
    return dataset


def test_mmmu_options_are_read_as_a_list():
    assert _mmmu("['$6', \"the painter's hand\"]").get(0, None)["options"] == ["$6", "the painter's hand"]


def test_mmmu_options_are_not_run_as_code(tmp_path):
    marker = tmp_path / "ran"
    with pytest.raises(ValueError, match="malformed node"):
        _mmmu(f"[open({str(marker)!r}, 'w').close()]").get(0, None)
    assert not marker.exists()
