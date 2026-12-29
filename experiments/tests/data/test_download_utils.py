import io
import os
import re
import stat
import tarfile
import zipfile
from pathlib import Path

import pytest
import requests

from olmo.data import utils
from olmo.data.molmo2_video_track_datasets import SAVSource

URL = "https://example.org/archive"
MODULES = [
    "academic_image_datasets.py", "academic_video_datasets.py", "academic_video_track_datasets.py", "molmo2_datasets.py",
    "molmo2_video_track_datasets.py"]


class _Response(requests.Response):
    def __init__(self, content=b"", status=200, length=None):
        super().__init__()
        self.status_code = status
        self.url = URL
        self.raw = io.BytesIO(content)
        self.headers["content-length"] = str(len(content) if length is None else length)


def _serve(monkeypatch, *responses):
    queue = list(responses)
    monkeypatch.setattr(utils.requests, "get", lambda url, **kwargs: queue.pop(0))
    return queue


def _tar(name, content=b"data", links=()):
    """An archive with links, given as (name, type, target), and after them one file."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for link, kind, target in links:
            member = tarfile.TarInfo(link)
            member.type, member.linkname = kind, str(target)
            tar.addfile(member)
        member = tarfile.TarInfo(name)
        member.size = len(content)
        tar.addfile(member, io.BytesIO(content))
    return buffer.getvalue()


def _zip(name):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, "data")
    return buffer.getvalue()


def test_failed_download_leaves_nothing_and_is_tried_again(tmp_path, monkeypatch):
    target = tmp_path / "data" / "file.json"
    _serve(monkeypatch, _Response(b"not found", 404), _Response(b"half", length=10), _Response(b"complete"))

    with pytest.raises(requests.HTTPError):
        utils.maybe_download_file(URL, str(target))
    assert list(target.parent.iterdir()) == []
    with pytest.raises(RuntimeError, match="4 of 10 bytes"):
        utils.maybe_download_file(URL, str(target))
    assert list(target.parent.iterdir()) == []
    utils.maybe_download_file(URL, str(target))
    assert target.read_bytes() == b"complete"
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("name", ["../outside.txt", "folder/../../outside.txt"])
def test_tar_member_outside_of_the_folder_is_refused(name, tmp_path, monkeypatch):
    _serve(monkeypatch, _Response(_tar(name)))
    with pytest.raises(tarfile.OutsideDestinationError):
        utils.maybe_download_and_untar(str(tmp_path / "data"), URL)
    assert not list(tmp_path.rglob("outside.txt"))


def _extract(archive, tmp_path):
    path, data = tmp_path / "archive.tar", tmp_path / "data"
    path.write_bytes(archive)
    data.mkdir(exist_ok=True)
    utils.extract_tar(str(path), str(data))
    return data


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE])
@pytest.mark.parametrize("target", ["..", "../outside", "/", "folder", "folder/file.txt"])
def test_tar_link_is_refused(kind, target, tmp_path):
    (tmp_path / "outside").mkdir()
    with pytest.raises(ValueError, match="'link', which is a link"):
        _extract(_tar("link/file.txt", links=[("link", kind, target)]), tmp_path)
    assert list((tmp_path / "data").iterdir()) == []
    assert list((tmp_path / "outside").iterdir()) == []


def test_zip_link_becomes_a_plain_file(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as archive:
        member = zipfile.ZipInfo("link")
        member.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(member, "/")
    utils.extract_zip(str(tmp_path / "a.zip"), str(tmp_path / "data"))
    assert not (tmp_path / "data" / "link").is_symlink()
    assert (tmp_path / "data" / "link").read_text() == "/"


def test_two_archives_in_one_folder_stay_inside(tmp_path, monkeypatch):
    home, outside = tmp_path / "SAV", tmp_path / "outside"
    home.mkdir()
    outside.mkdir()
    monkeypatch.setattr(SAVSource, "VIDEO_HOME", str(home))
    (home / "sav_000.tar").write_bytes(
        _tar("sav_train/sav_000/a.txt", links=[("sav_train/extra", tarfile.SYMTYPE, outside)]))
    (home / "sav_001.tar").write_bytes(_tar("sav_train/extra/file.txt"))
    with pytest.raises(ValueError, match="is a link"):
        SAVSource._prepare_train_frames()
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("name", ["../outside.txt", "/outside.txt"])
def test_zip_member_stays_in_the_folder(name, tmp_path, monkeypatch):
    _serve(monkeypatch, _Response(_zip(name)))
    utils.maybe_download_and_unzip(str(tmp_path / "data"), URL)
    assert list(tmp_path.rglob("outside.txt")) == [tmp_path / "data" / "outside.txt"]


DOWNLOADS = [
    (utils.maybe_download_and_untar, _tar("folder/a.txt")), (utils.maybe_download_and_unzip, _zip("folder/a.txt"))]


@pytest.mark.parametrize("expected_dir", [None, "folder"])
@pytest.mark.parametrize(("download", "archive"), DOWNLOADS)
@pytest.mark.parametrize("step", ["_unpack", "_move_new_files"])
def test_extraction_that_was_cut_off_is_done_again(step, download, archive, expected_dir, tmp_path, monkeypatch):
    def cut_off(source, target):
        if step == "_move_new_files":
            (tmp_path / "folder").mkdir()
            (tmp_path / "folder" / "other.txt").touch()
        raise OSError("no space left")

    rest = _serve(monkeypatch, _Response(archive), _Response(archive))
    with monkeypatch.context() as context:
        for name in ("_unpack_tar", "_unpack_zip") if step == "_unpack" else (step,):
            context.setattr(utils, name, cut_off)
        with pytest.raises(OSError, match="no space left"):
            download(str(tmp_path), URL, expected_dir)
    for _ in range(2):  # the second call has nothing left to do
        download(str(tmp_path), URL, expected_dir)

    assert (tmp_path / "folder" / "a.txt").exists()
    assert not rest
    assert [path.name for path in tmp_path.iterdir()] == ["folder"]


@pytest.mark.parametrize(("download", "archive"), DOWNLOADS)
def test_archive_does_not_replace_files(download, archive, tmp_path, monkeypatch):
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "a.txt").write_text("ours")
    _serve(monkeypatch, _Response(archive))
    download(str(tmp_path), URL, "missing")
    assert (tmp_path / "folder" / "a.txt").read_text() == "ours"
    assert [path.name for path in tmp_path.iterdir()] == ["folder"]


@pytest.mark.parametrize(("download", "archive"), DOWNLOADS)
def test_archive_does_not_write_through_a_link(download, archive, tmp_path, monkeypatch):
    data, outside = tmp_path / "data", tmp_path / "outside"
    data.mkdir()
    outside.mkdir()
    (data / "folder").symlink_to(outside)
    _serve(monkeypatch, _Response(archive))
    with pytest.raises(ValueError, match="is a link or a file"):
        download(str(data), URL, "missing")
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize(("name", "archive"), [("a.tar.gz", _tar("folder/a.txt")), ("a.zip", _zip("folder/a.txt"))])
def test_extract_once(name, archive, tmp_path, monkeypatch):
    path = tmp_path / name
    path.write_bytes(archive)

    def cut_off(*args):
        raise OSError("no space left")

    with monkeypatch.context() as context:
        context.setattr(utils, "_move_new_files", cut_off)
        with pytest.raises(OSError, match="no space left"):
            utils.extract_once(str(path), str(tmp_path))
    utils.extract_once(str(path), str(tmp_path))
    assert (tmp_path / "folder" / "a.txt").exists()
    (tmp_path / "folder" / "a.txt").unlink()
    utils.extract_once(str(path), str(tmp_path))
    assert not (tmp_path / "folder" / "a.txt").exists()


def test_archives_are_only_unpacked_by_the_checked_functions():
    folder = Path(utils.__file__).parent
    found = {
        (name, line.strip()) for name in MODULES for line in (folder / name).read_text().splitlines()
        if re.search(r"ZipFile|tarfile|extractall|unpack_archive|[\"']tar[\"']|[\"']unzip[\"']", line)}
    # The Koala metadata is read file by file, see _install_koala_meta
    assert found == {("molmo2_datasets.py", 'with zipfile.ZipFile(zip_path, "r") as zf:')}


@pytest.mark.parametrize("name", ["../video", "/video", "linked/video", "linked/new/video", "dangling"])
def test_output_path_outside_of_the_folder_is_refused(name, tmp_path):
    (tmp_path / "disk").mkdir()
    (tmp_path / "videos").symlink_to(tmp_path / "disk")  # the root itself may be a link
    (tmp_path / "disk" / "linked").symlink_to(tmp_path)
    (tmp_path / "disk" / "dangling").symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="leads out of"):
        utils.check_output_path(os.path.join(tmp_path / "videos", name), tmp_path / "videos")
    utils.check_output_path(tmp_path / "videos" / "folder" / "video.mp4", tmp_path / "videos")
