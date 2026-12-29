import io
import tarfile
import zipfile

import pytest
import requests

from olmo.data import utils

URL = "https://example.org/archive"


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


def _tar(name, content=b"data"):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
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


@pytest.mark.parametrize("name", ["../outside.txt", "/outside.txt"])
def test_zip_member_stays_in_the_folder(name, tmp_path, monkeypatch):
    _serve(monkeypatch, _Response(_zip(name)))
    utils.maybe_download_and_unzip(str(tmp_path / "data"), URL)
    assert list(tmp_path.rglob("outside.txt")) == [tmp_path / "data" / "outside.txt"]


@pytest.mark.parametrize("expected_dir", [None, "folder"])
@pytest.mark.parametrize(("download", "extract", "archive"), [
    (utils.maybe_download_and_untar, (tarfile.TarFile, "extract"), _tar("folder/a.txt")),
    (utils.maybe_download_and_unzip, (zipfile.ZipFile, "extractall"), _zip("folder/a.txt")),
])
def test_extraction_that_was_cut_off_is_done_again(download, extract, archive, expected_dir, tmp_path, monkeypatch):
    def cut_off(self, *args, **kwargs):
        (tmp_path / "folder").mkdir()
        (tmp_path / "folder" / "partial.txt").touch()
        raise OSError("no space left")

    rest = _serve(monkeypatch, _Response(archive), _Response(archive))
    with monkeypatch.context() as context:
        context.setattr(*extract, cut_off)
        with pytest.raises(OSError, match="no space left"):
            download(str(tmp_path), URL, expected_dir)
    for _ in range(2):  # the second call has nothing left to do
        download(str(tmp_path), URL, expected_dir)

    assert (tmp_path / "folder" / "a.txt").exists()
    assert not rest
    assert [path.name for path in tmp_path.iterdir()] == ["folder"]
