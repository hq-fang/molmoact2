# From https://github.com/allenai/molmo2 (Apache-2.0), commit f3cb1085fbb97c4a4d7fdcadd77cf871bf37a88a, reduced to the downloads, with checks added.
import hashlib
import json
import logging
import os
import shutil
import tarfile
import uuid
import zipfile
from contextlib import contextmanager
from os.path import dirname, join, exists
from pathlib import Path

import requests
from tqdm import tqdm

log = logging.getLogger(__name__)


def _hash(name):
    return hashlib.sha256(name.encode()).hexdigest()[:16]


def _marker(location, name):
    """This file exists while the files of an archive are moved to `location`, so it stays when that is cut off."""
    return join(location, f".moving-{_hash(name)}")


def _is_extracted(location, url, expected_dir):
    folder = join(location, expected_dir) if expected_dir else location
    # Names with a dot are ours: downloads and unpacked archives that were cut off
    return (
        os.path.isdir(folder) and any(not name.startswith(".") for name in os.listdir(folder))
        and not exists(_marker(location, url)))


def _new_name(path):
    """A name next to `path` that no other process uses. The file or folder is hidden and keeps the ending."""
    folder, name = os.path.split(path)
    return join(folder, f".tmp-{uuid.uuid4().hex}{''.join(Path(name).suffixes[-1:])}")


@contextmanager
def output_file(path, root=None):
    """Yield a new name to write to. The file moves to `path` when the block ends without an error.

    So no link at `path` is followed, and a run that is cut off leaves no half file at `path`.
    With `root`, `path` must lie below it, see `check_output_path`.
    """
    if root is not None:
        check_output_path(path, root)
    if dirname(path):
        os.makedirs(dirname(path), exist_ok=True)
    temporary = _new_name(path)
    os.close(os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        if os.path.lexists(temporary):
            os.remove(temporary)


@contextmanager
def output_folder(path, root=None):
    """The same for a new folder. A folder with files, a link or a file at `path` is an error."""
    if root is not None:
        check_output_path(path, root)
    temporary = _new_name(path)
    os.makedirs(temporary)
    try:
        yield temporary
        os.rename(temporary, path)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def write_json(data, path, root=None, **kwargs):
    with output_file(path, root) as temporary, open(temporary, 'w') as f:
        json.dump(data, f, **kwargs)


def _move_new_files(source, target):
    """Move the content of `source` into `target` without replacing anything, and return how many files stay behind."""
    n_kept = 0
    for name in os.listdir(source):
        new, old = join(source, name), join(target, name)
        is_folder = os.path.isdir(new)
        if not os.path.lexists(old):
            try:
                os.rename(new, old)
                continue
            except OSError:
                # Another process that unpacks the same archive can have made the folder in the meantime
                if not (is_folder and os.path.isdir(old)):
                    raise
        if is_folder:
            if os.path.islink(old) or not os.path.isdir(old):
                raise ValueError(f"The archive has a folder {name!r}, but {old} is a link or a file")
            n_kept += _move_new_files(new, old)
        else:
            n_kept += 1
    return n_kept


def _extract(unpack, path, location, name):
    """Unpack an archive in a folder of its own, then move the files to `location`.

    Files that are already in `location` are kept: other archives, files placed by hand and caches can be there.
    `name` identifies the archive when its extraction is repeated after it was cut off.
    """
    name = name or os.path.basename(path)
    staging = join(location, f".unpacking-{_hash(name)}-{uuid.uuid4().hex}")
    os.makedirs(staging)
    try:
        unpack(path, staging)
        with output_file(_marker(location, name)):
            pass
        n_kept = _move_new_files(staging, location)
        # Another process with the same archive can have removed it
        Path(_marker(location, name)).unlink(missing_ok=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if n_kept:
        log.warning(f"{n_kept} files of {path} were already in {location} and have been kept as they are")


def _unpack_tar(path, location):
    def members(tar_ref):
        for member in tqdm(tar_ref, desc=f"  {os.path.basename(path)}", unit="file", leave=False):
            # A link that is fine in the archive can lead anywhere through a link that is already in the data folder
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"{path} contains {member.name!r}, which is a link or a special file")
            yield member

    with tarfile.open(path, 'r:*') as tar_ref:
        tar_ref.extractall(location, members=members(tar_ref), filter="data")


def _unpack_zip(path, location):
    with zipfile.ZipFile(path) as zip_ref:
        for member in tqdm(zip_ref.infolist(), desc=f"  {os.path.basename(path)}", unit="file", leave=False):
            zip_ref.extract(member, location)


def extract_tar(path, location, name=None):
    """Extract a tar archive. A link, or a member that leads outside of `location`, raises an error.

    Files that exist in `location` are not replaced.
    """
    _extract(_unpack_tar, path, location, name)


def extract_zip(path, location, name=None):
    """Extract a zip archive, whose members all end up below `location` and never as links.

    Files that exist in `location` are not replaced.
    """
    _extract(_unpack_zip, path, location, name)


def extract_once(archive, location):
    """Extract a downloaded zip or tar archive, unless an earlier call has finished with it."""
    done = Path(f"{archive}.extracted")
    if done.exists():
        return
    log.info(f"Extracting {archive} to {location}...")
    (extract_zip if zipfile.is_zipfile(archive) else extract_tar)(archive, location)
    with output_file(str(done)):
        pass


def check_output_path(path, root):
    """Raise an error when a file written to `path` would not lie below `root`, by its name or through links.

    `path` holds names from an annotation file. `root` itself may be a link.
    """
    if not Path(path).resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"The output path {path} leads out of {root}")


def maybe_download_and_unzip(location, url, expected_dir=None):
    if _is_extracted(location, url, expected_dir):
        expected_dir = join(location, expected_dir or "")
        log.info(f"Skip downloading {url} since {expected_dir} exists")
    else:
        download_and_unzip(location, url)


def download_and_unzip(location, url):
    os.makedirs(location, exist_ok=True)
    download_path = join(location, f".download-{uuid.uuid4()}")

    try:
        # Download the file
        log.info(f"Downloading from {url} to {download_path}...")
        _download_file(url, download_path)

        # Extract the zip file
        log.info(f"Extracting to {location}...")
        extract_zip(download_path, location, name=url)
        log.info("Extraction complete!")

    finally:
        # Always clean up the zip file, even if extraction fails
        if os.path.exists(download_path):
            os.remove(download_path)
            log.info(f"Removed {download_path}")


def maybe_download_and_untar(location, url, expected_dir=None):
    if _is_extracted(location, url, expected_dir):
        log.info(f"Skip downloading {url} since {join(location, expected_dir or '')} exists")
    else:
        log.info(f"Starting download and extraction process for {url}")
        download_and_untar(location, url)
        log.info(f"Successfully completed download and extraction to {location}")


def download_and_untar(location, url):
    os.makedirs(location, exist_ok=True)
    download_path = join(location, f".download-{uuid.uuid4()}")

    try:
        # Overall progress: 2 main phases (download + extract)
        with tqdm(total=2, desc="Download & Extract", unit="phase") as overall_pbar:
            # Download the file
            overall_pbar.set_description("Downloading...")
            log.info(f"Downloading from {url} to {download_path}...")
            _download_file(url, download_path)
            overall_pbar.update(1)

            # Extract the tar file
            overall_pbar.set_description("Extracting...")
            log.info(f"Extracting to {location}...")
            extract_tar(download_path, location, name=url)
            overall_pbar.update(1)

        log.info("Download and extraction complete!")

    finally:
        # Always clean up the tar file, even if extraction fails
        if os.path.exists(download_path):
            os.remove(download_path)
            log.info(f"Removed {download_path}")


def maybe_download_file(url, filename):
    if exists(filename):
        log.info(f"{filename} already exists")
        return
    log.info(f"Downloading {url}...")
    with output_file(filename) as temporary:
        _download_file(url, temporary)
        try:
            _check_content(temporary, os.path.basename(filename))
        except ValueError as e:
            raise ValueError(f"{url} did not send {os.path.basename(filename)}: {e}") from e


def _check_content(path, name):
    """Raise a ValueError when a file does not hold what its name says, for example an error page or half a file."""
    with open(path, 'rb') as f:
        start = f.read(1024).lstrip(b"\xef\xbb\xbf \t\r\n").lower()
        if start.startswith((b"<!doctype", b"<html", b"<?xml", b"<head", b"<body")):
            raise ValueError("it is a web page")
        f.seek(0)
        if name.endswith(".json"):
            json.load(f)
        elif name.endswith(".jsonl"):
            for line in f:
                if line.strip():
                    json.loads(line)
        elif name.endswith(".parquet"):
            head = f.read(4)
            f.seek(-min(4, os.path.getsize(path)), os.SEEK_END)
            if (head, f.read()) != (b"PAR1", b"PAR1"):
                raise ValueError("it is not a complete Parquet file")
    if name.endswith(".zip") and not zipfile.is_zipfile(path):
        raise ValueError("it is not a complete zip archive")
    if name.endswith((".tar", ".tar.gz", ".tgz")) and not tarfile.is_tarfile(path):
        raise ValueError("it is not a tar archive")


def _download_file(url, filename):
    if url.startswith("https://drive.google.com/"):
        try:
            import gdown
        except ImportError:
            raise ImportError("Install gdown to download gdrive files")
        if gdown.download(url, filename, quiet=False, fuzzy=True) is None:
            raise RuntimeError(f"Could not download {url}")
        return

    # Send a GET request to the URL
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    # Get the total file size
    total_size = int(response.headers.get('content-length', 0))

    # Open the local file to write the downloaded content
    with open(filename, 'wb') as file, tqdm(
        desc=filename,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            progress_bar.update(size)
        received = file.tell()
    # The length counts the bytes on the wire, which differ from the ones written if the server compresses
    if total_size and "content-encoding" not in response.headers and received != total_size:
        raise RuntimeError(f"Got {received} of {total_size} bytes from {url}")
