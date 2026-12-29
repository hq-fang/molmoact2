# From https://github.com/allenai/molmo2 (Apache-2.0), commit f3cb1085fbb97c4a4d7fdcadd77cf871bf37a88a, with checks added to the downloads.
import hashlib
import json
import logging
import multiprocessing
import os
import shutil
import tarfile
import tempfile
import uuid
import zipfile
from io import BytesIO
from os.path import dirname, join, exists
from pathlib import Path
from typing import Tuple, Iterable, List, Set

import PIL
import datasets
import numpy as np
import requests
from PIL.ImageFile import ImageFile
from tqdm import tqdm

from olmo.io import write_file, dir_is_empty

log = logging.getLogger(__name__)


def save_local_dataset(dataset: datasets.Dataset, location: str, n_procs, n_val=None):
    if len(dataset) == 0:
        raise ValueError("Given an empty dataset")
    if n_val:
        split = dataset.train_test_split(test_size=n_val, seed=96817)
        dataset = datasets.DatasetDict(train=split["train"], validation=split["test"])
    logging.info(f"Preparing local HF dataset at {location}...")
    if exists(location):
        logging.info(f"{location} already exists, it will be removed")
        shutil.rmtree(location)
    dataset.save_to_disk(location)
    logging.info("Done")


def _staging_dir(location, name):
    """Folder that an archive is unpacked in. It is left behind when the files were not all moved to `location`."""
    return join(location, f".extracting-{hashlib.sha256(name.encode()).hexdigest()[:16]}")


def _is_extracted(location, url, expected_dir):
    expected_dir = join(location, expected_dir) if expected_dir else location
    return exists(expected_dir) and not dir_is_empty(expected_dir) and not exists(_staging_dir(location, url))


def _move_new_files(source, target):
    """Move the content of `source` into `target` without replacing anything, and return how many files stay behind."""
    n_kept = 0
    for name in os.listdir(source):
        new, old = join(source, name), join(target, name)
        if not os.path.lexists(old):
            os.rename(new, old)
        elif os.path.isdir(new) and not os.path.islink(new):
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
    staging = _staging_dir(location, name or os.path.basename(path))
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    try:
        unpack(path, staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    n_kept = _move_new_files(staging, location)
    if n_kept:
        log.warning(f"{n_kept} files of {path} were already in {location} and have been kept as they are")
    shutil.rmtree(staging)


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
    done.touch()


def check_output_path(path, root):
    """Raise an error when a file written to `path` would not lie below `root`, by its name or through links.

    `path` holds names from an annotation file. `root` itself may be a link.
    """
    if not Path(path).resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"The output path {path} leads out of {root}")


def write_json(data, path, root):
    """Write `data` to `path`, which holds names from an annotation file and must lie below `root`."""
    check_output_path(path, root)
    os.makedirs(dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f)


def maybe_download_and_unzip(location, url, expected_dir=None):
    if _is_extracted(location, url, expected_dir):
        expected_dir = join(location, expected_dir or "")
        log.info(f"Skip downloading {url} since {expected_dir} exists")
    else:
        download_and_unzip(location, url)


def download_and_unzip(location, url):
    unique_id = str(uuid.uuid4())

    os.makedirs(location, exist_ok=True)
    download_path = join(location, unique_id)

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
    unique_id = str(uuid.uuid4())

    os.makedirs(location, exist_ok=True)
    download_path = join(location, unique_id)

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
    target_dir = dirname(filename)
    os.makedirs(target_dir, exist_ok=True)
    temp_fd, temp_path = tempfile.mkstemp(dir=target_dir, prefix='.tmp_download_')
    os.close(temp_fd)
    try:
        log.info(f"Downloading {url}...")
        _download_file(url, temp_path)
        os.replace(temp_path, filename)
    finally:
        if exists(temp_path):
            os.remove(temp_path)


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


def setup_pil():
    PIL.Image.MAX_IMAGE_PIXELS = None
    ImageFile.LOAD_TRUNCATED_IMAGES = True


def save_image(args) -> Tuple[str, bool]:
    image: PIL.Image.Image = args[0]
    filename: str = args[1]

    if isinstance(image, bytes):
        image_bytes = image
    else:
        assert isinstance(image, PIL.Image.Image), \
            f"{filename}: Expected a PIL image, got {type(image)}"
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
    write_file(
        os.path.dirname(filename),
        os.path.basename(filename),
        image_bytes,
        save_overwrite=True
    )
    return filename


def save_images(
    pil_images: Iterable[PIL.Image.Image],
    filenames: List[str],
    n_procs: int = 1,
) -> Set[str]:
    if n_procs != 1:
        def _iter():
            with multiprocessing.Pool(processes=n_procs, initializer=setup_pil) as pool:
                for val in pool.imap_unordered(save_image, zip(pil_images, filenames)):
                    yield val
    else:
        setup_pil()
        def _iter():
            for val in zip(pil_images, filenames):
                yield save_image(val)

    pbar = tqdm(total=len(filenames), desc="Saving images")
    saved_images = set()
    for val in _iter():
        saved_images.add(val[0])
        pbar.update(1)
    pbar.close()
    logging.info(
        f"Saved {len(saved_images)}/{len(filenames)} ({len(saved_images)/len(filenames) * 100:0.2f}%) images")
    return saved_images


def make_random_state(seed: int, *seeds: int) -> np.random.RandomState:
    ss = np.random.SeedSequence(seed, spawn_key=seeds)
    return np.random.RandomState(np.random.MT19937(ss))