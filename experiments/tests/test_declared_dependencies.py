"""Every package that the code imports, also inside functions, must be declared in pyproject.toml."""
import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("olmo", "launch_scripts", "scripts", "tests")

# Import name -> package name, where they differ. The longest matching prefix wins.
PACKAGE_OF_MODULE = {
    "Levenshtein": "python-levenshtein",
    "PIL": "pillow",
    "beaker": "beaker-py",
    "botocore": "boto3",
    "decord": "decord2",
    "ffmpeg": "ffmpeg-python",
    "google.api_core": "google-cloud-storage",
    "google.cloud": "google-cloud-storage",
    "yaml": "pyyaml",
}

# Imported by some scripts or datasets, but left to the user to install.
NOT_DECLARED = {
    "android_env",
    "create_data",
    "cv2",
    "debugpy",
    "draccus",
    "flash_attn",
    "google.protobuf",
    "h5py",
    "lerobot",
    "megablocks",
    "molmo_utils",
    "pycocoevalcap",
    "pycocotools",
    "ring_flash_attn",
    "tensorflow",
    "torchcodec",
    "vllm",
    "yt_dlp",
}


def _normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared_packages():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = [*project["dependencies"], *sum(project["optional-dependencies"].values(), [])]
    return {_normalize(re.match(r"[A-Za-z0-9._-]+", requirement).group()) for requirement in requirements}


def _imported_modules(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from ((alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module == "google":  # a namespace shared by several packages
                yield from ((f"google.{alias.name}", node.lineno) for alias in node.names)
            else:
                yield node.module, node.lineno


def _package(module):
    """The package that provides a module, or None if nothing has to be declared for it."""
    parts = module.split(".")
    if parts[0] in sys.stdlib_module_names or parts[0] in SOURCE_DIRS:
        return None
    prefixes = [".".join(parts[:length]) for length in range(len(parts), 0, -1)]
    if any(prefix in NOT_DECLARED for prefix in prefixes):
        return None
    return next((PACKAGE_OF_MODULE[prefix] for prefix in prefixes if prefix in PACKAGE_OF_MODULE), _normalize(parts[0]))


def test_imported_packages_are_declared():
    declared = _declared_packages()
    missing = {}
    for directory in SOURCE_DIRS:
        for path in sorted((ROOT / directory).rglob("*.py")):
            for module, line in _imported_modules(path):
                package = _package(module)
                if package is not None and package not in declared:
                    missing.setdefault(package, []).append(f"{path.relative_to(ROOT)}:{line}")
    assert not missing, f"Imported but not declared in pyproject.toml: {missing}"
