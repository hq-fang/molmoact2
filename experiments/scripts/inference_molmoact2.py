"""
MolmoAct2 standalone inference.

Runs one MolmoAct2 training checkpoint on user-specified images, text and state through
the LeRobot policy wrapper (same prompt, normalization and action slicing as evaluation
and `serve_policy.py`), and prints the predicted action chunk in robot units.

Example:
python scripts/inference_molmoact2.py \
  --checkpoint /path/to/molmoact2/checkpoint \
  --images /path/to/image1.png /path/to/image2.png \
  --prompt "pick up the black bowl between the plate and the ramekin and place it on the plate" \
  --state_file /path/to/states.json \
  --norm_tag libero \
  --num_steps 10
"""

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
LEROBOT_SRC = REPO_ROOT / "lerobot" / "src"
for candidate in (REPO_ROOT, LEROBOT_SRC):
    candidate_str = str(candidate)
    if candidate.exists() and candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config  # noqa: E402
from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy  # noqa: E402
from olmo.util import prepare_cli_environment  # noqa: E402

log = logging.getLogger(__name__)


def _load_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img)


def _parse_state(args) -> np.ndarray:
    if args.state_file:
        with open(args.state_file, "r") as f:
            data = json.load(f)
        arr = np.array(data, dtype=np.float32)
    else:
        if not args.state:
            raise ValueError("Provide --state values or --state_file")
        arr = np.array(args.state, dtype=np.float32)

    n_obs = args.n_obs_steps
    if arr.ndim == 1:
        if arr.size % n_obs != 0:
            raise ValueError(f"State length {arr.size} is not divisible by n_obs_steps={n_obs}")
        arr = arr.reshape(n_obs, -1)
    elif arr.ndim == 2:
        if arr.shape[0] != n_obs:
            raise ValueError(f"State has {arr.shape[0]} obs steps, expected {n_obs}")
    else:
        raise ValueError(f"Unsupported state shape {arr.shape}")
    return arr


def _build_observations(images: List[np.ndarray], prompt: str, state: np.ndarray) -> List[Dict[str, Any]]:
    """One observation per state row. Images come step by step, oldest step first, with the same cameras in each."""
    if len(images) % len(state) != 0:
        raise ValueError(f"Got {len(images)} images for {len(state)} observation steps; pass every camera for every step.")
    num_cameras = len(images) // len(state)
    observations: List[Dict[str, Any]] = []
    for step, row in enumerate(state):
        obs: Dict[str, Any] = {"task": prompt, "observation.state": row}
        for idx, image in enumerate(images[step * num_cameras : (step + 1) * num_cameras]):
            obs[f"observation.images.{idx}"] = image
        observations.append(obs)
    return observations


def main():
    parser = argparse.ArgumentParser(description="MolmoAct2 standalone inference.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint directory (unsharded preferred).")
    parser.add_argument("--images", nargs="+", required=True, help="Image paths: all cameras of the oldest observation step first.")
    parser.add_argument("--prompt", default="", help="Text prompt / instruction.")
    parser.add_argument("--state", nargs="*", type=float, help="Flat state values (reshape using n_obs_steps).")
    parser.add_argument("--state_file", type=str, help="JSON file containing state array.")
    parser.add_argument("--norm_tag", required=True, help="Normalization tag to use for robot stats.")
    parser.add_argument("--seq_len", type=int, default=None, help="Optional max sequence length override.")
    parser.add_argument("--num_steps", type=int, default=None, help="Flow-matching integration steps.")
    parser.add_argument("--device", default="cuda", help="Device to run on.")
    parser.add_argument("--n_obs_steps", type=int, default=None, help="Expected obs steps; must match the checkpoint.")
    args = parser.parse_args()

    prepare_cli_environment()
    device = args.device if torch.cuda.is_available() else "cpu"

    log.info("Loading checkpoint from %s", args.checkpoint)
    policy = MolmoAct2Policy(
        MolmoAct2Config(
            checkpoint_path=args.checkpoint,
            device=device,
            seq_len=args.seq_len,
            num_steps=args.num_steps,
            norm_tag=args.norm_tag,
        )
    )
    policy.eval()
    n_obs_steps = policy._handles.n_obs_steps
    if args.n_obs_steps not in (None, n_obs_steps):
        raise ValueError(f"The checkpoint uses n_obs_steps={n_obs_steps}, got --n_obs_steps={args.n_obs_steps}.")
    args.n_obs_steps = n_obs_steps

    images = [_load_image(Path(p)) for p in args.images]
    observations = _build_observations(images, args.prompt, _parse_state(args))
    actions, _, _ = policy.generate_action_chunk_from_observations(observations, norm_tag=args.norm_tag)
    actions_np = actions.float().cpu().numpy()

    print("Generated action chunk shape:", actions_np.shape)
    print("Action chunk (first example):", actions_np[0])


if __name__ == "__main__":
    main()
