#!/usr/bin/env python
"""Export offline continuous LAM latents for a LeRobot dataset."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot_policy_lam_plain.modeling_lam import LAMPolicy

LATENT_FORMAT_CONTINUOUS = "continuous"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy-path",
        required=True,
        help="Path to a trained LAM checkpoint directory that can be loaded with LAMPolicy.from_pretrained().",
    )
    parser.add_argument("--dataset-repo-id", required=True, help="LeRobot dataset repo_id.")
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Optional local dataset root. If omitted, LeRobot resolves the dataset as usual.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the exported .npy files will be written.",
    )
    parser.add_argument(
        "--camera-key",
        default=None,
        help="Camera feature to use. Defaults to the policy checkpoint camera key or the first dataset camera.",
    )
    parser.add_argument(
        "--future-frames",
        type=int,
        default=None,
        help="Override the policy checkpoint future_frames when pairing frames.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Number of frame pairs per forward pass.")
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device override. Defaults to the checkpoint device or cuda if available.",
    )
    parser.add_argument(
        "--feature-name",
        default="continuous_latents",
        help="Name of the latent feature to export.",
    )
    parser.add_argument(
        "--valid-feature-name",
        default="continuous_latents_valid",
        help="Name of the companion validity-mask feature to export.",
    )
    return parser.parse_args()


def _resolve_device(requested_device: str | None, policy: LAMPolicy) -> str:
    if requested_device is not None:
        return requested_device
    config_device = getattr(policy.config, "device", None)
    if config_device:
        return str(config_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_camera_key(requested_camera_key: str | None, policy: LAMPolicy, dataset: LeRobotDataset) -> str:
    if requested_camera_key:
        return requested_camera_key

    config_camera_key = getattr(policy.config, "camera_key", None)
    if config_camera_key:
        return str(config_camera_key)

    camera_keys = list(dataset.meta.camera_keys)
    if not camera_keys:
        raise ValueError("Dataset has no camera keys. LAM export requires a visual input feature.")
    return str(camera_keys[0])


def _ensure_hwc_or_chw(image: object) -> torch.Tensor:
    tensor = torch.as_tensor(image)
    if tensor.ndim != 3:
        raise ValueError(f"Expected image tensor with 3 dimensions, got shape {tuple(tensor.shape)}.")

    if tensor.shape[0] == 3:
        return tensor
    if tensor.shape[-1] == 3:
        return tensor.permute(2, 0, 1)

    raise ValueError(f"Unsupported image layout {tuple(tensor.shape)}. Expected CHW or HWC with 3 channels.")


def _load_frame_pair(dataset: LeRobotDataset, first_idx: int, second_idx: int, camera_key: str) -> torch.Tensor:
    first_item = dataset[first_idx]
    second_item = dataset[second_idx]
    first_image = _ensure_hwc_or_chw(first_item[camera_key])
    second_image = _ensure_hwc_or_chw(second_item[camera_key])
    return torch.stack((first_image, second_image), dim=0)


def _build_valid_pairs(dataset: LeRobotDataset, future_frames: int) -> tuple[np.ndarray, np.ndarray]:
    dataset._ensure_hf_dataset_loaded()
    episode_indices = np.asarray(dataset.hf_dataset["episode_index"], dtype=np.int64)
    num_frames = len(episode_indices)
    valid_mask = np.zeros(num_frames, dtype=np.uint8)
    pair_targets = np.full(num_frames, -1, dtype=np.int64)

    if future_frames < 1:
        raise ValueError(f"future_frames must be >= 1, got {future_frames}.")

    for idx in range(num_frames - future_frames):
        target_idx = idx + future_frames
        if episode_indices[idx] != episode_indices[target_idx]:
            continue
        valid_mask[idx] = 1
        pair_targets[idx] = target_idx

    return valid_mask, pair_targets


def _extract_latents(policy: LAMPolicy, video: torch.Tensor) -> torch.Tensor:
    return policy.extract_latents_from_video(video, latent_format=LATENT_FORMAT_CONTINUOUS)


def _run_export(
    *,
    dataset: LeRobotDataset,
    policy: LAMPolicy,
    camera_key: str,
    future_frames: int,
    batch_size: int,
    feature_name: str,
    valid_feature_name: str,
    output_dir: Path,
) -> tuple[Path, Path]:
    valid_mask, pair_targets = _build_valid_pairs(dataset, future_frames=future_frames)
    num_frames = int(valid_mask.shape[0])
    latents = np.full(
        (num_frames, policy.config.code_seq_len, policy.config.quant_dim),
        0.0,
        dtype=np.float32,
    )
    valid_indices = np.flatnonzero(valid_mask)

    logging.info(
        "Exporting %d valid frame pairs out of %d total frames using camera_key=%s, future_frames=%d.",
        len(valid_indices),
        num_frames,
        camera_key,
        future_frames,
    )

    if len(valid_indices) > 0:
        policy.eval()
        with torch.inference_mode():
            for start in range(0, len(valid_indices), batch_size):
                batch_indices = valid_indices[start : start + batch_size]
                frame_pairs = [
                    _load_frame_pair(
                        dataset=dataset,
                        first_idx=int(frame_idx),
                        second_idx=int(pair_targets[frame_idx]),
                        camera_key=camera_key,
                    )
                    for frame_idx in batch_indices
                ]
                batch = {camera_key: torch.stack(frame_pairs, dim=0)}
                video, valid_pair, _ = policy._extract_frame_pair(batch)
                if not bool(valid_pair.all().item()):
                    raise RuntimeError("Unexpected invalid pair in export batch.")
                latent_values = _extract_latents(policy=policy, video=video)
                latents[batch_indices] = latent_values.detach().to("cpu").numpy().astype(np.float32, copy=False)
                logging.info("Processed %d / %d valid frame pairs.", min(start + batch_size, len(valid_indices)), len(valid_indices))

    output_dir.mkdir(parents=True, exist_ok=True)
    latent_path = output_dir / f"{feature_name}.npy"
    valid_path = output_dir / f"{valid_feature_name}.npy"
    np.save(latent_path, latents, allow_pickle=False)
    np.save(valid_path, valid_mask.reshape(num_frames, 1), allow_pickle=False)
    return latent_path, valid_path


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    policy = LAMPolicy.from_pretrained(args.policy_path)
    device = _resolve_device(args.device, policy)
    policy.config.device = device
    policy.to(device)

    dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    camera_key = _resolve_camera_key(args.camera_key, policy, dataset)
    if args.future_frames is not None:
        future_frames = args.future_frames
    else:
        future_frames = int(policy.config.get_observation_delta_indices_for_fps(dataset.meta.fps)[1])

    latent_path, valid_path = _run_export(
        dataset=dataset,
        policy=policy,
        camera_key=camera_key,
        future_frames=future_frames,
        batch_size=args.batch_size,
        feature_name=args.feature_name,
        valid_feature_name=args.valid_feature_name,
        output_dir=Path(args.output_dir),
    )
    logging.info("Wrote %s", latent_path)
    logging.info("Wrote %s", valid_path)


if __name__ == "__main__":
    main()
