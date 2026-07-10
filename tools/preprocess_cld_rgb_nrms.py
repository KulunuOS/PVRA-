#!/usr/bin/env python3
"""Generate sampled cld_rgb_nrm tensors with selectable sampling policies.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import csv
import pickle as pkl
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import open3d as o3d
from PIL import Image


SAMPLE_VARIANTS = ("random", "mixture", "role_aware")


@dataclass(frozen=True)
class CameraInfo:
    dpt_k: np.ndarray
    depth_scale: float


def _natural_id(path: Path) -> int:
    return int(path.stem.split("_")[0])


def _read_camera_info(stage_dir: Path, image_id: int) -> CameraInfo:
    import json

    with (stage_dir / "scene_camera.json").open("r") as f:
        for line_idx, line in enumerate(f):
            if line_idx == image_id:
                record = json.loads(line)
                cam = record[str(image_id)]
                return CameraInfo(
                    dpt_k=np.asarray(cam["dpt_cam_K"], dtype=np.float32).reshape(3, 3),
                    depth_scale=float(cam["depth_scale"]),
                )
    raise IndexError(f"No camera record for image {image_id} in {stage_dir}")


def _back_project_depth(depth: np.ndarray, cam: CameraInfo) -> tuple[np.ndarray, np.ndarray]:
    """Match the depth-to-point-cloud convention used during PVRA preprocessing."""
    if depth.ndim > 2:
        depth = depth[:, :, 0]
    height, width = depth.shape
    xmap = np.array([[j for _ in range(width)] for j in range(height)])
    ymap = np.array([[i for i in range(width)] for _ in range(height)])

    valid = depth > 1e-6
    choose = valid.flatten().nonzero()[0].astype(np.uint32)
    if choose.size == 0:
        raise ValueError("Depth image has no valid points")

    dpt = depth.flatten()[choose][:, None].astype(np.float32)
    xmap_mskd = xmap.flatten()[choose][:, None].astype(np.float32)
    ymap_mskd = ymap.flatten()[choose][:, None].astype(np.float32)

    cam_cx, cam_cy = cam.dpt_k[0][2], cam.dpt_k[1][2]
    cam_fx, cam_fy = cam.dpt_k[0][0], cam.dpt_k[1][1]
    z = dpt / cam.depth_scale
    x = (ymap_mskd - cam_cx) * z / cam_fx
    y = (xmap_mskd - cam_cy) * z / cam_fy
    return np.concatenate((x, y, z), axis=1), choose


def _estimate_normals(points: np.ndarray) -> np.ndarray:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=50))
    normals = np.asarray(pcd.normals, dtype=np.float32)[:, :3]
    normals[np.isnan(normals)] = 0.0
    return normals


def _pad_or_trim(indices: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    if indices.size == 0:
        return indices
    if indices.size >= count:
        return rng.choice(indices, size=count, replace=False)
    repeats = int(np.ceil(count / indices.size))
    tiled = np.tile(indices, repeats)[:count]
    rng.shuffle(tiled)
    return tiled


def _weighted_choice(
    pool: np.ndarray,
    count: int,
    weights: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    if count <= 0 or pool.size == 0:
        return np.empty((0,), dtype=np.int64)
    replace = pool.size < count
    probs = None
    if weights is not None:
        probs = weights.astype(np.float64)
        total = probs.sum()
        probs = None if total <= 0 else probs / total
    return rng.choice(pool, size=count, replace=replace, p=probs)


def _sample_random(num_valid: int, n_points: int, rng: np.random.Generator) -> np.ndarray:
    return _pad_or_trim(np.arange(num_valid, dtype=np.int64), n_points, rng)


def _gaussian_weights(choose: np.ndarray, image_shape: tuple[int, int], sigma: float) -> np.ndarray:
    height, width = image_shape
    rows = choose // width
    cols = choose % width
    dx = (cols.astype(np.float64) - (width - 1) * 0.5) / width
    dy = (rows.astype(np.float64) - (height - 1) * 0.5) / height
    weights = np.exp(-0.5 * ((dx / sigma) ** 2 + (dy / sigma) ** 2))
    return weights.astype(np.float64)


def _sample_mixture(
    choose: np.ndarray,
    image_shape: tuple[int, int],
    n_points: int,
    gaussian_fraction: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    pool = np.arange(choose.size, dtype=np.int64)
    n_gaussian = int(round(n_points * gaussian_fraction))
    n_uniform = n_points - n_gaussian
    weights = _gaussian_weights(choose, image_shape, sigma)

    gaussian = _weighted_choice(pool, n_gaussian, weights, rng)
    if pool.size > gaussian.size:
        remaining = np.setdiff1d(pool, np.unique(gaussian), assume_unique=False)
    else:
        remaining = pool
    uniform = _weighted_choice(remaining, n_uniform, None, rng)
    sampled = np.concatenate((gaussian, uniform))
    if sampled.size < n_points:
        sampled = np.concatenate((sampled, _weighted_choice(pool, n_points - sampled.size, None, rng)))
    rng.shuffle(sampled)
    return sampled[:n_points]


def _sample_role_aware(
    labels: np.ndarray,
    stage: int,
    n_points: int,
    target_quota: int,
    base_quota: int,
    rng: np.random.Generator,
) -> np.ndarray:
    target_obj_id = stage + 1
    base_obj_id = stage
    target = np.where(labels == target_obj_id)[0].astype(np.int64)
    base = np.where(labels == base_obj_id)[0].astype(np.int64)
    context = np.where((labels != target_obj_id) & (labels != base_obj_id))[0].astype(np.int64)
    all_valid = np.arange(labels.size, dtype=np.int64)

    target_count = min(target_quota, n_points)
    base_count = min(base_quota, n_points - target_count)
    context_count = n_points - target_count - base_count

    parts = [
        _weighted_choice(target, target_count, None, rng),
        _weighted_choice(base, base_count, None, rng),
        _weighted_choice(context, context_count, None, rng),
    ]
    sampled = np.concatenate([part for part in parts if part.size])
    if sampled.size < n_points:
        sampled = np.concatenate((sampled, _weighted_choice(all_valid, n_points - sampled.size, None, rng)))
    rng.shuffle(sampled)
    return sampled[:n_points]


def _sample_indices(
    method: str,
    choose: np.ndarray,
    labels: np.ndarray,
    stage: int,
    image_shape: tuple[int, int],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> np.ndarray:
    if method == "random":
        return _sample_random(choose.size, args.n_points, rng)
    if method == "mixture":
        return _sample_mixture(
            choose,
            image_shape,
            args.n_points,
            args.gaussian_fraction,
            args.gaussian_sigma,
            rng,
        )
    if method == "role_aware":
        return _sample_role_aware(
            labels,
            stage,
            args.n_points,
            args.target_quota,
            args.base_quota,
            rng,
        )
    raise ValueError(f"Unsupported sampling method: {method}")


def _load_rgb_features(rgb_path: Path, choose: np.ndarray) -> np.ndarray:
    rgb = np.asarray(Image.open(rgb_path))[:, :, :3]
    channels = [rgb[:, :, channel].flatten()[choose].astype(np.float32) for channel in range(3)]
    return np.transpose(np.asarray(channels), (1, 0)).copy()


def _write_sample(
    output_stage: Path,
    method: str,
    image_id: int,
    cld_rgb_nrm: np.ndarray,
    labels: np.ndarray,
    choose: np.ndarray,
    overwrite: bool,
) -> bool:
    cld_dir = output_stage / f"cld_rgb_nrms_{method}"
    label_dir = output_stage / f"labels_{method}"
    cld_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    cld_path = cld_dir / f"{image_id}.pkl"
    label_path = label_dir / f"{image_id}.npy"
    if not overwrite and cld_path.exists() and label_path.exists():
        return False
    with cld_path.open("wb") as f:
        pkl.dump(cld_rgb_nrm.astype(np.float32), f)
    arr = np.asarray([labels.astype(np.int32), choose.astype(np.uint32)])
    np.save(label_path, arr)
    return True


def _summary_row(stage: int, image_id: int, method: str, labels: np.ndarray, wrote: bool) -> dict[str, int | str]:
    unique, counts = np.unique(labels, return_counts=True)
    row: dict[str, int | str] = {
        "stage": stage,
        "image_id": image_id,
        "method": method,
        "wrote": int(wrote),
        "total": int(labels.size),
    }
    for label, count in zip(unique, counts):
        row[f"label_{int(label)}"] = int(count)
    return row


def _iter_image_ids(stage_dir: Path, limit: int | None) -> Iterable[int]:
    ids = sorted(_natural_id(path) for path in (stage_dir / "rgb").glob("*.png"))
    return ids[:limit] if limit else ids


def process_stage(stage: int, method: str, args: argparse.Namespace) -> list[dict[str, int | str]]:
    source_stage = (args.source_root or args.dataset_root) / f"stage_{stage}"
    output_stage = args.output_root / f"stage_{stage}"
    rows: list[dict[str, int | str]] = []
    for image_id in _iter_image_ids(source_stage, args.limit):
        rgb_path = source_stage / "rgb" / f"{image_id}.png"
        depth_path = source_stage / "depth" / f"{image_id}.png"
        seg_path = source_stage / "seg_maps" / f"{image_id}_seg_map.npy"
        if not depth_path.exists() or not seg_path.exists():
            raise FileNotFoundError(f"Missing depth or segmap for stage {stage} image {image_id}")

        cam = _read_camera_info(source_stage, image_id)
        depth = np.asarray(Image.open(depth_path))
        segmap = np.load(seg_path)
        points, choose = _back_project_depth(depth, cam)
        full_labels = segmap.flatten()[choose].astype(np.int32)
        rgb_features = _load_rgb_features(rgb_path, choose)

        seed = args.seed + stage * 1_000_000 + image_id * 10 + SAMPLE_VARIANTS.index(method)
        rng = np.random.default_rng(seed)
        selected = _sample_indices(method, choose, full_labels, stage, depth.shape[:2], args, rng)

        sampled_points = points[selected]
        sampled_rgb = rgb_features[selected]
        sampled_labels = full_labels[selected]
        sampled_choose = choose[selected]
        normals = _estimate_normals(sampled_points)
        cld_rgb_nrm = np.concatenate((sampled_points, sampled_rgb, normals), axis=1)

        wrote = _write_sample(output_stage, method, image_id, cld_rgb_nrm, sampled_labels, sampled_choose, args.overwrite)
        rows.append(_summary_row(stage, image_id, method, sampled_labels, wrote))
    return rows


def write_summary(output_root: Path, method: str, rows: list[dict[str, int | str]]) -> Path:
    summary_dir = output_root / "preprocessing_summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    path = summary_dir / f"{method}_summary.csv"
    keys = sorted({key for row in rows for key in row.keys()})
    preferred = ["stage", "image_id", "method", "wrote", "total"]
    fieldnames = preferred + [key for key in keys if key not in preferred]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=None, help="Source dataset root with full RGB/depth/segmentation files. Defaults to --dataset-root.")
    parser.add_argument("--output-root", type=Path, default=Path("datasets/Nema17_reducer_dataset"))
    parser.add_argument("--methods", nargs="+", choices=SAMPLE_VARIANTS, default=list(SAMPLE_VARIANTS))
    parser.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--n-points", type=int, default=12288)
    parser.add_argument("--seed", type=int, default=20260704)
    parser.add_argument("--limit", type=int, default=0, help="Optional image limit per stage for smoke tests")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--gaussian-fraction", type=float, default=0.7)
    parser.add_argument("--gaussian-sigma", type=float, default=0.30)
    parser.add_argument("--target-quota", type=int, default=4096)
    parser.add_argument("--base-quota", type=int, default=4096)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.limit = args.limit or None
    for method in args.methods:
        rows: list[dict[str, int | str]] = []
        for stage in args.stages:
            print(f"processing method={method} stage={stage}")
            rows.extend(process_stage(stage, method, args))
        summary_path = write_summary(args.output_root, method, rows)
        print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
