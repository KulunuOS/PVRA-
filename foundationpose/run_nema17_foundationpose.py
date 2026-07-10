#!/usr/bin/env python3
"""Run FoundationPose on Nema17 reducer samples and export predicted poses.

This script is intended to run inside an independently installed FoundationPose environment. It reads the PVRA/Nema17 staged dataset,
uses oracle target/base masks from the dataset segmentation maps or exported
PVRA role masks, and writes a pose CSV that can be evaluated later from the
PVRA workspace.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


def _log(message: str) -> None:
    print(f"[nema17-foundationpose] {message}", flush=True)


def _append_foundationpose_path(foundationpose_root: str) -> None:
    root = Path(foundationpose_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"FoundationPose root not found: {root}")
    sys.path.insert(0, str(root))


def _load_json_line(path: Path, image_id: int) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            if line_no == image_id:
                data = json.loads(line)
                return data[str(image_id)]
    raise IndexError(f"No image {image_id} in {path}")


def _transform_from_json(rotation: Iterable[float], translation_mm: Iterable[float]) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    pose[:3, 3] = np.asarray(translation_mm, dtype=np.float64).reshape(3) * 0.001
    return pose


def _scene_pose(scene_entries: list[dict], object_id_one_based: int) -> np.ndarray:
    zero_based = str(object_id_one_based - 1)
    entry = next(item for item in scene_entries if str(item["obj_id"]) == zero_based)
    return _transform_from_json(entry["cam_R_m2c"], entry["cam_t_m2c"])


def _camera_info(stage_dir: Path, image_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cam = _load_json_line(stage_dir / "scene_camera.json", image_id)
    cam_k = np.asarray(cam["cam_K"], dtype=np.float64).reshape(3, 3)
    dpt_k = np.asarray(cam["dpt_cam_K"], dtype=np.float64).reshape(3, 3)
    dpt_world = _transform_from_json(cam["dptopt_cam_R_w2c"], cam["dptopt_cam_t_w2c"])
    rgb_world = _transform_from_json(cam["cam_R_w2c"], cam["cam_t_w2c"])
    dpt_cam_t = np.linalg.inv(dpt_world) @ rgb_world
    return cam_k, dpt_k, dpt_cam_t, dpt_world, rgb_world


def _sorted_stage_dirs(dataset_root: Path, stages: list[int]) -> list[Path]:
    stage_dirs = []
    for stage in stages:
        stage_dir = dataset_root / f"stage_{stage}"
        if not stage_dir.is_dir():
            raise FileNotFoundError(stage_dir)
        stage_dirs.append(stage_dir)
    return stage_dirs


@dataclass(frozen=True)
class LocatedSample:
    stage: int
    image_id: int


def _stage_lengths(dataset_root: Path, stages: list[int]) -> list[int]:
    lengths = []
    for stage_dir in _sorted_stage_dirs(dataset_root, stages):
        lengths.append(len(list((stage_dir / "rgb").glob("*.png"))))
    return lengths


def _locate_global_index(global_index: int, stages: list[int], lengths: list[int]) -> LocatedSample:
    remaining = int(global_index)
    for stage, length in zip(stages, lengths):
        if remaining < length:
            return LocatedSample(stage=stage, image_id=remaining)
        remaining -= length
    raise IndexError(f"Global index {global_index} is outside staged dataset length {sum(lengths)}")


def _load_indices(args: argparse.Namespace, dataset_root: Path, stages: list[int]) -> list[int]:
    if args.indices_file:
        with open(args.indices_file, "r", encoding="utf-8") as handle:
            indices = [int(index) for index in json.load(handle)]
    else:
        lengths = _stage_lengths(dataset_root, stages)
        indices = list(range(sum(lengths)))
        if args.start_index:
            indices = indices[args.start_index :]
        if args.stop_index:
            indices = indices[: max(0, args.stop_index - args.start_index)]
    if args.max_samples:
        indices = indices[: args.max_samples]
    return indices


def _find_mesh(mesh_root: Path, object_id: int, extensions: tuple[str, ...]) -> Path:
    stems = [
        f"obj_{object_id:06d}",
        f"{object_id}",
        f"obj_{object_id}",
    ]
    for stem in stems:
        for ext in extensions:
            path = mesh_root / f"{stem}{ext}"
            if path.exists():
                return path
    raise FileNotFoundError(
        f"No mesh for object {object_id} in {mesh_root}. Tried stems {stems} and extensions {extensions}."
    )


def _load_mask(stage_dir: Path, image_id: int, object_id: int, mask_label_offset: int) -> np.ndarray:
    candidates = [
        stage_dir / "seg_maps" / f"{image_id}_seg_map.npy",
        stage_dir / "seg_maps" / f"{image_id}.npy",
        stage_dir / "masks" / f"{image_id}.png",
    ]
    existing = next((path for path in candidates if path.exists()), None)
    if existing is None:
        raise FileNotFoundError(f"No segmentation map/mask found for stage {stage_dir.name} image {image_id}")
    if existing.suffix == ".npy":
        seg = np.load(existing)
    else:
        import cv2

        seg = cv2.imread(str(existing), -1)
    mask_value = int(object_id) + int(mask_label_offset)
    return np.asarray(seg == mask_value, dtype=bool)


def _load_pvra_masks(mask_root: Path, stage: int, image_id: int) -> tuple[np.ndarray, np.ndarray]:
    path = mask_root / f"stage_{stage}" / f"{image_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"No PVRA mask file found: {path}")
    data = np.load(path)
    return np.asarray(data["target_mask"], dtype=bool), np.asarray(data["base_mask"], dtype=bool)


def _load_rgb_depth(stage_dir: Path, image_id: int, depth_scale: float) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    rgb_bgr = cv2.imread(str(stage_dir / "rgb" / f"{image_id}.png"), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(stage_dir / "rgb" / f"{image_id}.png")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth_raw = cv2.imread(str(stage_dir / "depth" / f"{image_id}.png"), cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(stage_dir / "depth" / f"{image_id}.png")
    depth = np.asarray(depth_raw, dtype=np.float32) * float(depth_scale)
    depth[depth < 0.001] = 0.0
    return rgb, depth


def _align_depth_to_rgb_frame(
    depth: np.ndarray,
    dpt_k: np.ndarray,
    cam_k: np.ndarray,
    depth_to_rgb: np.ndarray,
    rgb_shape: tuple[int, int, int],
) -> np.ndarray:
    """Project depth-optical depth into the RGB camera image frame.

    The dataset stores RGB/masks in the RGB camera frame and depth in the
    depth-optical frame. FoundationPose expects rgb, depth, mask, and K to share
    one image frame, so RGB-frame inference needs a z-buffered RGB-frame depth
    map.
    """
    height, width = int(rgb_shape[0]), int(rgb_shape[1])
    aligned = np.zeros((height, width), dtype=np.float32)
    valid_v, valid_u = np.nonzero(depth > 0)
    if len(valid_u) == 0:
        return aligned

    z = depth[valid_v, valid_u].astype(np.float64)
    x = (valid_u.astype(np.float64) - dpt_k[0, 2]) * z / dpt_k[0, 0]
    y = (valid_v.astype(np.float64) - dpt_k[1, 2]) * z / dpt_k[1, 1]
    points_depth = np.vstack((x, y, z, np.ones_like(z)))

    points_rgb = depth_to_rgb @ points_depth
    z_rgb = points_rgb[2]
    valid = z_rgb > 0
    if not np.any(valid):
        return aligned

    u_rgb = np.rint((cam_k[0, 0] * points_rgb[0, valid] / z_rgb[valid]) + cam_k[0, 2]).astype(np.int64)
    v_rgb = np.rint((cam_k[1, 1] * points_rgb[1, valid] / z_rgb[valid]) + cam_k[1, 2]).astype(np.int64)
    z_valid = z_rgb[valid].astype(np.float32)

    inside = (u_rgb >= 0) & (u_rgb < width) & (v_rgb >= 0) & (v_rgb < height)
    if not np.any(inside):
        return aligned

    u_rgb = u_rgb[inside]
    v_rgb = v_rgb[inside]
    z_valid = z_valid[inside]
    flat_index = v_rgb * width + u_rgb
    order = np.argsort(z_valid)[::-1]
    aligned_flat = aligned.reshape(-1)
    aligned_flat[flat_index[order]] = z_valid[order]
    return aligned


def _align_rgb_to_depth_frame(
    rgb: np.ndarray,
    depth: np.ndarray,
    dpt_k: np.ndarray,
    cam_k: np.ndarray,
    dpt_world: np.ndarray,
    rgb_world: np.ndarray,
) -> np.ndarray:
    """Sample RGB-camera colors into the depth-optical image frame.

    Nema17 `seg_maps` align with the raw depth image. FoundationPose needs RGB,
    depth, mask, and K in the same image frame, so the depth-optical path keeps
    raw depth/masks and warps RGB colors onto valid depth pixels.
    """
    height, width = depth.shape[:2]
    aligned = np.zeros((height, width, 3), dtype=rgb.dtype)
    valid_v, valid_u = np.nonzero(depth > 0)
    if len(valid_u) == 0:
        return aligned

    z = depth[valid_v, valid_u].astype(np.float64)
    x = (valid_u.astype(np.float64) - dpt_k[0, 2]) * z / dpt_k[0, 0]
    y = (valid_v.astype(np.float64) - dpt_k[1, 2]) * z / dpt_k[1, 1]
    points_depth = np.vstack((x, y, z, np.ones_like(z)))

    depth_to_rgb = rgb_world @ np.linalg.inv(dpt_world)
    points_rgb = depth_to_rgb @ points_depth
    z_rgb = points_rgb[2]
    valid = z_rgb > 0
    if not np.any(valid):
        return aligned

    u_rgb = np.rint((cam_k[0, 0] * points_rgb[0, valid] / z_rgb[valid]) + cam_k[0, 2]).astype(np.int64)
    v_rgb = np.rint((cam_k[1, 1] * points_rgb[1, valid] / z_rgb[valid]) + cam_k[1, 2]).astype(np.int64)
    depth_u = valid_u[valid]
    depth_v = valid_v[valid]

    inside = (u_rgb >= 0) & (u_rgb < rgb.shape[1]) & (v_rgb >= 0) & (v_rgb < rgb.shape[0])
    if not np.any(inside):
        return aligned

    aligned[depth_v[inside], depth_u[inside]] = rgb[v_rgb[inside], u_rgb[inside]]
    return aligned


def _best_rgb_aligned_depth(
    depth: np.ndarray,
    dpt_k: np.ndarray,
    cam_k: np.ndarray,
    dpt_cam_t: np.ndarray,
    dpt_world: np.ndarray,
    rgb_world: np.ndarray,
    rgb_shape: tuple[int, int, int],
) -> tuple[np.ndarray, str]:
    candidates = [
        ("rgb_w2c_inv_depth_w2c", rgb_world @ np.linalg.inv(dpt_world)),
        ("inv_rgb_w2c_depth_w2c", np.linalg.inv(rgb_world) @ dpt_world),
        ("inv_dpt_cam_T", np.linalg.inv(dpt_cam_t)),
        ("dpt_cam_T", dpt_cam_t),
    ]
    best_depth = None
    best_name = ""
    best_count = -1
    for name, transform in candidates:
        aligned = _align_depth_to_rgb_frame(depth, dpt_k, cam_k, transform, rgb_shape)
        valid_count = int((aligned > 0).sum())
        _log(f"rgb depth alignment candidate={name} valid_pixels={valid_count}")
        if valid_count > best_count:
            best_depth = aligned
            best_name = name
            best_count = valid_count
    if best_depth is None:
        raise ValueError("could not align depth into rgb frame")
    _log(f"rgb depth alignment selected={best_name} valid_pixels={best_count}")
    return best_depth, best_name


def _flatten_pose(prefix: str, pose: np.ndarray) -> dict[str, float]:
    pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    return {f"{prefix}_{r}{c}": float(pose[r, c]) for r in range(4) for c in range(4)}


def _empty_pose(prefix: str) -> dict[str, str]:
    return {f"{prefix}_{r}{c}": "" for r in range(4) for c in range(4)}


def _result_fieldnames() -> list[str]:
    fields = [
        "global_index",
        "stage",
        "image_id",
        "target_obj_id",
        "base_obj_id",
        "status",
        "target_status",
        "base_status",
        "pose_frame",
        "message",
    ]
    for prefix in ("target_pose", "base_pose", "assembly_pose"):
        fields.extend(f"{prefix}_{r}{c}" for r in range(4) for c in range(4))
    return fields


class FoundationPoseRunner:
    def __init__(self, args: argparse.Namespace):
        _append_foundationpose_path(args.foundationpose_root)
        from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor, dr, set_logging_format, set_seed
        import torch
        import trimesh

        self.FoundationPose = FoundationPose
        self.ScorePredictor = ScorePredictor
        self.PoseRefinePredictor = PoseRefinePredictor
        self.dr = dr
        self.torch = torch
        self.trimesh = trimesh
        self.args = args
        set_logging_format()
        set_seed(args.seed)
        if args.device.startswith("cuda"):
            self.torch.cuda.set_device(args.device)
        self.scorer = ScorePredictor()
        self.refiner = PoseRefinePredictor()
        self.estimators = {}

    def estimator_for(self, object_id: int):
        if object_id in self.estimators:
            _log(f"estimator cache hit object_id={object_id}")
            return self.estimators[object_id]
        mesh_path = _find_mesh(
            Path(self.args.mesh_root),
            object_id,
            tuple(ext if ext.startswith(".") else f".{ext}" for ext in self.args.mesh_extensions),
        )
        _log(f"loading mesh object_id={object_id} path={mesh_path}")
        mesh = self.trimesh.load(str(mesh_path), force="mesh")
        if not hasattr(mesh, "vertices") or len(mesh.vertices) == 0:
            raise ValueError(f"Loaded mesh has no vertices: {mesh_path}")
        if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
            raise ValueError(f"FoundationPose requires a renderable mesh with faces, got: {mesh_path}")
        _log(f"mesh loaded object_id={object_id} vertices={len(mesh.vertices)} faces={len(mesh.faces)}")
        glctx = self.dr.RasterizeCudaContext(device=self.args.device)
        est = self.FoundationPose(
            model_pts=mesh.vertices.copy(),
            model_normals=mesh.vertex_normals.copy(),
            mesh=mesh,
            scorer=self.scorer,
            refiner=self.refiner,
            debug_dir=self.args.debug_dir,
            debug=self.args.debug,
            glctx=glctx,
        )
        if hasattr(est, "to_device"):
            est.to_device(self.args.device)
        self.estimators[object_id] = est
        _log(f"estimator ready object_id={object_id} device={self.args.device}")
        return est

    def register(self, object_id: int, k: np.ndarray, rgb: np.ndarray, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
        mask_pixels = int(mask.sum())
        if mask_pixels < self.args.min_mask_pixels:
            raise ValueError(f"too few mask pixels: {mask_pixels}")
        est = self.estimator_for(object_id)
        _log(f"register start object_id={object_id} mask_pixels={mask_pixels} refine_iter={self.args.est_refine_iter}")
        start_time = time.time()
        pose = np.asarray(
            est.register(
                K=k,
                rgb=rgb,
                depth=depth,
                ob_mask=mask.astype(bool),
                iteration=self.args.est_refine_iter,
            ),
            dtype=np.float64,
        ).reshape(4, 4)
        _log(f"register done object_id={object_id} elapsed_sec={time.time() - start_time:.2f}")
        return pose


def run(args: argparse.Namespace) -> None:
    dataset_root = Path(args.dataset_root)
    stages = [int(stage) for stage in args.stages]
    stage_lengths = _stage_lengths(dataset_root, stages)
    indices = _load_indices(args, dataset_root, stages)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.mesh_root:
        args.mesh_root = str(dataset_root / "model_meshes")
    _log("startup")
    _log(f"foundationpose_root={args.foundationpose_root}")
    _log(f"dataset_root={dataset_root}")
    _log(f"mesh_root={args.mesh_root}")
    _log(f"output_dir={output_dir}")
    _log(f"indices_file={args.indices_file or '<all staged indices>'}")
    _log(f"stages={stages} stage_lengths={stage_lengths} total_indices={len(indices)}")
    _log(f"camera_frame={args.camera_frame} depth_scale={args.depth_scale} device={args.device}")
    runner = FoundationPoseRunner(args)

    csv_path = output_dir / "foundationpose_predictions.csv"
    metadata_path = output_dir / "foundationpose_predictions_metadata.json"
    _log(f"writing metadata={metadata_path}")
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset_root": str(dataset_root),
                "indices_file": args.indices_file,
                "stages": stages,
                "camera_frame": args.camera_frame,
                "pose_frame": "depth_optical",
                "mask_source": args.mask_source,
                "pvra_mask_dir": args.pvra_mask_dir,
                "mask_label_offset": args.mask_label_offset,
                "depth_scale": args.depth_scale,
                "est_refine_iter": args.est_refine_iter,
                "min_aligned_depth_pixels": args.min_aligned_depth_pixels,
            },
            handle,
            indent=2,
        )
        handle.write("\n")

    _log(f"writing predictions={csv_path}")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_result_fieldnames())
        writer.writeheader()
        for count, global_index in enumerate(indices, start=1):
            sample_start_time = time.time()
            located = _locate_global_index(global_index, stages, stage_lengths)
            stage_dir = dataset_root / f"stage_{located.stage}"
            target_obj_id = located.stage + 1
            base_obj_id = located.stage
            _log(
                "sample start "
                f"{count}/{len(indices)} global_index={global_index} "
                f"stage={located.stage} image_id={located.image_id} "
                f"target_obj_id={target_obj_id} base_obj_id={base_obj_id}"
            )
            row = {
                "global_index": global_index,
                "stage": located.stage,
                "image_id": located.image_id,
                "target_obj_id": target_obj_id,
                "base_obj_id": base_obj_id,
                "status": "processed",
                "target_status": "processed",
                "base_status": "processed",
                "pose_frame": "depth_optical",
                "message": "",
                **_empty_pose("target_pose"),
                **_empty_pose("base_pose"),
                **_empty_pose("assembly_pose"),
            }
            try:
                _log("loading rgb/depth")
                rgb, depth = _load_rgb_depth(stage_dir, located.image_id, args.depth_scale)
                _log(f"rgb/depth loaded rgb_shape={rgb.shape} depth_shape={depth.shape} valid_depth_pixels={int((depth > 0).sum())}")
                _log("loading camera info")
                cam_k, dpt_k, dpt_cam_t, dpt_world, rgb_world = _camera_info(stage_dir, located.image_id)
                if args.camera_frame == "rgb":
                    _log("aligning depth into rgb camera frame")
                    depth, depth_alignment = _best_rgb_aligned_depth(
                        depth,
                        dpt_k,
                        cam_k,
                        dpt_cam_t,
                        dpt_world,
                        rgb_world,
                        rgb.shape,
                    )
                    aligned_valid_pixels = int((depth > 0).sum())
                    _log(f"rgb-aligned depth valid_pixels={aligned_valid_pixels} method={depth_alignment}")
                    if aligned_valid_pixels < args.min_aligned_depth_pixels:
                        raise ValueError(
                            "too few rgb-aligned depth pixels: "
                            f"{aligned_valid_pixels} < {args.min_aligned_depth_pixels}"
                        )
                    k = cam_k
                else:
                    _log("aligning rgb into depth optical frame")
                    rgb = _align_rgb_to_depth_frame(rgb, depth, dpt_k, cam_k, dpt_world, rgb_world)
                    _log(f"depth-frame rgb valid_pixels={int(np.any(rgb > 0, axis=2).sum())}")
                    k = dpt_k
                _log(f"loading masks source={args.mask_source}")
                if args.mask_source == "pvra_prediction":
                    if not args.pvra_mask_dir:
                        raise ValueError("--pvra-mask-dir is required when --mask-source=pvra_prediction")
                    target_mask, base_mask = _load_pvra_masks(Path(args.pvra_mask_dir), located.stage, located.image_id)
                else:
                    target_mask = _load_mask(stage_dir, located.image_id, target_obj_id, args.mask_label_offset)
                    base_mask = _load_mask(stage_dir, located.image_id, base_obj_id, args.mask_label_offset)
                _log(f"mask pixels target={int(target_mask.sum())} base={int(base_mask.sum())}")
                _log("target registration")
                target_pose = runner.register(target_obj_id, k, rgb, depth, target_mask)
                _log("target registration done")
                _log("base registration")
                base_pose = runner.register(base_obj_id, k, rgb, depth, base_mask)
                _log("base registration done")
                if args.camera_frame == "rgb":
                    _log("converting poses from rgb frame to depth optical frame")
                    target_pose = dpt_cam_t @ target_pose
                    base_pose = dpt_cam_t @ base_pose

                _log("computing known assembly transform")
                scene = _load_json_line(stage_dir / "scene_gt.json", located.image_id)
                next_scene = _load_json_line(dataset_root / f"stage_{located.stage + 1}" / "scene_gt.json", located.image_id)
                gt_base_eval = dpt_cam_t @ _scene_pose(scene, base_obj_id)
                gt_assembly_eval = dpt_cam_t @ _scene_pose(next_scene, target_obj_id)
                base_to_target_assembled = np.linalg.inv(gt_base_eval) @ gt_assembly_eval
                assembly_pose = base_pose @ base_to_target_assembled
                _log("assembly pose computed")
                row.update(_flatten_pose("target_pose", target_pose))
                row.update(_flatten_pose("base_pose", base_pose))
                row.update(_flatten_pose("assembly_pose", assembly_pose))
            except Exception as exc:
                row["status"] = f"error:{type(exc).__name__}"
                row["target_status"] = row["status"]
                row["base_status"] = row["status"]
                row["message"] = str(exc)
                _log(f"sample error global_index={global_index} status={row['status']} message={exc}")
                traceback.print_exc()
            writer.writerow(row)
            handle.flush()
            _log(
                f"sample done {count}/{len(indices)} global_index={global_index} "
                f"status={row['status']} elapsed_sec={time.time() - sample_start_time:.2f}"
            )

    _log(f"predictions={csv_path}")
    _log(f"metadata={metadata_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    default_fp_root = Path(__file__).resolve().parents[1] / "code" / "FoundationPose"
    parser.add_argument("--foundationpose-root", default=str(default_fp_root))
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--indices-file", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mesh-root", default="")
    parser.add_argument("--mesh-extensions", nargs="+", default=[".obj", ".ply", ".stl"])
    parser.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stop-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--camera-frame", choices=["depth_optical", "rgb"], default="depth_optical")
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument("--mask-source", choices=["oracle", "pvra_prediction"], default="oracle")
    parser.add_argument("--pvra-mask-dir", default="")
    parser.add_argument("--mask-label-offset", type=int, default=0)
    parser.add_argument("--min-mask-pixels", type=int, default=50)
    parser.add_argument("--min-aligned-depth-pixels", type=int, default=100)
    parser.add_argument("--est-refine-iter", type=int, default=5)
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--debug-dir", default="debug_nema17")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
