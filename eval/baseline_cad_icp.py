#!/usr/bin/env python3
"""Evaluate an oracle CAD-ICP baseline for PVRA assembly pose estimation.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import open3d as o3d
import torch

from eval.concat_dataset import concat_with_get
from eval.metrics import MetricRecorder, Metrics
from eval.pose import homogeneous_from_rt, transform_pose
from lib.dataloader_v5 import Dataset


def _safe_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _parse_thresholds(value: str) -> tuple[float, ...]:
    if not value:
        return ()
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _parse_stages(value: str) -> list[str] | None:
    if not value:
        return None
    stages = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        stages.append(item if item.startswith("stage_") else f"stage_{int(item)}")
    return stages


def _prediction_indices(prediction_dir: str) -> list[int]:
    batch_files = sorted(glob.glob(os.path.join(prediction_dir, "batch_*.pt")))
    if not batch_files:
        raise FileNotFoundError(f"No batch_*.pt files found in {prediction_dir}")
    indices: list[int] = []
    for batch_file in batch_files:
        batch = _safe_load(batch_file)
        indices.extend(int(idx) for idx in batch["index"])
    return indices


def _prediction_batches(prediction_dir: str) -> dict[int, tuple[dict, int]]:
    batch_files = sorted(glob.glob(os.path.join(prediction_dir, "batch_*.pt")))
    if not batch_files:
        raise FileNotFoundError(f"No batch_*.pt files found in {prediction_dir}")
    batches: dict[int, tuple[dict, int]] = {}
    for batch_file in batch_files:
        batch = _safe_load(batch_file)
        for item_idx, global_index in enumerate(batch["index"]):
            batches[int(global_index)] = (batch, int(item_idx))
    return batches


def _prediction_masks(
    logits_raw: torch.Tensor,
    n_points: int,
    target_obj_id: int,
    base_obj_id: int,
) -> torch.Tensor:
    if logits_raw.dim() == 2 and logits_raw.shape[0] <= 6:
        logits = logits_raw.permute(1, 0).contiguous()
    else:
        logits = logits_raw.reshape(n_points, -1)
    predictions = torch.argmax(logits, dim=1).reshape(-1)
    if logits.shape[1] <= 3:
        return predictions.long()
    compact = torch.zeros_like(predictions, dtype=torch.long)
    compact[predictions == target_obj_id] = 1
    compact[predictions == base_obj_id] = 2
    return compact


def _load_model_pcd(
    dataset,
    global_index: int,
    obj_id: int,
    voxel_size: float,
    model_pcd_root: str = "",
) -> o3d.geometry.PointCloud:
    path = os.path.join(dataset.get_pcd_path(global_index), f"obj_{obj_id:06d}.ply")
    if not os.path.exists(path) and model_pcd_root:
        path = os.path.join(model_pcd_root, f"obj_{obj_id:06d}.ply")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    pcd = o3d.io.read_point_cloud(path)
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)
    return pcd


def _observed_pcd(points: np.ndarray, voxel_size: float) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)
    return pcd


def _centroid_init(source: o3d.geometry.PointCloud, target: o3d.geometry.PointCloud) -> np.ndarray:
    source_points = np.asarray(source.points)
    target_points = np.asarray(target.points)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = target_points.mean(axis=0) - source_points.mean(axis=0)
    return transform


def _pca_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = points.mean(axis=0)
    centered = points - centroid
    cov = centered.T @ centered / max(len(points) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    axes = eigvecs[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1.0
    return centroid, axes


def _pca_inits(source: o3d.geometry.PointCloud, target: o3d.geometry.PointCloud) -> list[np.ndarray]:
    source_points = np.asarray(source.points)
    target_points = np.asarray(target.points)
    if len(source_points) < 3 or len(target_points) < 3:
        return [_centroid_init(source, target)]

    source_centroid, source_axes = _pca_axes(source_points)
    target_centroid, target_axes = _pca_axes(target_points)
    sign_flips = (
        np.diag([1.0, 1.0, 1.0]),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    )

    transforms = []
    for flip in sign_flips:
        rotation = target_axes @ flip @ source_axes.T
        if np.linalg.det(rotation) < 0:
            continue
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation
        transform[:3, 3] = target_centroid - rotation @ source_centroid
        transforms.append(transform)
    return transforms or [_centroid_init(source, target)]


def _estimate_features(pcd: o3d.geometry.PointCloud, voxel_size: float):
    normal_radius = max(voxel_size * 2.0, 0.005)
    feature_radius = max(voxel_size * 5.0, 0.015)
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30)
    )
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=feature_radius, max_nn=100),
    )


def _global_ransac_init(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float,
) -> np.ndarray:
    if len(source.points) < 4 or len(target.points) < 4:
        return _centroid_init(source, target)

    source_feature = _estimate_features(source, voxel_size)
    target_feature = _estimate_features(target, voxel_size)
    distance_threshold = max(voxel_size * 4.0, 0.01)
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source,
        target,
        source_feature,
        target_feature,
        True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3,
        [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(50000, 0.999),
    )
    if not np.isfinite(result.transformation).all() or result.fitness == 0:
        return _centroid_init(source, target)
    return np.asarray(result.transformation)


def _register_icp(
    model_pcd: o3d.geometry.PointCloud,
    observed_pcd: o3d.geometry.PointCloud,
    max_correspondence_distance: float,
    max_iterations: int,
    voxel_size: float,
    init_method: str,
) -> tuple[np.ndarray, float, float]:
    if init_method == "fpfh":
        inits = [_global_ransac_init(model_pcd, observed_pcd, voxel_size)]
    elif init_method == "centroid":
        inits = [_centroid_init(model_pcd, observed_pcd)]
    elif init_method == "pca":
        inits = _pca_inits(model_pcd, observed_pcd)
    else:
        raise ValueError(f"Unsupported init method: {init_method}")
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations)
    best_result = None
    for init in inits:
        result = o3d.pipelines.registration.registration_icp(
            model_pcd,
            observed_pcd,
            max_correspondence_distance,
            init,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria,
        )
        if best_result is None:
            best_result = result
            continue
        if result.fitness > best_result.fitness:
            best_result = result
        elif result.fitness == best_result.fitness and result.inlier_rmse < best_result.inlier_rmse:
            best_result = result
    return np.asarray(best_result.transformation), float(best_result.fitness), float(best_result.inlier_rmse)


def _step_from_stage_name(stage_name: str) -> int:
    return int(stage_name.split("_")[1])


def evaluate_cad_icp(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    try:
        o3d.utility.random.seed(args.seed)
    except AttributeError:
        pass

    dataset = concat_with_get(
        args.dataset_root,
        Dataset,
        viz=False,
        stage_names=args.stages,
        sample_variant=args.sample_variant,
    )
    recorder = MetricRecorder(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.prediction_dir:
        indices = _prediction_indices(args.prediction_dir)
    else:
        indices = list(range(len(dataset)))
    prediction_batches = (
        _prediction_batches(args.prediction_dir)
        if args.segmentation_source == "pvra_prediction"
        else {}
    )
    if args.max_samples:
        indices = indices[: args.max_samples]

    diagnostics: list[dict[str, float | int | str]] = []
    processed = 0
    skipped = 0

    for global_index in indices:
        try:
            loc = dataset.locate(global_index)
            labels, cld_rgb_nrm, _choose, _rgb, _asmb_gt, _kp_gt, rts, _base_obj_id = dataset.get_item(global_index)
            _K, _dpt_K, _cam_scale, _dpt_opt_world_T, _cam_world_T, dpt_cam_T = dataset.get_cam_info(global_index)

            point_cloud = cld_rgb_nrm[:, :3].numpy()
            target_obj_id = dataset.get_target_obj_id(global_index)
            base_obj_id = dataset.get_base_obj_id(global_index)
            gt_labels = labels.reshape(-1).long()
            if args.segmentation_source == "pvra_prediction":
                batch, item_idx = prediction_batches[global_index]
                role_labels = _prediction_masks(
                    batch["batch_pred_rgbd_seg"][item_idx],
                    gt_labels.numel(),
                    target_obj_id,
                    base_obj_id,
                )
            else:
                role_labels = gt_labels

            target_points = point_cloud[role_labels.numpy().reshape(-1) == 1]
            base_points = point_cloud[role_labels.numpy().reshape(-1) == 2]
            if len(target_points) < args.min_points or len(base_points) < args.min_points:
                skipped += 1
                diagnostics.append(
                    {
                        "global_index": global_index,
                        "step": _step_from_stage_name(loc.stage_name),
                        "status": "skipped_too_few_points",
                        "init": args.init,
                        "segmentation_source": args.segmentation_source,
                        "target_points": len(target_points),
                        "base_points": len(base_points),
                    }
                )
                continue

            target_model = _load_model_pcd(
                dataset,
                global_index,
                target_obj_id,
                args.voxel_size,
                args.model_pcd_root,
            )
            base_model = _load_model_pcd(
                dataset,
                global_index,
                base_obj_id,
                args.voxel_size,
                args.model_pcd_root,
            )
            target_observed = _observed_pcd(target_points, args.voxel_size)
            base_observed = _observed_pcd(base_points, args.voxel_size)

            pred_target_pose, target_fitness, target_rmse = _register_icp(
                target_model,
                target_observed,
                args.icp_distance,
                args.max_iterations,
                args.voxel_size,
                args.init,
            )
            pred_base_pose, base_fitness, base_rmse = _register_icp(
                base_model,
                base_observed,
                args.icp_distance,
                args.max_iterations,
                args.voxel_size,
                args.init,
            )

            gt_target_pose_cam = homogeneous_from_rt(rts[target_obj_id - 1].numpy())
            gt_base_pose_cam = homogeneous_from_rt(rts[base_obj_id - 1].numpy())
            gt_assembly_pose_cam = dataset.get_target_assembled_pose_cam(global_index)
            gt_target_pose = transform_pose(dpt_cam_T, gt_target_pose_cam)
            gt_base_pose = transform_pose(dpt_cam_T, gt_base_pose_cam)
            gt_assembly_pose = transform_pose(dpt_cam_T, gt_assembly_pose_cam)

            base_to_target_assembled = np.linalg.inv(gt_base_pose) @ gt_assembly_pose
            pred_assembly_pose = pred_base_pose @ base_to_target_assembled

            metrics = Metrics(
                pred_seg=role_labels,
                pred_obj_pose=pred_target_pose,
                pred_asmb_pose=pred_assembly_pose,
                gt_seg=gt_labels,
                gt_obj_pose=gt_target_pose,
                gt_asmb_pose=gt_assembly_pose,
                step=_step_from_stage_name(loc.stage_name),
                sample_index=loc.local_idx,
                global_index=global_index,
                dataset=dataset,
                root_path=args.dataset_root,
                sla_mode=args.sla_mode,
                mssd_threshold=args.mssd_threshold,
            )
            recorder.append(metrics.calculate())
            diagnostics.append(
                {
                    "global_index": global_index,
                    "step": _step_from_stage_name(loc.stage_name),
                    "status": "processed",
                    "init": args.init,
                    "segmentation_source": args.segmentation_source,
                    "target_points": len(target_points),
                    "base_points": len(base_points),
                    "target_fitness": target_fitness,
                    "target_rmse": target_rmse,
                    "base_fitness": base_fitness,
                    "base_rmse": base_rmse,
                }
            )
            processed += 1
        except Exception as exc:
            skipped += 1
            diagnostics.append(
                {
                    "global_index": int(global_index),
                    "step": -1,
                    "status": f"error:{type(exc).__name__}",
                    "init": args.init,
                    "segmentation_source": args.segmentation_source,
                    "message": str(exc),
                }
            )

    import pandas as pd

    diagnostics_path = os.path.join(args.output_dir, "registration_diagnostics.csv")
    pd.DataFrame(diagnostics).to_csv(diagnostics_path, index=False)

    report_paths = (
        recorder.write_auc_reports(
            tau_max=args.tau_max,
            tau_step=args.tau_step,
            fixed_thresholds=args.fixed_thresholds,
            report_title=f"CAD-ICP Revised Metric Results ({args.segmentation_source})",
        )
        if processed
        else {}
    )
    print(f"processed={processed} skipped={skipped}")
    print(f"diagnostics={diagnostics_path}")
    print(f"metrics={recorder.csv_path}")
    print(f"cumulative_sr={recorder.cumulative_sr():.6f}")
    for label, path in report_paths.items():
        print(f"{label}={path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=os.environ.get("PVRA_DATASET_ROOT", "datasets/Nema17_reducer_dataset"))
    parser.add_argument("--prediction-dir", default="")
    parser.add_argument("--output-dir", default=os.environ.get("PVRA_EVAL_OUTPUT_DIR", "outputs/files/evaluation/cad_icp_baseline"))
    parser.add_argument("--sample-variant", default="mixture")
    parser.add_argument("--stages", type=_parse_stages, default=_parse_stages("1,2,3,4"))
    parser.add_argument("--model-pcd-root", default=os.environ.get("PVRA_MODEL_PCD_ROOT", ""))
    parser.add_argument("--voxel-size", type=float, default=0.003)
    parser.add_argument("--icp-distance", type=float, default=0.02)
    parser.add_argument("--max-iterations", type=int, default=80)
    parser.add_argument("--min-points", type=int, default=50)
    parser.add_argument("--init", choices=["fpfh", "centroid", "pca"], default="fpfh")
    parser.add_argument("--segmentation-source", choices=["oracle", "pvra_prediction"], default="oracle")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--sla-mode", choices=["normalized_mssd", "threshold", "legacy_raw"], default="normalized_mssd")
    parser.add_argument("--mssd-threshold", type=float, default=0.1)
    parser.add_argument("--tau-max", type=float, default=0.5)
    parser.add_argument("--tau-step", type=float, default=0.01)
    parser.add_argument("--fixed-thresholds", type=_parse_thresholds, default=(0.05, 0.1, 0.2))
    return parser


if __name__ == "__main__":
    evaluate_cad_icp(build_parser().parse_args())
