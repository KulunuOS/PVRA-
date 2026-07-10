#!/usr/bin/env python3
"""Draw side-by-side method pose visualizations for selected Nema17 samples.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pandas as pd
import torch

from eval.baseline_cad_icp import _load_model_pcd, _observed_pcd, _register_icp
from eval.concat_dataset import concat_with_get
from eval.keypoint_voting import cluster_keypoints_dbscan, voted_keypoints
from eval.pose import best_fit_transform, homogeneous_from_rt, load_object_keypoints, transform_pose
from lib.dataloader_v5 import Dataset


BASE_COLOR = "#1e88ff"
TARGET_COLOR = "#00c853"
ASSEMBLY_COLOR = "#e53935"
BBOX_EDGES = (
    (0, 1),
    (0, 2),
    (0, 4),
    (1, 3),
    (1, 5),
    (2, 3),
    (2, 6),
    (3, 7),
    (4, 5),
    (4, 6),
    (5, 7),
    (6, 7),
)


def _safe_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _pose_from_row(row: pd.Series, prefix: str) -> np.ndarray:
    return np.asarray([float(row[f"{prefix}_{r}{c}"]) for r in range(4) for c in range(4)]).reshape(4, 4)


def _load_json_line(path: Path, image_id: int) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            if line_no == image_id:
                return json.loads(line)[str(image_id)]
    raise IndexError(f"No image {image_id} in {path}")


def _transform_from_json(rotation, translation_mm) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    pose[:3, 3] = np.asarray(translation_mm, dtype=np.float64).reshape(3) * 0.001
    return pose


def _load_rgb_view(stage_dir: Path, image_id: int) -> tuple[np.ndarray, np.ndarray]:
    rgb_bgr = cv2.imread(str(stage_dir / "rgb" / f"{image_id}.png"), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(f"Missing rgb for {stage_dir.name} image {image_id}")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    cam = _load_json_line(stage_dir / "scene_camera.json", image_id)
    cam_k = np.asarray(cam["cam_K"], dtype=np.float64).reshape(3, 3)
    return rgb, cam_k


def _project(points: np.ndarray, k: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    z = np.maximum(points[:, 2], 1e-9)
    u = k[0, 0] * points[:, 0] / z + k[0, 2]
    v = k[1, 1] * points[:, 1] / z + k[1, 2]
    return np.stack([u, v], axis=1)


def _transform_points(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return points @ pose[:3, :3].T + pose[:3, 3]


def _load_model_points(dataset, global_index: int, obj_id: int, max_points: int = 5000) -> np.ndarray:
    path = os.path.join(dataset.get_pcd_path(global_index), f"obj_{obj_id:06d}.ply")
    pts = np.asarray(o3d.io.read_point_cloud(path).points)
    if len(pts) > max_points:
        rng = np.random.default_rng(0)
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    return pts


def _bbox_corners(points: np.ndarray) -> np.ndarray:
    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    return np.asarray(
        [
            [mins[0], mins[1], mins[2]],
            [mins[0], mins[1], maxs[2]],
            [mins[0], maxs[1], mins[2]],
            [mins[0], maxs[1], maxs[2]],
            [maxs[0], mins[1], mins[2]],
            [maxs[0], mins[1], maxs[2]],
            [maxs[0], maxs[1], mins[2]],
            [maxs[0], maxs[1], maxs[2]],
        ],
        dtype=np.float64,
    )


def _load_instance_metrics(paths: dict[str, str]) -> dict[str, dict[int, str]]:
    metrics: dict[str, dict[int, str]] = {}
    for method, path in paths.items():
        if not path or not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        method_metrics: dict[int, str] = {}
        for row in df.to_dict("records"):
            target_mm = 1000.0 * float(row["target_mssd"])
            assembly_mm = 1000.0 * float(row["assembly_mssd"])
            step_norm = float(row["step_mssd_norm"])
            ok_020 = "pass" if step_norm <= 0.20 else "fail"
            method_metrics[int(row["global_index"])] = (
                f"T/A MSSD {target_mm:.1f}/{assembly_mm:.1f} mm\n"
                f"step norm {step_norm:.3f} | @0.20d {ok_020}"
            )
        metrics[method] = method_metrics
    return metrics


def _load_instance_metric_rows(paths: dict[str, str]) -> dict[str, dict[int, dict[str, float | bool | int]]]:
    metrics: dict[str, dict[int, dict[str, float | bool | int]]] = {}
    for method, path in paths.items():
        if not path or not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        metrics[method] = {
            int(row["global_index"]): {
                "step": int(row["step"]),
                "sample_index": int(row["sample_index"]),
                "target_mssd_mm": 1000.0 * float(row["target_mssd"]),
                "assembly_mssd_mm": 1000.0 * float(row["assembly_mssd"]),
                "step_mssd_norm": float(row["step_mssd_norm"]),
                "pass_at_0.20d": float(row["step_mssd_norm"]) <= 0.20,
            }
            for row in df.to_dict("records")
        }
    return metrics


def _title(method: str, global_index: int, stage_name: str, image_id: int, metric_titles: dict[str, dict[int, str]]) -> str:
    title = f"{method} global={global_index} {stage_name} image={image_id}"
    metrics = metric_titles.get(method, {}).get(global_index)
    if metrics:
        title = f"{title}\n{metrics}"
    return title


def _find_pvra_batch(prediction_dir: str, global_index: int) -> tuple[dict, int]:
    for batch_file in sorted(glob.glob(os.path.join(prediction_dir, "batch_*.pt"))):
        batch = _safe_load(batch_file)
        ids = [int(idx) for idx in batch["index"]]
        if global_index in ids:
            return batch, ids.index(global_index)
    raise FileNotFoundError(f"No PVRA batch contains global index {global_index}")


def _get_viz_item(dataset, global_index: int):
    loc = dataset.locate(global_index)
    stage_dataset = dataset.datasets[loc.dataset_idx]
    old_viz = stage_dataset.viz
    try:
        stage_dataset.viz = True
        return stage_dataset.get_item(loc.local_idx)
    finally:
        stage_dataset.viz = old_viz


def _pvra_prediction(args, dataset, global_index: int):
    batch, item_idx = _find_pvra_batch(args.pvra_prediction_dir, global_index)
    labels, cld_rgb_nrm, _choose, _rgb, _asmb_gt, _kp_gt, _rts, _base_obj_id = dataset.get_item(global_index)
    target_obj_id = dataset.get_target_obj_id(global_index)
    base_obj_id = dataset.get_base_obj_id(global_index)
    logits = batch["batch_pred_rgbd_seg"][item_idx].view(labels.numel(), -1)
    pred_seg = torch.argmax(logits, dim=1)
    target_mask = pred_seg == 1
    base_mask = pred_seg == 2
    point_cloud = cld_rgb_nrm[:, :3].float()
    target_votes = voted_keypoints(point_cloud, batch["batch_pred_okp_of"][item_idx])
    assembly_votes = voted_keypoints(point_cloud, batch["batch_pred_asmb_okp_of"][item_idx])
    target_keypoints = cluster_keypoints_dbscan(target_votes, target_mask, eps=args.dbscan_eps, min_votes=args.min_votes)
    assembly_keypoints = cluster_keypoints_dbscan(assembly_votes, base_mask, eps=args.dbscan_eps, min_votes=args.min_votes)
    mesh_keypoints = load_object_keypoints(dataset.get_kps_path(global_index), target_obj_id)
    pred_target_pose = best_fit_transform(mesh_keypoints, target_keypoints)
    pred_assembly_pose = best_fit_transform(mesh_keypoints, assembly_keypoints)
    return pred_seg.numpy(), point_cloud.numpy(), pred_target_pose, pred_assembly_pose, target_obj_id, base_obj_id


def _foundationpose_prediction(args, global_index: int) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(args.foundationpose_csv)
    row = df[df["global_index"] == global_index]
    if row.empty:
        raise KeyError(f"No FoundationPose row for global index {global_index}")
    row = row.iloc[0]
    if str(row["status"]) != "processed":
        raise ValueError(f"FoundationPose status for {global_index}: {row['status']}")
    return _pose_from_row(row, "target_pose"), _pose_from_row(row, "assembly_pose")


def _gt_target_assembly_corners(dataset, global_index: int, target_obj_id: int) -> tuple[np.ndarray, np.ndarray]:
    (
        _rgb_viz,
        _cld_viz,
        _cld_rgb_nrm_viz,
        _choose_viz,
        _kp_targ_ofst_viz,
        _cls_ids_viz,
        _rts_viz,
        _labels_viz,
        _kp3ds_viz,
        _as_kp3ds_viz,
        corners_viz,
        as_corners_viz,
        _asmb_kp_targ_ofst_viz,
        _assembled_pcd_viz,
    ) = _get_viz_item(dataset, global_index)
    return corners_viz[target_obj_id - 1].numpy(), as_corners_viz.numpy()


def _cad_icp_prediction(args, dataset, global_index: int):
    (
        labels,
        cld_rgb_nrm,
        _choose,
        _rgb,
        _asmb_gt,
        _kp_gt,
        _rts,
        _base_obj_id,
    ) = dataset.get_item(global_index)
    _k, _dpt_k, _cam_scale, _dpt_world, _rgb_world, dpt_cam_t = dataset.get_cam_info(global_index)
    point_cloud = cld_rgb_nrm[:, :3].numpy()
    target_obj_id = dataset.get_target_obj_id(global_index)
    base_obj_id = dataset.get_base_obj_id(global_index)
    target_points = point_cloud[labels.numpy().reshape(-1) == 1]
    base_points = point_cloud[labels.numpy().reshape(-1) == 2]
    target_model = _load_model_pcd(dataset, global_index, target_obj_id, args.icp_voxel_size, args.model_pcd_root)
    base_model = _load_model_pcd(dataset, global_index, base_obj_id, args.icp_voxel_size, args.model_pcd_root)
    target_pose, _target_fitness, _target_rmse = _register_icp(
        target_model,
        _observed_pcd(target_points, args.icp_voxel_size),
        args.icp_distance,
        args.icp_iterations,
        args.icp_voxel_size,
        "pca",
    )
    base_pose, _base_fitness, _base_rmse = _register_icp(
        base_model,
        _observed_pcd(base_points, args.icp_voxel_size),
        args.icp_distance,
        args.icp_iterations,
        args.icp_voxel_size,
        "pca",
    )
    gt_target_corners, gt_assembly_corners = _gt_target_assembly_corners(dataset, global_index, target_obj_id)
    _gt_base_pose_for_delta = transform_pose(dpt_cam_t, homogeneous_from_rt(_rts[base_obj_id - 1].numpy()))
    gt_assembly_pose = transform_pose(dpt_cam_t, dataset.get_target_assembled_pose_cam(global_index))
    base_to_target_assembled = np.linalg.inv(_gt_base_pose_for_delta) @ gt_assembly_pose
    assembly_pose = base_pose @ base_to_target_assembled
    return target_pose, assembly_pose, target_points, base_points, gt_target_corners, gt_assembly_corners, target_obj_id, base_obj_id


def _draw_pose_points(ax, k, model_points, target_pose, assembly_pose, target_label: str, assembly_label: str):
    target_proj = _project(_transform_points(model_points, target_pose), k)
    assembly_proj = _project(_transform_points(model_points, assembly_pose), k)
    ax.scatter(target_proj[:, 0], target_proj[:, 1], s=0.9, c=TARGET_COLOR, alpha=0.62, label=target_label)
    ax.scatter(assembly_proj[:, 0], assembly_proj[:, 1], s=0.9, c=ASSEMBLY_COLOR, alpha=0.62, label=assembly_label)


def _draw_pose_bboxes(
    ax,
    k,
    model_bbox: np.ndarray,
    target_pose: np.ndarray,
    assembly_pose: np.ndarray,
    target_label: str,
    assembly_label: str,
    target_style: str = "-",
    assembly_style: str = "-",
):
    _draw_bbox(
        ax,
        k,
        _transform_points(model_bbox, target_pose),
        TARGET_COLOR,
        target_label,
        linestyle=target_style,
        linewidth=1.5,
    )
    _draw_bbox(
        ax,
        k,
        _transform_points(model_bbox, assembly_pose),
        ASSEMBLY_COLOR,
        assembly_label,
        linestyle=assembly_style,
        linewidth=1.5,
    )


def _draw_bbox(ax, k, corners: np.ndarray, color: str, label: str, linestyle: str = "-", linewidth: float = 1.4):
    uv = _project(corners, k)
    for edge_idx, (start, end) in enumerate(BBOX_EDGES):
        ax.plot(
            [uv[start, 0], uv[end, 0]],
            [uv[start, 1], uv[end, 1]],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=0.9,
            label=label if edge_idx == 0 else None,
        )


def _save_panel(image, output_path, title, draw_fn, show_legend: bool = True):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=120)
    ax.imshow(image)
    draw_fn(ax)
    ax.set_xlim(0, image.shape[1])
    ax.set_ylim(image.shape[0], 0)
    ax.axis("off")
    if show_legend:
        ax.legend(loc="upper right", fontsize=8, framealpha=0.88, title=title, title_fontsize=8)
    fig.tight_layout(pad=0)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def visualize(args: argparse.Namespace) -> list[str]:
    np.random.seed(0)
    metric_paths = {
        "PVRA": args.pvra_metrics_csv,
        "FoundationPose": args.foundationpose_metrics_csv,
        "CAD-ICP-PCA": args.cad_icp_metrics_csv,
    }
    metric_titles = _load_instance_metrics(metric_paths)
    metric_rows = _load_instance_metric_rows(metric_paths)
    dataset = concat_with_get(
        args.dataset_root,
        Dataset,
        viz=False,
        stage_names=[f"stage_{stage}" for stage in args.stages],
        sample_variant=args.sample_variant,
    )
    run_name = args.run_name or datetime.now().strftime("comparison_set_%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    paths = []
    manifest_rows = []
    comparison_rows = []
    for global_index in args.global_index:
        loc = dataset.locate(global_index)
        stage_dir = Path(args.image_dataset_root) / loc.stage_name
        image, cam_k = _load_rgb_view(stage_dir, loc.local_idx)
        sample_dir = os.path.join(run_dir, loc.stage_name, f"global_{global_index:06d}")
        os.makedirs(sample_dir, exist_ok=True)
        pred_seg, point_cloud, pvra_target, pvra_assembly, target_obj_id, _base_obj_id = _pvra_prediction(args, dataset, global_index)
        model_points = _load_model_points(dataset, global_index, target_obj_id)
        model_bbox = _bbox_corners(model_points)
        gt_target_corners, gt_assembly_corners = _gt_target_assembly_corners(dataset, global_index, target_obj_id)

        method_norms = {
            method: rows.get(global_index, {}).get("step_mssd_norm", np.inf)
            for method, rows in metric_rows.items()
        }
        best_method = min(method_norms, key=method_norms.get)
        comparison_row = {
            "global_index": global_index,
            "stage": loc.stage_name,
            "image_id": loc.local_idx,
            "best_method_by_step_norm": best_method,
        }
        for method in ("PVRA", "FoundationPose", "CAD-ICP-PCA"):
            row = metric_rows.get(method, {}).get(global_index, {})
            comparison_row[f"{method}_target_mssd_mm"] = row.get("target_mssd_mm", np.nan)
            comparison_row[f"{method}_assembly_mssd_mm"] = row.get("assembly_mssd_mm", np.nan)
            comparison_row[f"{method}_step_mssd_norm"] = row.get("step_mssd_norm", np.nan)
            comparison_row[f"{method}_pass_at_0.20d"] = row.get("pass_at_0.20d", False)
        comparison_rows.append(comparison_row)

        pvra_path = os.path.join(sample_dir, "pvra.png")

        def draw_pvra(ax):
            seg_colors = {1: TARGET_COLOR, 2: BASE_COLOR}
            seg_names = {1: "PVRA target seg", 2: "PVRA base seg"}
            for label, color in seg_colors.items():
                pts = point_cloud[pred_seg == label]
                if len(pts):
                    uv = _project(pts, cam_k)
                    ax.scatter(uv[:, 0], uv[:, 1], s=1.1, c=color, alpha=0.38, label=seg_names[label])
            _draw_bbox(ax, cam_k, gt_target_corners, TARGET_COLOR, "GT target bbox", linestyle="--", linewidth=1.2)
            _draw_bbox(ax, cam_k, gt_assembly_corners, ASSEMBLY_COLOR, "GT assembled bbox", linestyle=":", linewidth=1.2)
            _draw_pose_bboxes(ax, cam_k, model_bbox, pvra_target, pvra_assembly, "PVRA target bbox", "PVRA assembled bbox")

        _save_panel(
            image,
            pvra_path,
            _title("PVRA", global_index, loc.stage_name, loc.local_idx, metric_titles),
            draw_pvra,
            show_legend=not args.hide_legend,
        )
        paths.append(pvra_path)
        manifest_rows.append({"global_index": global_index, "stage": loc.stage_name, "image_id": loc.local_idx, "method": "PVRA", "path": pvra_path})

        fp_target, fp_assembly = _foundationpose_prediction(args, global_index)
        fp_path = os.path.join(sample_dir, "foundationpose.png")
        _save_panel(
            image,
            fp_path,
            _title("FoundationPose", global_index, loc.stage_name, loc.local_idx, metric_titles),
            lambda ax: (
                _draw_bbox(ax, cam_k, gt_target_corners, TARGET_COLOR, "GT target bbox", linestyle="--", linewidth=1.2),
                _draw_bbox(ax, cam_k, gt_assembly_corners, ASSEMBLY_COLOR, "GT assembled bbox", linestyle=":", linewidth=1.2),
                _draw_pose_bboxes(ax, cam_k, model_bbox, fp_target, fp_assembly, "FP target bbox", "FP assembled bbox"),
            ),
            show_legend=not args.hide_legend,
        )
        paths.append(fp_path)
        manifest_rows.append({"global_index": global_index, "stage": loc.stage_name, "image_id": loc.local_idx, "method": "FoundationPose", "path": fp_path})

        (
            cad_target,
            cad_assembly,
            target_points,
            base_points,
            gt_target_corners,
            gt_assembly_corners,
            _target_obj_id,
            _base_obj_id,
        ) = _cad_icp_prediction(args, dataset, global_index)
        cad_path = os.path.join(sample_dir, "cad_icp_pca.png")
        cad_target_points = _transform_points(model_points, cad_target)
        cad_target_bbox = _transform_points(model_bbox, cad_target)
        cad_assembly_points = _transform_points(model_points, cad_assembly)
        cad_assembly_bbox = _transform_points(model_bbox, cad_assembly)

        def draw_cad(ax):
            cad_target_uv = _project(cad_target_points, cam_k)
            cad_assembly_uv = _project(cad_assembly_points, cam_k)
            ax.scatter(cad_target_uv[:, 0], cad_target_uv[:, 1], s=0.7, c=TARGET_COLOR, alpha=0.42, label="ICP source target pts")
            ax.scatter(cad_assembly_uv[:, 0], cad_assembly_uv[:, 1], s=0.7, c=ASSEMBLY_COLOR, alpha=0.36, label="assembled target pts")
            _draw_bbox(ax, cam_k, gt_target_corners, TARGET_COLOR, "GT target bbox", linestyle="--", linewidth=1.2)
            _draw_bbox(ax, cam_k, cad_target_bbox, TARGET_COLOR, "ICP target bbox", linestyle="-", linewidth=1.5)
            _draw_bbox(ax, cam_k, gt_assembly_corners, ASSEMBLY_COLOR, "GT assembled bbox", linestyle=":", linewidth=1.2)
            _draw_bbox(ax, cam_k, cad_assembly_bbox, ASSEMBLY_COLOR, "ICP assembled bbox", linestyle="-", linewidth=1.5)

        _save_panel(
            image,
            cad_path,
            _title("CAD-ICP-PCA", global_index, loc.stage_name, loc.local_idx, metric_titles),
            draw_cad,
            show_legend=not args.hide_legend,
        )
        paths.append(cad_path)
        manifest_rows.append({"global_index": global_index, "stage": loc.stage_name, "image_id": loc.local_idx, "method": "CAD-ICP-PCA", "path": cad_path})
    pd.DataFrame(manifest_rows).to_csv(os.path.join(run_dir, "manifest.csv"), index=False)
    pd.DataFrame(comparison_rows).to_csv(os.path.join(run_dir, "method_better_by_instance.csv"), index=False)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-index", nargs="+", type=int, default=[173])
    parser.add_argument("--dataset-root", default="datasets/Nema17_reducer_dataset")
    parser.add_argument("--image-dataset-root", default="datasets/Nema17_reducer_dataset")
    parser.add_argument("--sample-variant", default="mixture")
    parser.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--pvra-prediction-dir", default="outputs/test_output/pvra_mixture_v2_scaled_nc3_epoch032_test")
    parser.add_argument("--foundationpose-csv", default="outputs/inference/foundationpose/foundationpose_predictions.csv")
    parser.add_argument("--pvra-metrics-csv", default="outputs/files/evaluation/pvra/step_metrics.csv")
    parser.add_argument("--foundationpose-metrics-csv", default="outputs/files/evaluation/foundationpose/step_metrics.csv")
    parser.add_argument("--cad-icp-metrics-csv", default="outputs/files/evaluation/cad_icp_pca/step_metrics.csv")
    parser.add_argument("--model-pcd-root", default="")
    parser.add_argument("--output-dir", default="outputs/figures/method_pose_visualizations")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--dbscan-eps", type=float, default=0.01)
    parser.add_argument("--min-votes", type=int, default=11)
    parser.add_argument("--icp-voxel-size", type=float, default=0.002)
    parser.add_argument("--icp-distance", type=float, default=0.01)
    parser.add_argument("--icp-iterations", type=int, default=80)
    parser.add_argument("--hide-legend", action="store_true", help="Do not draw per-panel legends.")
    return parser


if __name__ == "__main__":
    for path in visualize(build_parser().parse_args()):
        print(path)
