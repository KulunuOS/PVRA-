#!/usr/bin/env python3
"""Evaluate saved PVRA `test_step` prediction batches.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch

from eval.concat_dataset import concat_with_get
from eval.keypoint_voting import cluster_keypoints_dbscan, voted_keypoints
from eval.metrics import MetricRecorder, Metrics
from eval.pose import best_fit_transform, homogeneous_from_rt, load_object_keypoints, transform_pose
from lib.dataloader_v5 import Dataset


def _step_from_stage_name(stage_name: str) -> int:
    return int(stage_name.split("_")[1])


def _safe_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _parse_thresholds(value: str) -> tuple[float, ...]:
    if not value:
        return ()
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _compact_labels(labels: torch.Tensor, target_obj_id: int, base_obj_id: int) -> torch.Tensor:
    labels = labels.reshape(-1)
    if int(labels.max().item()) <= 2:
        return labels.long()
    compact = torch.zeros_like(labels, dtype=torch.long)
    compact[labels == target_obj_id] = 1
    compact[labels == base_obj_id] = 2
    return compact


def _prediction_masks(logits: torch.Tensor, target_obj_id: int, base_obj_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    predictions = torch.argmax(logits, dim=1).reshape(-1)
    if logits.shape[1] <= 3:
        compact = predictions.long()
        target_mask = compact == 1
        base_mask = compact == 2
    else:
        target_mask = predictions == target_obj_id
        base_mask = predictions == base_obj_id
        compact = torch.zeros_like(predictions, dtype=torch.long)
        compact[target_mask] = 1
        compact[base_mask] = 2
    return compact, target_mask, base_mask


def evaluate_saved_predictions(args: argparse.Namespace) -> None:
    stage_names = [f"stage_{stage}" for stage in args.stages] if args.stages else None
    dataset = concat_with_get(
        args.dataset_root,
        Dataset,
        viz=False,
        stage_names=stage_names,
        sample_variant=args.sample_variant,
    )
    recorder = MetricRecorder(args.output_dir)
    batch_files = sorted(glob.glob(os.path.join(args.prediction_dir, "batch_*.pt")))
    if args.max_batches:
        batch_files = batch_files[: args.max_batches]
    if not batch_files:
        raise FileNotFoundError(f"No batch_*.pt files found in {args.prediction_dir}")

    processed = 0
    skipped = 0
    for batch_file in batch_files:
        batch = _safe_load(batch_file)
        for item_idx, global_index in enumerate(batch["index"]):
            global_index = int(global_index)
            loc = dataset.locate(global_index)
            sample = dataset.get_item(global_index)
            sample_labels, cld_rgb_nrm, _choose, _rgb, _asmb_gt, _kp_gt, rts, _base_obj_id = sample
            _K, _dpt_K, _cam_scale, _dpt_opt_world_T, _cam_world_T, dpt_cam_T = dataset.get_cam_info(global_index)

            point_cloud = cld_rgb_nrm[:, :3].float()
            target_obj_id = dataset.get_target_obj_id(global_index)
            base_obj_id = dataset.get_base_obj_id(global_index)
            gt_labels = batch.get("batch_gt_labels", [sample_labels])[item_idx]
            gt_compact = _compact_labels(gt_labels, target_obj_id, base_obj_id)

            logits_raw = batch["batch_pred_rgbd_seg"][item_idx]
            if logits_raw.dim() == 2 and logits_raw.shape[0] <= 6:
                logits = logits_raw.permute(1, 0).contiguous()
            else:
                logits = logits_raw.view(gt_compact.numel(), -1)
            predictions, target_mask, base_mask = _prediction_masks(logits, target_obj_id, base_obj_id)

            target_votes = voted_keypoints(point_cloud, batch["batch_pred_okp_of"][item_idx])
            target_keypoints = cluster_keypoints_dbscan(
                target_votes,
                target_mask,
                eps=args.dbscan_eps,
                min_votes=args.min_votes,
            )
            if np.isnan(target_keypoints).any():
                skipped += 1
                continue

            assembly_votes = voted_keypoints(point_cloud, batch["batch_pred_asmb_okp_of"][item_idx])
            assembly_keypoints = cluster_keypoints_dbscan(
                assembly_votes,
                base_mask,
                eps=args.dbscan_eps,
                min_votes=args.min_votes,
            )
            if np.isnan(assembly_keypoints).any():
                skipped += 1
                continue

            mesh_keypoints = load_object_keypoints(dataset.get_kps_path(global_index), target_obj_id)
            pred_target_pose = best_fit_transform(mesh_keypoints, target_keypoints)
            pred_assembly_pose = best_fit_transform(mesh_keypoints, assembly_keypoints)

            gt_target_pose_cam = homogeneous_from_rt(rts[target_obj_id - 1].numpy())
            gt_assembly_pose_cam = dataset.get_target_assembled_pose_cam(global_index)
            gt_target_pose = transform_pose(dpt_cam_T, gt_target_pose_cam)
            gt_assembly_pose = transform_pose(dpt_cam_T, gt_assembly_pose_cam)

            metrics = Metrics(
                pred_seg=predictions,
                pred_obj_pose=pred_target_pose,
                pred_asmb_pose=pred_assembly_pose,
                gt_seg=gt_compact,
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
            processed += 1

    report_paths = (
        recorder.write_auc_reports(
            tau_max=args.tau_max,
            tau_step=args.tau_step,
            fixed_thresholds=args.fixed_thresholds,
        )
        if processed
        else {}
    )
    print(f"processed={processed} skipped={skipped}")
    print(f"metrics={recorder.csv_path}")
    print(f"cumulative_sr={recorder.cumulative_sr():.6f}")
    for label, path in report_paths.items():
        print(f"{label}={path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", default=os.environ.get("PVRA_TEST_OUTPUT_DIR", "outputs/test_output"))
    parser.add_argument("--dataset-root", default=os.environ.get("PVRA_DATASET_ROOT", "datasets/Nema17_reducer_dataset"))
    parser.add_argument("--output-dir", default=os.environ.get("PVRA_EVAL_OUTPUT_DIR", "outputs/eval"))
    parser.add_argument("--sla-mode", choices=["normalized_mssd", "threshold", "legacy_raw"], default="normalized_mssd")
    parser.add_argument("--mssd-threshold", type=float, default=0.1)
    parser.add_argument("--dbscan-eps", type=float, default=0.01)
    parser.add_argument("--min-votes", type=int, default=11)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--sample-variant", default="mixture")
    parser.add_argument("--stages", nargs="*", type=int, default=[])
    parser.add_argument("--tau-max", type=float, default=0.5)
    parser.add_argument("--tau-step", type=float, default=0.01)
    parser.add_argument("--fixed-thresholds", type=_parse_thresholds, default=(0.05, 0.1, 0.2))
    return parser


if __name__ == "__main__":
    evaluate_saved_predictions(build_parser().parse_args())
