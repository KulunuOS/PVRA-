#!/usr/bin/env python3
"""Evaluate FoundationPose pose CSV exports with PVRA evaluation metrics.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from eval.concat_dataset import concat_with_get
from eval.metrics import MetricRecorder, Metrics
from eval.pose import homogeneous_from_rt, transform_pose
from lib.dataloader_v5 import Dataset


def _parse_thresholds(value: str) -> tuple[float, ...]:
    if not value:
        return ()
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _stage_from_name(stage_name: str) -> int:
    return int(stage_name.split("_")[1])


def _pose_from_row(row: pd.Series, prefix: str) -> np.ndarray:
    values = []
    for r in range(4):
        for c in range(4):
            key = f"{prefix}_{r}{c}"
            value = row[key]
            if pd.isna(value) or value == "":
                raise ValueError(f"Missing pose value {key}")
            values.append(float(value))
    return np.asarray(values, dtype=np.float64).reshape(4, 4)


def evaluate_predictions(args: argparse.Namespace) -> None:
    stage_names = [f"stage_{stage}" for stage in args.stages] if args.stages else None
    dataset = concat_with_get(
        args.dataset_root,
        Dataset,
        viz=False,
        stage_names=stage_names,
        sample_variant=args.sample_variant,
    )
    predictions = pd.read_csv(args.prediction_csv)
    if args.max_samples:
        predictions = predictions.head(args.max_samples)

    recorder = MetricRecorder(args.output_dir)
    diagnostics = []
    processed = 0
    skipped = 0

    for _, row in predictions.iterrows():
        global_index = int(row["global_index"])
        status = str(row.get("status", ""))
        if status != "processed":
            skipped += 1
            diagnostics.append(
                {
                    "global_index": global_index,
                    "status": status or "skipped",
                    "message": row.get("message", ""),
                }
            )
            continue

        try:
            loc = dataset.locate(global_index)
            labels, _cld_rgb_nrm, _choose, _rgb, _asmb_gt, _kp_gt, rts, _base_obj_id = dataset.get_item(global_index)
            _K, _dpt_K, _cam_scale, _dpt_opt_world_T, _cam_world_T, dpt_cam_T = dataset.get_cam_info(global_index)

            target_obj_id = dataset.get_target_obj_id(global_index)
            pred_target_pose = _pose_from_row(row, "target_pose")
            pred_assembly_pose = _pose_from_row(row, "assembly_pose")

            gt_target_pose_cam = homogeneous_from_rt(rts[target_obj_id - 1].numpy())
            gt_assembly_pose_cam = dataset.get_target_assembled_pose_cam(global_index)
            gt_target_pose = transform_pose(dpt_cam_T, gt_target_pose_cam)
            gt_assembly_pose = transform_pose(dpt_cam_T, gt_assembly_pose_cam)

            metrics = Metrics(
                pred_seg=labels,
                pred_obj_pose=pred_target_pose,
                pred_asmb_pose=pred_assembly_pose,
                gt_seg=labels,
                gt_obj_pose=gt_target_pose,
                gt_asmb_pose=gt_assembly_pose,
                step=_stage_from_name(loc.stage_name),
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
                    "stage": _stage_from_name(loc.stage_name),
                    "sample_index": loc.local_idx,
                    "status": "processed",
                }
            )
            processed += 1
        except Exception as exc:
            skipped += 1
            diagnostics.append(
                {
                    "global_index": global_index,
                    "stage": -1,
                    "sample_index": -1,
                    "status": f"error:{type(exc).__name__}",
                    "message": str(exc),
                }
            )

    os.makedirs(args.output_dir, exist_ok=True)
    diagnostics_path = os.path.join(args.output_dir, "foundationpose_evaluation_diagnostics.csv")
    pd.DataFrame(diagnostics).to_csv(diagnostics_path, index=False)

    report_paths = (
        recorder.write_auc_reports(
            tau_max=args.tau_max,
            tau_step=args.tau_step,
            fixed_thresholds=args.fixed_thresholds,
            report_title="FoundationPose Oracle-Mask Revised Metric Results",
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
    parser.add_argument("--prediction-csv", required=True)
    parser.add_argument("--dataset-root", default=os.environ.get("PVRA_DATASET_ROOT", "datasets/Nema17_reducer_dataset"))
    parser.add_argument("--output-dir", default=os.environ.get("PVRA_EVAL_OUTPUT_DIR", "outputs/files/evaluation/foundationpose_eval"))
    parser.add_argument("--sample-variant", default="mixture")
    parser.add_argument("--stages", nargs="*", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--sla-mode", choices=["normalized_mssd", "threshold", "legacy_raw"], default="normalized_mssd")
    parser.add_argument("--mssd-threshold", type=float, default=0.1)
    parser.add_argument("--tau-max", type=float, default=0.5)
    parser.add_argument("--tau-step", type=float, default=0.01)
    parser.add_argument("--fixed-thresholds", type=_parse_thresholds, default=(0.05, 0.1, 0.2))
    return parser


if __name__ == "__main__":
    evaluate_predictions(build_parser().parse_args())
