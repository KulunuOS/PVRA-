#!/usr/bin/env python3
"""Export PVRA predicted role masks as 2D masks for external baselines.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch

from eval.concat_dataset import concat_with_get
from lib.dataloader_v5 import Dataset


def _safe_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _prediction_labels(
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


def export_masks(args: argparse.Namespace) -> None:
    stage_names = [f"stage_{stage}" for stage in args.stages] if args.stages else None
    dataset = concat_with_get(
        args.dataset_root,
        Dataset,
        viz=False,
        stage_names=stage_names,
        sample_variant=args.sample_variant,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    batch_files = sorted(glob.glob(os.path.join(args.prediction_dir, "batch_*.pt")))
    if not batch_files:
        raise FileNotFoundError(f"No batch_*.pt files found in {args.prediction_dir}")

    rows = []
    for batch_file in batch_files:
        batch = _safe_load(batch_file)
        for item_idx, global_index in enumerate(batch["index"]):
            global_index = int(global_index)
            loc = dataset.locate(global_index)
            labels, _cld_rgb_nrm, choose, rgb, _asmb_gt, _kp_gt, _rts, _base_obj_id = dataset.get_item(global_index)
            target_obj_id = dataset.get_target_obj_id(global_index)
            base_obj_id = dataset.get_base_obj_id(global_index)
            role_labels = _prediction_labels(
                batch["batch_pred_rgbd_seg"][item_idx],
                int(labels.numel()),
                target_obj_id,
                base_obj_id,
            ).numpy()

            height, width = int(rgb.shape[1]), int(rgb.shape[2])
            flat_size = height * width
            choose_np = choose.numpy().astype(np.int64).reshape(-1)
            valid = (choose_np >= 0) & (choose_np < flat_size)
            target_flat = np.zeros(flat_size, dtype=bool)
            base_flat = np.zeros(flat_size, dtype=bool)
            target_flat[choose_np[valid]] = role_labels[valid] == 1
            base_flat[choose_np[valid]] = role_labels[valid] == 2

            stage_dir = os.path.join(args.output_dir, loc.stage_name)
            os.makedirs(stage_dir, exist_ok=True)
            mask_path = os.path.join(stage_dir, f"{loc.local_idx}.npz")
            np.savez_compressed(
                mask_path,
                target_mask=target_flat.reshape(height, width),
                base_mask=base_flat.reshape(height, width),
                global_index=np.asarray(global_index, dtype=np.int64),
                stage=np.asarray(int(loc.stage_name.split("_")[1]), dtype=np.int64),
                image_id=np.asarray(loc.local_idx, dtype=np.int64),
                target_obj_id=np.asarray(target_obj_id, dtype=np.int64),
                base_obj_id=np.asarray(base_obj_id, dtype=np.int64),
            )
            rows.append(
                {
                    "global_index": global_index,
                    "stage": int(loc.stage_name.split("_")[1]),
                    "image_id": loc.local_idx,
                    "target_obj_id": target_obj_id,
                    "base_obj_id": base_obj_id,
                    "target_pixels": int(target_flat.sum()),
                    "base_pixels": int(base_flat.sum()),
                    "mask_path": mask_path,
                }
            )

    manifest_path = os.path.join(args.output_dir, "manifest.csv")
    pd.DataFrame(rows).sort_values(by=["stage", "image_id"]).to_csv(manifest_path, index=False)
    print(f"exported_masks={len(rows)}")
    print(f"manifest={manifest_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--dataset-root", default=os.environ.get("PVRA_DATASET_ROOT", "datasets/Nema17_reducer_dataset"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-variant", default="mixture")
    parser.add_argument("--stages", nargs="*", type=int, default=[1, 2, 3, 4])
    return parser


if __name__ == "__main__":
    export_masks(build_parser().parse_args())
