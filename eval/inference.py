#!/usr/bin/env python3
"""Run PVRA checkpoint inference and save prediction batches for evaluation.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import torch

from eval.concat_dataset import _get_sorted_stage_dirs, concat_with_get
from lib.dataloader_v5 import Dataset
from train.train_L_multi_dataset import SemanticSegmentationModel


def _load_model(
    checkpoint_path: str,
    dataset_root: str,
    batch_size: int,
    sample_variant: str,
    num_classes: int,
    stages: list[int],
) -> SemanticSegmentationModel:
    stage_dirs = _get_sorted_stage_dirs(dataset_root)
    if stages:
        requested = {f"stage_{stage}" for stage in stages}
        stage_dirs = [stage for stage in stage_dirs if stage in requested]
    if not stage_dirs:
        raise FileNotFoundError(f"No stage_* directories found in {dataset_root}")
    datasets = [Dataset(dataset_root, stage, sample_variant=sample_variant) for stage in stage_dirs]
    model = SemanticSegmentationModel(datasets, batch_size=batch_size, num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    model.freeze()
    return model


def run_inference(args: argparse.Namespace) -> None:
    checkpoint_path = args.checkpoint
    if os.path.isdir(checkpoint_path):
        candidates = sorted(glob.glob(os.path.join(checkpoint_path, "*.ckpt")))
        if not candidates:
            raise FileNotFoundError(f"No .ckpt files found in {checkpoint_path}")
        checkpoint_path = candidates[0]

    os.makedirs(args.output_dir, exist_ok=True)
    stage_names = [f"stage_{stage}" for stage in args.stages] if args.stages else None
    dataset = concat_with_get(
        args.dataset_root,
        Dataset,
        viz=False,
        stage_names=stage_names,
        sample_variant=args.sample_variant,
    )
    model = _load_model(
        checkpoint_path,
        args.dataset_root,
        args.batch_size,
        args.sample_variant,
        args.num_classes,
        args.stages,
    )
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)

    if args.indices_file:
        with open(args.indices_file, "r", encoding="utf-8") as f:
            indices = [int(index) for index in json.load(f)]
    else:
        indices = list(range(args.start_index, args.stop_index))
    if args.max_samples:
        indices = indices[: args.max_samples]

    for batch_idx, global_index in enumerate(indices):
        labels, cld_rgb_nrm, choose, rgb, asmb_kp_targ_ofst, kp_targ_ofst, _rts, _base_obj_id = dataset.get_item(global_index)
        with torch.no_grad():
            pred_rgbd_seg, pred_okp_of, pred_asmb_okp_of = model(
                cld_rgb_nrm.unsqueeze(0).to(device),
                rgb.unsqueeze(0).to(device),
                choose.unsqueeze(0).to(device),
            )

        batch_dict = {
            "index": [global_index],
            "batch_pred_rgbd_seg": [pred_rgbd_seg.squeeze(0).detach().cpu()],
            "batch_pred_okp_of": [pred_okp_of.squeeze(0).detach().cpu()],
            "batch_pred_asmb_okp_of": [pred_asmb_okp_of.squeeze(0).detach().cpu()],
            "batch_gt_labels": [labels.detach().cpu()],
            "batch_gt_okp_of": [kp_targ_ofst.detach().cpu()],
            "batch_gt_asmb_okp_of": [asmb_kp_targ_ofst.detach().cpu()],
        }
        out_path = os.path.join(args.output_dir, f"batch_{batch_idx:05d}.pt")
        torch.save(batch_dict, out_path)
        print(f"saved {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.environ.get("PVRA_CHECKPOINT_DIR", ""))
    parser.add_argument("--dataset-root", default=os.environ.get("PVRA_DATASET_ROOT", "datasets/Nema17_reducer_dataset"))
    parser.add_argument("--output-dir", default=os.environ.get("PVRA_TEST_OUTPUT_DIR", "outputs/test_output"))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stop-index", type=int, default=1)
    parser.add_argument("--indices-file", default="")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="")
    parser.add_argument("--sample-variant", default="mixture")
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--stages", nargs="*", type=int, default=[])
    return parser


if __name__ == "__main__":
    run_inference(build_parser().parse_args())
