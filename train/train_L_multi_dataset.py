#!/usr/bin/env python3
"""Train PVRA on multiple staged assembly datasets with PyTorch Lightning.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import subprocess
import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from lib.dataloader_v5 import Dataset
from lib.pvnra import PVRA
from lib.batch_norm_scheduler import BatchNormMomentumScheduler
from lib.lr_scheduler import LRSchedulerManager
from lib.loss import FocalLoss, OFLoss, AOFLoss
from torchmetrics.functional import accuracy
from pytorch_lightning.strategies import DDPStrategy
import psutil, os
import argparse
from argparse import Namespace
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import ConcatDataset, DataLoader, random_split, Subset
from torch.utils.data import Dataset as TorchDataset
import glob


class IndexedWrapper(TorchDataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]  # Tuple or tensor
        return {
            "data": sample,   # original sample unchanged
            "index": idx      # index from ConcatDataset/Subset
        }


def _git_revision() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _is_global_zero() -> bool:
    return int(os.environ.get("RANK", "0")) == 0 and int(os.environ.get("LOCAL_RANK", "0")) == 0


def _load_json_list(path: str) -> list[int]:
    with open(path, "r") as f:
        return [int(item) for item in json.load(f)]


def _load_flagged_indices(flag_file: str, stage_lengths: list[int]) -> set[int]:
    if not flag_file:
        return set()
    if not os.path.exists(flag_file):
        print(f"Flag file not found, no manual frame exclusions applied: {flag_file}")
        return set()
    with open(flag_file, "r") as f:
        data = json.load(f)

    offsets = {}
    offset = 0
    for stage_number, length in enumerate(stage_lengths, start=1):
        offsets[stage_number] = offset
        offset += length

    flagged = set()
    for item in data.get("flags", []):
        stage = int(item["stage"])
        image_id = int(item["image_id"])
        if stage in offsets:
            flagged.add(offsets[stage] + image_id)
    return flagged


def _role_counts_for_index(datasets: list[Dataset], global_index: int, stage_lengths: list[int]) -> tuple[int, int]:
    offset = 0
    for dataset, length in zip(datasets, stage_lengths):
        if global_index < offset + length:
            local_idx = global_index - offset
            labels = dataset.load_sample_labels(local_idx)
            base_count = int(np.sum(labels == dataset.base_obj_id))
            target_count = int(np.sum(labels == dataset.target_obj_id))
            return base_count, target_count
        offset += length
    raise IndexError(f"Global sample index out of range: {global_index}")


def _filter_indices(
    split_name: str,
    indices: list[int],
    datasets: list[Dataset],
    stage_lengths: list[int],
    flagged_indices: set[int],
    min_role_points: int,
) -> tuple[list[int], list[dict[str, int | str]]]:
    kept: list[int] = []
    removed: list[dict[str, int | str]] = []

    for global_index in indices:
        reasons: list[str] = []
        base_count = -1
        target_count = -1
        if global_index in flagged_indices:
            reasons.append("manual_visual_gt_offset")
        if min_role_points > 0:
            base_count, target_count = _role_counts_for_index(datasets, global_index, stage_lengths)
            if base_count < min_role_points:
                reasons.append("base_lt_min_role_points")
            if target_count < min_role_points:
                reasons.append("target_lt_min_role_points")
        if reasons:
            removed.append(
                {
                    "split": split_name,
                    "global_index": int(global_index),
                    "base_points": int(base_count),
                    "target_points": int(target_count),
                    "reason": "+".join(reasons),
                }
            )
        else:
            kept.append(int(global_index))
    return kept, removed


def _write_json(path: str, payload) -> None:
    if not _is_global_zero():
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def _write_removed_csv(path: str, rows: list[dict[str, int | str]]) -> None:
    if not _is_global_zero():
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = ["split", "global_index", "base_points", "target_points", "reason"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# prev trained with num_points = 8192!!
class SemanticSegmentationModel(pl.LightningModule):
    def __init__(
        self,
        dataset_list,
        lr_manager=None,
        batch_size=8,
        lr=1e-4,
        num_classes=3,
        in_channels=6,
        step_size=10,
        gamma=0.5,
        split_dir="train",
        run_dir="outputs/training_runs/manual",
        flag_file="",
        min_role_points=0,
        weight_decay=1e-4,
        num_workers=10,
    ):
        super(SemanticSegmentationModel, self).__init__()
        self.model = PVRA(num_classes, pcld_input_channels=in_channels, pcld_use_xyz=True,
        num_kps=8, num_points= 12288)
        self.criterion_seg = FocalLoss(alpha=None, gamma=2)
        self.criterion_of = OFLoss(sigma=1.0)
        self.criterion_aof = AOFLoss(sigma=1.0)
        self.lr = lr
        self.batch_size = batch_size
        self.train_step_size = step_size
        self.gamma = gamma
        self.datasets = dataset_list
        #self.target_obj = dataset.target_obj_id
        #self.base_obj = dataset.base_obj_id
        self.n_kpts = 8
        self.n_classes = num_classes
        self.lr_manager = lr_manager
        
        self.workers = int(num_workers)
        self.concat_dataset = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.save_dir = os.environ.get("PVRA_TEST_OUTPUT_DIR", "outputs/test_output")
        self.split_dir = split_dir
        self.run_dir = run_dir
        self.flag_file = flag_file
        self.min_role_points = int(min_role_points)
        self.weight_decay = float(weight_decay)
        self.stage_offsets: list[tuple[int, int, int]] = []

    def _stage_for_global_index(self, global_index: int) -> int:
        for stage_number, start, end in self.stage_offsets:
            if start <= global_index < end:
                return stage_number
        raise IndexError(f"Global sample index out of range: {global_index}")

    def forward(self, cld_rgb_nrm, rgb, choose):
        return self.model(cld_rgb_nrm, rgb, choose)

    def training_step(self, batch, batch_idx):
        labels, cld_rgb_nrm, choose, rgb, asmb_kp_targ_ofst, kp_targ_ofst, RTs,base_obj_id = batch["data"]
        pred_rgbd_seg, pred_okp_of, pred_asmb_okp_of = self(cld_rgb_nrm, rgb, choose)

        pred_rgbd_seg = pred_rgbd_seg.contiguous().view(labels.numel(), self.n_classes)
        
        loss_seg = self.criterion_seg(pred_rgbd_seg, labels.view(-1))
        target_obj_id = base_obj_id - 1
        loss_of = self.criterion_of(pred_okp_of,kp_targ_ofst,labels,target_obj_id)
        loss_of_asmb = self.criterion_aof(pred_asmb_okp_of, asmb_kp_targ_ofst, labels,base_obj_id)
        
        loss = (2 * loss_seg + loss_of + loss_of_asmb) / 4

        labels = labels.view(-1)
        mask = labels != 0
        pred_classes_rgbd = torch.argmax(pred_rgbd_seg, dim=1)
        seg_acc = accuracy(pred_classes_rgbd[mask], labels[mask],task="multiclass", num_classes=self.n_classes)



        self.log("seg_train_accuracy", seg_acc, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("train_of_loss", loss_of, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("train_of_asmb_loss", loss_of_asmb, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("train_seg_loss", loss_seg, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        
        return loss

    def validation_step(self, batch, batch_idx):
        labels, cld_rgb_nrm, choose, rgb, asmb_kp_targ_ofst, kp_targ_ofst, RTs, base_obj_id = batch["data"]
        pred_rgbd_seg, pred_okp_of,pred_asmb_okp_of  = self(cld_rgb_nrm, rgb, choose)

        pred_rgbd_seg_flat = pred_rgbd_seg.contiguous().view(labels.numel(), self.n_classes)
      
        loss_seg = self.criterion_seg(pred_rgbd_seg_flat, labels.view(-1))
        target_obj_id = base_obj_id - 1
        loss_of = self.criterion_of(pred_okp_of,kp_targ_ofst,labels,target_obj_id)
        loss_of_asmb = self.criterion_aof(pred_asmb_okp_of, asmb_kp_targ_ofst, labels,base_obj_id)
        loss = (2 * loss_seg + loss_of + loss_of_asmb) / 4

        labels_flat = labels.view(-1)
        mask = labels_flat != 0
        pred_classes_rgbd = torch.argmax(pred_rgbd_seg_flat, dim=1)

        val_seg_acc = accuracy(pred_classes_rgbd[mask], labels_flat[mask],task="multiclass", num_classes=self.n_classes)

        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_seg_accuracy", val_seg_acc, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_of_loss", loss_of, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("val_of_asmb_loss", loss_of_asmb, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)

        return loss

    def test_step(self, batch, batch_idx):
        labels, cld_rgb_nrm, choose, rgb, asmb_kp_targ_ofst, kp_targ_ofst, RTs,base_obj_id = batch["data"]
        pred_rgbd_seg, pred_okp_of, pred_asmb_okp_of = self(cld_rgb_nrm, rgb, choose)

        indices = batch["index"]

        batch_dict = {
                "index": [],
                "batch_pred_rgbd_seg": [], # saving all probs , preds = torch.argmax(logits, dim=1)
                "batch_pred_okp_of": [],
                "batch_pred_asmb_okp_of": [],
                "batch_gt_labels": [],
                "batch_gt_okp_of": [],
                "batch_gt_asmb_okp_of": []
            }

        with open('train/test_indices.json', 'r') as f:
            test_indices = json.load(f)

        for i in range(len(indices)):
            print("saving sample at index : ", str(indices[i].item()))
            print("sample index in test_indices.json :", str(indices[i].item() in test_indices))
            batch_dict["index"].append(indices[i].item())
            batch_dict["batch_pred_rgbd_seg"].append(pred_rgbd_seg[i].detach().cpu())
            batch_dict["batch_pred_okp_of"].append(pred_okp_of[i].detach().cpu())
            batch_dict["batch_pred_asmb_okp_of"].append(pred_asmb_okp_of[i].detach().cpu())
            batch_dict["batch_gt_labels"].append(labels[i].detach().cpu())
            batch_dict["batch_gt_okp_of"].append(kp_targ_ofst[i].detach().cpu())
            batch_dict["batch_gt_asmb_okp_of"].append(asmb_kp_targ_ofst[i].detach().cpu())

            # Save this batch's predictions to file
            out_path = os.path.join(self.save_dir, f"batch_{batch_idx:05d}.pt")
            torch.save(batch_dict, out_path)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        
        # Use the manager to get a scheduler dict
        if self.lr_manager is not None:
            scheduler_dict = self.lr_manager.get_scheduler_dict(optimizer)
            if scheduler_dict is not None:
                # Return both optimizer and scheduler
                return [optimizer], [scheduler_dict]
        
        # Otherwise, just return the optimizer
        print("No lr_scheduler set ...")
        return optimizer

    def setup(self, stage=None):
        # Concatenate the datasets from the list.
        self.concat_dataset = ConcatDataset(self.datasets)
        wrapped_dataset = IndexedWrapper(self.concat_dataset)

        """
        # Compute split sizes: 80% for training, 20% for validation.
        train_size = int(0.8 * len(self.concat_dataset))
        val_size = len(self.concat_dataset) - train_size
        
        # Perform the split once so that both loaders use the same subsets.
        self.train_dataset, self.val_dataset = random_split(self.concat_dataset, [train_size, val_size])
        """
        # Load saved indices
        train_indices = _load_json_list(os.path.join(self.split_dir, "train_indices.json"))
        val_indices = _load_json_list(os.path.join(self.split_dir, "val_indices.json"))
        test_indices = _load_json_list(os.path.join(self.split_dir, "test_indices.json"))

        stage_lengths = [len(dataset) for dataset in self.datasets]
        self.stage_offsets = []
        offset = 0
        for stage_number, length in enumerate(stage_lengths, start=1):
            self.stage_offsets.append((stage_number, offset, offset + length))
            offset += length
        flagged_indices = _load_flagged_indices(self.flag_file, stage_lengths)
        removed_rows: list[dict[str, int | str]] = []
        train_indices, removed = _filter_indices(
            "train", train_indices, self.datasets, stage_lengths, flagged_indices, self.min_role_points
        )
        removed_rows.extend(removed)
        val_indices, removed = _filter_indices(
            "val", val_indices, self.datasets, stage_lengths, flagged_indices, self.min_role_points
        )
        removed_rows.extend(removed)
        test_indices, removed = _filter_indices(
            "test", test_indices, self.datasets, stage_lengths, flagged_indices, self.min_role_points
        )
        removed_rows.extend(removed)

        _write_json(os.path.join(self.run_dir, "train_indices_used.json"), train_indices)
        _write_json(os.path.join(self.run_dir, "val_indices_used.json"), val_indices)
        _write_json(os.path.join(self.run_dir, "test_indices_used.json"), test_indices)
        _write_removed_csv(os.path.join(self.run_dir, "excluded_indices.csv"), removed_rows)

        # Create subsets
        self.train_dataset = Subset(wrapped_dataset, train_indices)
        self.val_dataset = Subset(wrapped_dataset, val_indices)
        self.test_dataset = Subset(wrapped_dataset, test_indices)


        print(f"Total dataset size: {len(self.concat_dataset)}")
        print(f"Train dataset size: {len(self.train_dataset)}")
        print(f"Validation dataset size: {len(self.val_dataset)}")
        print(f"Test dataset size: {len(self.test_dataset)}")
        print(f"Excluded samples: {len(removed_rows)}")
        print(f"Filtered split artifacts: {self.run_dir}")

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.workers,
            pin_memory=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=True
        )



def main():

    parser = argparse.ArgumentParser()

    # General arguments
    parser.add_argument('--gpus', default=4, type=int, metavar='N',
                        help='number of GPUs per node')
    parser.add_argument('--nodes', default=1, type=int, metavar='N',
                        help='number of nodes')
    parser.add_argument('--epochs', default=2, type=int, metavar='N',
                        help='maximum number of epochs to run')
    parser.add_argument('--bs', default=8, type=int, metavar='N',
                        help='batch size for training')
    parser.add_argument('--lr', default=1e-4, type=float, metavar='N',
                        help='learning rate for training')
    parser.add_argument('--weight-decay', default=1e-4, type=float,
                        help='Adam weight decay for regularization')
    parser.add_argument('--gradient-clip-val', default=1.0, type=float,
                        help='Lightning gradient clipping value; set 0 to disable')
    parser.add_argument('--early-stopping-patience', default=12, type=int,
                        help='stop after this many validation checks without val_loss improvement; set 0 to disable')
    parser.add_argument('--early-stopping-min-delta', default=0.001, type=float,
                        help='minimum val_loss improvement required by early stopping')
    parser.add_argument('--num-workers', default=10, type=int,
                        help='DataLoader workers per DDP process')
    parser.add_argument('--num-sanity-val-steps', default=2, type=int,
                        help='Lightning sanity validation steps before training; set 0 for smoke tests')
    parser.add_argument('--limit-train-batches', default=1.0, type=float,
                        help='Lightning limit_train_batches value; use a small integer for smoke tests')
    parser.add_argument('--limit-val-batches', default=1.0, type=float,
                        help='Lightning limit_val_batches value; use a small integer for smoke tests')
    parser.add_argument('--train_step_size', default=11, type=int, metavar='N',
                        help='train_step_size = total_samples / ( batch_size * gpus)')
    
    # lr_scheduler arguments
    parser.add_argument('--scheduler_mode', default='cyclic', type=str, choices=['cyclic', 'step', 'None'],
                        help='set the lr_scheduler to : cyclic or step')
    parser.add_argument('--gamma', default=0.1, type=float, metavar='N',
                        help='gamma for lr_scheduler')
    parser.add_argument('--base_lr', default=1e-5, type=float, metavar='N',
                        help='base_lr for lr_scheduler')
    parser.add_argument('--max_lr', default=1e-3, type=float, metavar='N',
                        help='max_lr for lr_scheduler')
    parser.add_argument('--sample-variant', default='mixture', type=str,
                        help='preprocessed sample variant to load: mixture, random, role_aware, or default')
    parser.add_argument('--dataset-root', default=os.environ.get("PVRA_DATASET_ROOT", "datasets/Nema17_reducer_dataset"),
                        help='dataset root containing stage_<N> directories')
    parser.add_argument('--split-dir', default='train',
                        help='directory containing train_indices.json, val_indices.json, and test_indices.json')
    parser.add_argument('--flag-file', default='outputs/preprocessing_visual_checks/flagged_frames.json',
                        help='manual visual QA flag file; missing file is ignored')
    parser.add_argument('--min-role-points', default=50, type=int,
                        help='exclude samples where base or target has fewer sampled points; set 0 to disable')
    parser.add_argument('--run-name', default='',
                        help='optional run name; defaults to timestamped sample-variant name')
    parser.add_argument('--run-dir', default=os.environ.get("PVRA_RUN_DIR", ""),
                        help='directory for config, used splits, exclusions, and checkpoints')
    parser.add_argument('--num-classes', default=3, type=int,
                        help='segmentation output classes; current role-label default is 3')

    # BatchNorm momentum scheduler arguments
    parser.add_argument('--bn_mode', default='exponential', type=str, choices=['exponential', 'linear', 'None'],
                        help="BatchNorm momentum decay mode ('exponential' or 'linear')")
    # Exponential decay arguments
    parser.add_argument('--bn_momentum', default=0.9, type=float,
                        help='Initial BatchNorm momentum for exponential decay')
    parser.add_argument('--bn_decay', default=0.95, type=float,
                        help='Decay rate for BatchNorm momentum in exponential decay')
    parser.add_argument('--decay_step', default=100, type=int,
                        help='Number of steps before applying exponential decay')

    # Linear decay arguments
    parser.add_argument('--linear_start_momentum', default=0.9, type=float,
                        help='Starting momentum for linear decay')
    parser.add_argument('--linear_end_momentum', default=0.1, type=float,
                        help='Final momentum for linear decay')
    parser.add_argument('--linear_total_epochs', default=100, type=int,
                        help='Total epochs over which to apply linear decay')

    # BatchNorm momentum clipping
    parser.add_argument('--bnm_clip', default=0.01, type=float,
                        help='Minimum allowable BatchNorm momentum')

    args = parser.parse_args()
    print("Parsed arguments:", args)

    if not args.run_name:
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.run_name = f"pvra_{args.sample_variant}_{timestamp}"
    if not args.run_dir:
        args.run_dir = os.path.join("outputs", "training_runs", args.run_name)
    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "checkpoints"), exist_ok=True)

    run_config = vars(args).copy()
    run_config["git_revision"] = _git_revision()
    run_config["created_at"] = dt.datetime.now().isoformat(timespec="seconds")
    _write_json(os.path.join(args.run_dir, "run_config.json"), run_config)
    config = Namespace(mini_batch_size=args.bs // args.gpus)

    #===================================================================================================
    if args.bn_mode == 'None':
        print("bnm_scheduler is not set")
        bn_scheduler = []
    else:
        print("Using bnm_scheduler in mode :", args.bn_mode)
        bn_scheduler = [BatchNormMomentumScheduler(
        mode=args.bn_mode,
        args=args,
        config=config,
        bnm_clip=args.bnm_clip
        )]

        
    if args.scheduler_mode == 'None':
        print("lr_scheduler is not set")
        lr_manager = None

    else:
        print("Using lr_scheduler in mode :", args.scheduler_mode)
        lr_manager = LRSchedulerManager(
                mode= args.scheduler_mode,
                train_step_size= args.train_step_size,
                gamma=args.gamma,
                base_lr=args.base_lr,
                max_lr=args.max_lr
            )
    #======================================================================================================
    
    root_path = args.dataset_root

    dataset1 = Dataset(root_path, "stage_1", sample_variant=args.sample_variant)
    dataset2 = Dataset(root_path, "stage_2", sample_variant=args.sample_variant)
    dataset3 = Dataset(root_path, "stage_3", sample_variant=args.sample_variant)
    dataset4 = Dataset(root_path, "stage_4", sample_variant=args.sample_variant)

    dataset = [dataset1, dataset2, dataset3, dataset4]

    logger = TensorBoardLogger(os.environ.get("PVRA_LOG_DIR", "lightning_logs"), name=args.run_name)
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(args.run_dir, "checkpoints"),
        filename="{epoch:03d}-{val_loss:.6f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")
    callbacks = bn_scheduler + [checkpoint_callback, lr_monitor]
    if args.early_stopping_patience > 0:
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=args.early_stopping_patience,
                min_delta=args.early_stopping_min_delta,
                verbose=True,
            )
        )

    Test = False
    
    if not Test:

        model = SemanticSegmentationModel(dataset,
                                        lr_manager = lr_manager, 
                                        batch_size=args.bs, 
                                        lr=args.lr, # if lr_manger is not set this optimizer will use this
                                        step_size= args.train_step_size,
                                        num_classes=args.num_classes,
                                        split_dir=args.split_dir,
                                        run_dir=args.run_dir,
                                        flag_file=args.flag_file,
                                        min_role_points=args.min_role_points,
                                        weight_decay=args.weight_decay,
                                        num_workers=args.num_workers)


        # Crucial to sync bathcnorms in mult-gpu training
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

        trainer = pl.Trainer(max_epochs=args.epochs,
                            num_nodes = args.nodes,
                            accelerator="gpu", 
                            strategy="ddp", 
                            logger = logger,
                            devices=args.gpus, 
                            check_val_every_n_epoch=1,
                            callbacks=callbacks,
                            accumulate_grad_batches=2,
                            log_every_n_steps=1,
                            gradient_clip_val=args.gradient_clip_val if args.gradient_clip_val > 0 else None,
                            num_sanity_val_steps=args.num_sanity_val_steps,
                            limit_train_batches=args.limit_train_batches,
                            limit_val_batches=args.limit_val_batches)
                            # callbacks=[bn_scheduler]
                            # precision="bf16-mixed"
                            # gradient_clip_val=1.0
                            # accumulate_grad_batches=2
                            # detect_anomaly=True

        #ckpt_root = os.environ["PVRA_CHECKPOINT_DIR"]
        #ckpt_file = glob.glob(os.path.join(ckpt_root, "*.ckpt"))                  
        #trainer.fit(model, ckpt_path=ckpt_file[0])
        trainer.fit(model)
        print("Training completed successfully!")

    else:
        

        print("Testing the model ...")
        ckpt_root = os.environ.get("PVRA_CHECKPOINT_DIR", "lightning_logs/checkpoints")
        ckpt_file = glob.glob(os.path.join(ckpt_root, "*.ckpt"))
        version_dir = os.path.dirname(ckpt_root[0].rstrip("/"))
        hparams_path = os.path.join(version_dir, "hparams.yaml")

        model = SemanticSegmentationModel(dataset, batch_size=3)

        model.load_state_dict(torch.load(ckpt_file[0])["state_dict"])

        """
        model = SemanticSegmentationModel.load_from_checkpoint(checkpoint_path=ckpt_file[0],  
                                                               hparams_file=hparams_path,
                                                               dataset = dataset,
                                                               dataset_list=["stage_1", "stage_2", "stage_3", "stage_4"],
                                                               root_path=root_path,
                                                               map_location=None,)
        """

        trainer = pl.Trainer(accelerator="gpu",
                          devices=1)
        trainer.test(model)



if __name__ == "__main__":
    main()
