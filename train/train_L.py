"""Legacy PVRA training entry point.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

import os
import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from lib.dataloader import Dataset
from lib.pvnra import PVRA
from lib.batch_norm_scheduler import BatchNormMomentumScheduler
from lib.lr_scheduler import LRSchedulerManager
from lib.loss import FocalLoss, OFLoss
from torchmetrics.functional import accuracy
from pytorch_lightning.strategies import DDPStrategy
import psutil, os
import argparse
from argparse import Namespace
from pytorch_lightning.loggers import TensorBoardLogger

# prev trained with num_points = 8192!


class SemanticSegmentationModel(pl.LightningModule):
    def __init__(self, dataset, lr_manager= None, batch_size=8, lr=1e-4, num_classes=6, in_channels=6, step_size=10, gamma=0.5):
        super(SemanticSegmentationModel, self).__init__()
        self.model = PVRA(num_classes, pcld_input_channels=in_channels, pcld_use_xyz=True,
        num_kps=8, num_points=12288)
        self.criterion_seg = FocalLoss(alpha=None, gamma=2)
        self.criterion_of = OFLoss(sigma=1.0)
        self.lr = lr
        self.batch_size = batch_size
        self.train_step_size = step_size
        self.gamma = gamma
        self.dataset = dataset
        self.target_obj = dataset.target_obj_id
        self.base_obj = dataset.base_obj_id
        self.n_kpts = dataset.n_keypoints
        self.n_classes = num_classes
        self.lr_manager = lr_manager


    def forward(self, cld_rgb_nrm, rgb, choose):
        return self.model(cld_rgb_nrm, rgb, choose)

    def training_step(self, batch, batch_idx):
        labels, cld_rgb_nrm, choose, rgb, asmb_kp_targ_ofst, kp_targ_ofst, RTs, _base_obj_id = batch
        pred_rgbd_seg, pred_okp_of, pred_asmb_okp_of = self(cld_rgb_nrm, rgb, choose)

        pred_rgbd_seg = pred_rgbd_seg.view(labels.numel(), -1)


        labels = labels.view(-1)
        mask = labels != 0
        pred_classes_rgbd = torch.argmax(pred_rgbd_seg, dim=1)
        
         
        seg_acc = accuracy(pred_classes_rgbd[mask], labels[mask],task="multiclass", num_classes=self.n_classes)

        loss_seg = self.criterion_seg(pred_rgbd_seg, labels.view(-1))
        loss_of = self.criterion_of(pred_okp_of, kp_targ_ofst, labels)
        loss_of_asmb = self.criterion_of(pred_asmb_okp_of, asmb_kp_targ_ofst, labels)
        loss = (2 * loss_seg + loss_of + loss_of_asmb) / 4

        self.log("seg_train_accuracy", seg_acc, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("train_of_loss", loss_of, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("train_of_asmb_loss", loss_of_asmb, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("train_seg_loss", loss_seg, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        
        return loss

    def validation_step(self, batch, batch_idx):
        labels, cld_rgb_nrm, choose, rgb, asmb_kp_targ_ofst, kp_targ_ofst, RTs, _base_obj_id = batch
        pred_rgbd_seg, pred_okp_of,pred_asmb_okp_of  = self(cld_rgb_nrm, rgb, choose)

        pred_rgbd_seg = pred_rgbd_seg.view(labels.numel(), -1)
      
        loss_seg = self.criterion_seg(pred_rgbd_seg, labels.view(-1))
        loss_of = self.criterion_of(pred_okp_of,kp_targ_ofst, labels)
        loss_of_asmb = self.criterion_of(pred_asmb_okp_of, asmb_kp_targ_ofst, labels)
        loss = (2 * loss_seg + loss_of + loss_of_asmb) / 4

        labels = labels.view(-1)
        mask = labels != 0
        pred_classes_rgbd = torch.argmax(pred_rgbd_seg, dim=1)

        val_seg_acc = accuracy(pred_classes_rgbd[mask], labels[mask],task="multiclass", num_classes=self.n_classes)

        self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_seg_accuracy", val_seg_acc, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_of_loss", loss_of, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)
        self.log("val_of_asmb_loss", loss_of_asmb, on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr) 
        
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
        # Perform the split once and store the results
        train_size = int(0.8 * len(self.dataset))
        val_size = len(self.dataset) - train_size
        self.train_dataset, self.val_dataset = random_split(self.dataset, [train_size, val_size])
        print(f"Train dataset size: {len(self.train_dataset)}")
        print(f"Val dataset size: {len(self.val_dataset)}")

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=10, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=10, pin_memory=True)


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
   
    # lr_scheduler arguments
    parser.add_argument('--scheduler_mode', default='cyclic', type=str, choices=['cyclic', 'step', 'None'],
                        help='set the lr_scheduler to : cyclic or step')
    parser.add_argument('--gamma', default=0.1, type=float, metavar='N',
                        help='gamma for lr_scheduler')
    parser.add_argument('--base_lr', default=1e-5, type=float, metavar='N',
                        help='base_lr for lr_scheduler')
    parser.add_argument('--max_lr', default=1e-3, type=float, metavar='N',
                        help='max_lr for lr_scheduler')
    parser.add_argument('--train_step_size', default=11, type=int, metavar='N',
                        help='train_step_size = total_samples / ( batch_size * gpus)')
    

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

     #===================================================================================================
    if args.bn_mode == 'None':
        print("bnm_scheduler is not set")
        bn_scheduler = []
    else:
        print("Using bnm_scheduler in mode :", args.bn_mode)
        bn_scheduler = BatchNormMomentumScheduler(
        mode=args.bn_mode,
        args=args,
        config=config,
        bnm_clip=args.bnm_clip
        )

        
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
    
    root_path = os.environ.get("PVRA_DATASET_ROOT", "datasets/Nema17_reducer_dataset")
    scene_id = "stage_1"
    dataset = Dataset(root_path, scene_id)

    print("Running train_L.py")

    config = Namespace(mini_batch_size=args.bs // args.gpus)


    model = SemanticSegmentationModel(dataset,
                                      lr_manager = lr_manager, 
                                      batch_size=args.bs, 
                                      lr=args.lr, # if lr_manger is not set this optimizer will use this
                                      step_size= args.train_step_size)

    # Crucial to sync bathcnorms in mult-gpu training
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    logger = TensorBoardLogger(
        os.environ.get("PVRA_LOG_DIR", "lightning_logs"),
        name="50eph_12bs_bnmsched_lrmanaged",
    )

    trainer = pl.Trainer(max_epochs=args.epochs,
                        num_nodes = args.nodes,
                        accelerator="gpu", 
                        strategy="ddp", 
                        logger = logger,
                        devices=args.gpus, 
                        check_val_every_n_epoch=1,
                        log_every_n_steps=1,
                        callbacks=bn_scheduler)
                        # precision="bf16-mixed"
                        # gradient_clip_val=1.0
                        # accumulate_grad_batches=2
                        # detect_anomaly=True
                      
    #trainer.fit(model, ckpt_path=os.environ["PVRA_CHECKPOINT_PATH"])
    trainer.fit(model)
    print("Training completed successfully!")



if __name__ == "__main__":
    main()
