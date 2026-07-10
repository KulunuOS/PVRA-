# Third-Party Notices

PVRA source code is released under the MIT License by @kulunu_samaarwickrama.

This repository uses, reimplements, or is inspired by several external research and software components. Users are responsible for complying with the licenses of all dependencies they install or use.

## PyTorch, torchvision, and ResNet

PVRA uses PyTorch and torchvision-compatible ResNet-34 feature extraction. Pretrained ResNet weights are not included in this repository. Obtain pretrained weights through torchvision or another license-compatible source and place them in the configured `PVRA_RESNET_MODEL_DIR`.

## PyTorch3D

Some geometric operations and installation paths rely on PyTorch3D. Install PyTorch3D from its official distribution channel for your CUDA/PyTorch version.

## PVN3D, PointNet++, and DenseFusion Lineage

PVRA is architecturally inspired by PVN3D-style RGB-D fusion and pointwise keypoint voting, PointNet++-style point feature extraction, and DenseFusion-style RGB-D feature fusion. Several modules in this repository are reimplemented or adapted for the progressive assembly setting rather than vendored as external source distributions.

## FoundationPose

FoundationPose is not included in this repository. The `foundationpose/` directory contains only helper scripts for applying an independently installed FoundationPose environment to the Nema17-style dataset and exporting CSV predictions for PVRA evaluation. Install and cite FoundationPose according to its official repository and license.

## Dataset

The Nema17 reducer dataset and generated preprocessing artifacts are not included. Obtain or generate the dataset separately and follow the expected dataset layout documented in `README.md`.
