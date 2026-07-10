# PVRA: Pointwise Keypoint Voting for Robotic Assembly

PVRA is a PyTorch/PyTorch Lightning research codebase for progressive robotic assembly perception from RGB-D observations. Given a staged assembly scene, PVRA predicts pointwise assembly roles, the current target-object pose, and the assembled target pose. The code accompanies the paper **PVRA: A Pointwise Keypoint Voting Framework for Robotic Assembly**.

<p align="center">
  <img src="assets/pvra_network.png" alt="PVRA network overview" width="900">
</p>

This repository is a public reproducibility package. It intentionally does **not** include private datasets, generated preprocessing tensors, training logs, checkpoints, Slurm outputs, submission material, or pretrained weights.

## What PVRA Does

PVRA builds on the RGB-D feature fusion and pointwise voting ideas used in PVN3D-style 6D pose estimation, but adapts the task to progressive assembly:

- semantic role segmentation: `background/context`, `current target`, and `current base`,
- keypoint offset voting for the current target pose,
- assembly keypoint offset voting for the target pose after assembly,
- evaluation with symmetry-aware MSSD, threshold accuracies, and Step SLA-AUC.

The model is intended for research use. It predicts perception outputs for downstream robotic manipulation; it is not a complete robot controller.

## Repository Layout

```text
lib/                    PVRA model, dataloaders, losses, feature extractors
train/                  training entry points and split files
eval/                   inference, pose recovery, metrics, and baseline evaluation
tools/                  preprocessing and visualization utilities
foundationpose/         helper scripts for running FoundationPose externally
train_pvra*.sh          sanitized Slurm examples
test_pvra*.sh           sanitized Slurm smoke-test examples
environment.yml         Conda environment specification
requirements.txt        optional pip dependencies
```

## Dataset Contract

The dataset is external. The expected root layout follows staged assembly folders:

```text
Nema17_reducer_dataset/
  gt_assembly_poses.json
  models_info.json
  model_meshes/
  model_pointcloud/
  keypoints/
  stage_1/
    rgb/
    depth/
    seg_maps/
    scene_camera.json
    scene_gt.json
    scene_w_gt.json
    cld_rgb_nrms_mixture/
    labels_mixture/
  stage_2/
  stage_3/
  stage_4/
```

The active public training path expects the regenerated `mixture` preprocessing variant by default. The canonical split files used by the reported experiment are included under `train/`.

## Environment

Create the PVRA environment with Conda/Mamba:

```bash
mamba env create -f environment.yml
mamba activate pvra
pip install -r requirements.txt
```

PyTorch, CUDA, and PyTorch3D builds are platform-sensitive. If the environment solve fails, install compatible versions from the official PyTorch and PyTorch3D instructions for your CUDA/runtime stack.

### Pretrained ResNet Weights

The pretrained ResNet-34 weight file is not bundled. Download the torchvision ResNet-34 weights or provide a compatible `resnet34-333f7ec4.pth` file, then set:

```bash
export PVRA_RESNET_MODEL_DIR=/path/to/resnet/weights
```

If unset, the code looks for weights under `lib/ResNet_pretrained_mdl/`.

## Preprocessing

Generate sampled point/RGB/normal tensors and compact role labels from the staged RGB-D dataset:

```bash
python tools/preprocess_cld_rgb_nrms.py   --dataset-root /path/to/Nema17_reducer_dataset   --source-root /path/to/Nema17_reducer_dataset   --methods mixture   --stages 1 2 3 4   --gaussian-fraction 0.85   --gaussian-sigma 0.22   --overwrite
```

Available methods are `random`, `mixture`, and `role_aware`. The reported PVRA comparison uses `mixture`.

Visualize generated annotations before training:

```bash
python tools/visualize_groundtruth_annotations.py   --dataset-root /path/to/Nema17_reducer_dataset   --sample-variant mixture   --stages 1 2 3 4   --view rgb
```

## Training

Local single-node command template:

```bash
python -m train.train_L_multi_dataset   --dataset-root /path/to/Nema17_reducer_dataset   --gpus=1 --nodes=1 --bs=4 --epochs=100 --lr=1e-4   --weight-decay=1e-4 --gradient-clip-val=1.0   --scheduler_mode=step --bn_mode=None --train_step_size=700 --gamma=0.8   --sample-variant=mixture --min-role-points=50 --num-classes=3   --run-name=pvra_mixture_public   --run-dir=outputs/training_runs/pvra_mixture_public
```

Sanitized Slurm examples are provided in `train_pvra2.sh` and `test_pvra2.sh`. Replace placeholder account, project, scratch, and environment paths before use.

## PVRA Inference And Evaluation

Run checkpoint inference on the test split:

```bash
python -m eval.inference   --dataset-root /path/to/Nema17_reducer_dataset   --checkpoint /path/to/checkpoint.ckpt   --indices-file train/test_indices.json   --output-dir outputs/inference/pvra_test
```

Evaluate saved PVRA predictions:

```bash
python -m eval.run_saved_predictions   --prediction-dir outputs/inference/pvra_test/batches   --dataset-root /path/to/Nema17_reducer_dataset   --output-dir outputs/files/evaluation/pvra_test   --tau-max 0.5 --tau-step 0.01   --fixed-thresholds 0.05,0.10,0.15,0.20
```

Run CAD-ICP-PCA baseline evaluation:

```bash
python -m eval.baseline_cad_icp   --dataset-root /path/to/Nema17_reducer_dataset   --indices-file train/test_indices.json   --output-dir outputs/files/evaluation/cad_icp_pca   --sample-variant mixture   --min-points 50   --init pca
```

Combine method result summaries and generate comparison figures:

```bash
python -m eval.combine_method_results   --output-dir outputs/files/evaluation/combined_comparison
```

## FoundationPose Baseline

FoundationPose is not installed in the PVRA environment and is not vendored here. Install FoundationPose from its official repository and run it in its own environment/container. This repository provides only Nema17 helper scripts under `foundationpose/` for producing prediction CSV files compatible with PVRA evaluation.

Typical flow:

1. Install FoundationPose externally.
2. Copy or mount `foundationpose/run_nema17_foundationpose.py` into that environment.
3. Run `foundationpose/test_nema17_inference.sh` for a one-sample smoke test.
4. Run `foundationpose/nema17_inference.sh` for the selected test indices.
5. Evaluate the resulting CSV from PVRA:

```bash
python -m eval.evaluate_foundationpose_predictions   --dataset-root /path/to/Nema17_reducer_dataset   --prediction-csv /path/to/foundationpose_predictions.csv   --output-dir outputs/files/evaluation/foundationpose
```

## Reported Result Snapshot

The paper reports symmetry-aware metrics on the Nema17 test split. Headline corrected values:

| Method | Samples | Step Acc@0.15d | Target AUC | Assembly AUC | Step SLA-AUC |
|---|---:|---:|---:|---:|---:|
| FoundationPose with annotation masks | 282 | 0.989 | 0.941 | 0.921 | 0.927 |
| FoundationPose with PVRA masks | 227 | 0.771 | 0.770 | 0.881 | 0.727 |
| PVRA | 280 | 0.893 | 0.745 | 0.790 | 0.757 |
| CAD-ICP-PCA with annotation masks | 215 | 0.344 | 0.576 | 0.416 | 0.379 |
| CAD-ICP-PCA with PVRA masks | 227 | 0.286 | 0.521 | 0.420 | 0.337 |


### Qualitative Examples

The GIF below shows representative qualitative comparisons for PVRA, FoundationPose, and CAD-ICP-PCA on selected Nema17 test instances. Green boxes denote target-pose estimates and red boxes denote assembled-target estimates.

<p align="center">
  <img src="assets/qualitative_results.gif" alt="PVRA qualitative results" width="900">
</p>

## Disclaimer

This code is released for research and reproducibility. It is provided "as is", without warranty of any kind. The authors and copyright holder are not responsible for unseen faults, deployment failures, unsafe robot behavior, data loss, or other consequences arising from use or modification of this code. Validate all outputs and safety-critical behavior independently before any real-world robotic deployment.

## License

PVRA source code is released under the MIT License. See `LICENSE` and `THIRD_PARTY_NOTICES.md` for third-party components, inspirations, and external dependency notes.
