#!/bin/bash
# Purpose: Run smoke-test Nema17 FoundationPose inference in an external FoundationPose environment.
# Author: @kulunu_samaarwickrama
# Copyright (c) 2026 @kulunu_samaarwickrama
#
# Install FoundationPose separately. This script is a template for an Apptainer
# or similar container setup and writes predictions for PVRA evaluation.

#SBATCH --job-name=fp_nema17
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --gres=gpu:<GPU_TYPE>:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_output/foundationpose_nema17_smoke_%j.out

set -euo pipefail

CONTAINER="${FOUNDATIONPOSE_CONTAINER:?Set FOUNDATIONPOSE_CONTAINER}"
CODE_DIR="${FOUNDATIONPOSE_CODE_DIR:?Set FOUNDATIONPOSE_CODE_DIR}"
SCRIPT="${NEMA17_FOUNDATIONPOSE_SCRIPT:-foundationpose/run_nema17_foundationpose.py}"
DATASET_ROOT="${PVRA_DATASET_ROOT:?Set PVRA_DATASET_ROOT}"
INDICES_FILE="${PVRA_INDICES_FILE:-train/test_indices.json}"
OUT_DIR="${FOUNDATIONPOSE_OUTPUT_DIR:-outputs/inference/foundationpose_nema17_smoke}"
MASK_SOURCE="${MASK_SOURCE:-oracle}"
PVRA_MASK_DIR="${PVRA_MASK_DIR:-outputs/inference/pvra_masks}"
DEBUG_DIR="${DEBUG_DIR:-$OUT_DIR/debug}"

mkdir -p "$OUT_DIR" "$DEBUG_DIR" slurm_output

apptainer exec --cleanenv --nv   --bind="$PWD,$DATASET_ROOT"   "$CONTAINER"   bash -lc "cd '$CODE_DIR' && python '$SCRIPT'     --foundationpose-root '$CODE_DIR'     --dataset-root '$DATASET_ROOT'     --indices-file '$INDICES_FILE'     --output-dir '$OUT_DIR'     --mesh-root '$DATASET_ROOT/model_meshes'     --stages 1 2 3 4     --camera-frame depth_optical     --depth-scale 0.001     --mask-source '$MASK_SOURCE'     --pvra-mask-dir '$PVRA_MASK_DIR'     --mask-label-offset 0     --min-mask-pixels 50     --min-aligned-depth-pixels 100     --est-refine-iter 5     --debug 1     --debug-dir '$DEBUG_DIR'     --device cuda:0"
