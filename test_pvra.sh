#!/bin/bash
# Purpose: Submit a sanitized one-epoch PVRA Slurm smoke test.
# Author: @kulunu_samaarwickrama
# Copyright (c) 2026 @kulunu_samaarwickrama

#SBATCH --job-name=pvra_smoke_legacy
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --partition=<GPU_TEST_PARTITION>
#SBATCH --gres=gpu:<GPU_TYPE>:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=slurm_output/pvra_smoke_legacy_%j.out
#SBATCH --mail-user=<EMAIL_OR_REMOVE>
#SBATCH --mail-type=NONE

set -euo pipefail

cd "${PVRA_PROJECT_DIR:?Set PVRA_PROJECT_DIR to the PVRA repository path}"
PVRA_ENV_DIR="${PVRA_ENV_DIR:?Set PVRA_ENV_DIR to the Python environment path}"
PVRA_DATASET_ROOT="${PVRA_DATASET_ROOT:?Set PVRA_DATASET_ROOT to the dataset path}"
export PATH="$PVRA_ENV_DIR/bin:$PATH"

module purge || true
module load gcc cuda || true

PY="${PVRA_PYTHON:-python}"

srun --export=ALL "$PY" -m train.train_L_multi_dataset   --dataset-root="$PVRA_DATASET_ROOT"   --gpus=1 --nodes=1 --bs=1 --epochs=1 --lr=1e-4   --num-workers=0 --num-sanity-val-steps=0   --limit-train-batches=1 --limit-val-batches=1   --scheduler_mode=step --bn_mode=None --train_step_size=90 --gamma=0.25   --sample-variant=mixture --min-role-points=50 --num-classes=3   --run-name=pvra_smoke_legacy   --run-dir=outputs/training_runs/pvra_smoke_legacy
