#!/bin/bash
# Purpose: Submit a sanitized PVRA training job on a Slurm cluster.
# Author: @kulunu_samaarwickrama
# Copyright (c) 2026 @kulunu_samaarwickrama
#
# This template is provided as an example. Replace placeholder Slurm values and
# set the environment variables below for your cluster before submitting.

#SBATCH --job-name=pvra_train
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --gres=gpu:<GPU_TYPE>:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_output/pvra_train_%j.out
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

srun --export=ALL "$PY" -m train.train_L_multi_dataset   --dataset-root="$PVRA_DATASET_ROOT"   --gpus=4 --nodes=1 --bs=4 --epochs=100 --lr=1e-4   --weight-decay=1e-4 --gradient-clip-val=1.0   --early-stopping-patience=12 --early-stopping-min-delta=0.001   --scheduler_mode=step --bn_mode=None --train_step_size=700 --gamma=0.8   --sample-variant=mixture --min-role-points=50 --num-classes=3   --run-name=pvra_mixture_public   --run-dir=outputs/training_runs/pvra_mixture_public
