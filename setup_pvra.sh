#!/bin/bash
# Purpose: Create a PVRA Conda environment from environment.yml and requirements.txt.
# Author: @kulunu_samaarwickrama
# Copyright (c) 2026 @kulunu_samaarwickrama

set -euo pipefail

ENV_NAME="${PVRA_ENV_NAME:-pvra}"

if command -v mamba >/dev/null 2>&1; then
  mamba env create -f environment.yml
else
  conda env create -f environment.yml
fi

conda run -n "$ENV_NAME" pip install -r requirements.txt

echo "PVRA environment setup complete: $ENV_NAME"
