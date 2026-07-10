#!/bin/bash
# Purpose: Run the legacy PVRA single-dataset training entry point locally.
# Author: @kulunu_samaarwickrama
# Copyright (c) 2026 @kulunu_samaarwickrama

set -euo pipefail

cd "${PVRA_PROJECT_DIR:-$(pwd)}"
python -m train.train_L
