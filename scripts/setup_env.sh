#!/usr/bin/env bash
# One-time conda env setup on Euler (installing packages on the login node is fine;
# running our programs there is not). Usage: bash scripts/setup_env.sh [cu132|cu128]
set -eo pipefail
CUDA_TAG="${1:-cu132}"   # use cu128 if the driver on the GPU nodes is older than 580
module load conda/miniforge
bootstrap-conda >/dev/null 2>&1 || true
eval "$(conda shell.bash hook)"
conda env list | grep -q "^cfss " || conda create -y -n cfss python=3.12
conda activate cfss
pip install "torch==2.15.*" --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
pip install -r requirements.txt
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"
