#!/usr/bin/env bash
#SBATCH -p research
#SBATCH -J cfss_noise
#SBATCH -o logs/noise_%j.out -e logs/noise_%j.err
#SBATCH -t 0-00:40:00
#SBATCH --gres=gpu:rtx4000ada:1 -c 1
#SBATCH --mem=16G

# Noise study: the same few (shape, config) points measured 30 times each, to
# see how much timings vary from run to run on the main GPU.
#   sbatch -p instruction --exclude=euler01,euler02 -t 0:40:00 --gres=gpu:1 slurm/noise.sbatch
#   (lands on euler03/euler04: the full-size RTX 4000 Ada)
set -eo pipefail
source slurm/env.sh
nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv || true

python -m src.sweep --shapes noise --configs noise --repeats 30 --no-cublas \
    --require-device "${CFSS_GPU:-NVIDIA RTX 4000 Ada Generation}"

nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv || true
