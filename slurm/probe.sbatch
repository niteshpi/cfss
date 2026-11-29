#!/usr/bin/env bash
#SBATCH -p research
#SBATCH -J cfss_probe
#SBATCH -o logs/probe_%j.out -e logs/probe_%j.err
#SBATCH -t 0-00:20:00
#SBATCH --gres=gpu:a100:1 -c 1
#SBATCH --mem=16G

# Phase 1a GPU checks: versions, kernel correctness, offline-vs-JIT compile match,
# R1 launch check, stage timing. Another GPU type:
#   sbatch --gres=gpu:rtxa4500:1 slurm/probe.sbatch rtxa4500
set -eo pipefail
GPU_KEY="${1:-a100}"
source slurm/env.sh

python scripts/check_env.py
python scripts/probe_kernel.py --gpu "$GPU_KEY" --out "results/processed/probe_${GPU_KEY}.json"
python -m pytest -q tests/test_kernel.py
