#!/usr/bin/env bash
#SBATCH -p research
#SBATCH -J cfss_sweep
#SBATCH -o logs/sweep_%A_%a.out -e logs/sweep_%A_%a.err
#SBATCH -t 0-08:00:00
#SBATCH --gres=gpu:rtx4000ada:1 -c 2
#SBATCH --mem=24G

# Measurement sweep on the main GPU (RTX 4000 Ada). Run as a job array: each
# array task measures one shard of the configs on every chosen shape.
# Resumable: submit the same command again to continue unfinished shards.
#
# The rtx4000ada name covers two cards. The main GPU is the full-size RTX 4000
# Ada (euler03, euler04); euler01 has the 70 W SFF card. On instruction
# (euler01-04) exclude euler01 and euler02 so jobs land on euler03/euler04.
# The sweep refuses to add rows from a different GPU model to an existing file.
#
#   Pilot on instruction (45 min limit), 8 shards:
#     sbatch -p instruction --exclude=euler01,euler02 -t 0:40:00 --gres=gpu:1 --array=0-7 slurm/sweep.sbatch pilot 8
#   Timing smoke test (one task):
#     sbatch -p instruction --exclude=euler01,euler02 -t 0:15:00 --gres=gpu:1 slurm/sweep.sbatch smoke 1 smoke
set -eo pipefail
SHAPES="${1:-pilot}"
NSHARDS="${2:-8}"
CONFIGS="${3:-all}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
source slurm/env.sh

python -m src.sweep --shapes "$SHAPES" --configs "$CONFIGS" --shard "$SHARD" --nshards "$NSHARDS"
