#!/usr/bin/env bash
#SBATCH -p research
#SBATCH -J cfss_compile
#SBATCH -o logs/compile_%j.out -e logs/compile_%j.err
#SBATCH -t 0-01:00:00
#SBATCH -c 8
#SBATCH --mem=16G

# Offline compile of all 1,440 configs for one GPU arch and shape variant.
# CPU only: no GPU is requested. Resumable, so a requeued job continues.
#   sbatch slurm/compile_sweep.sbatch 89 aligned     (89 = RTX 4000 Ada, the main GPU)
#   sbatch slurm/compile_sweep.sbatch 89 m0_n0_k0
set -eo pipefail
ARCH="${1:-89}"
VARIANT="${2:-aligned}"
source slurm/env.sh

python scripts/compile_sweep.py --arch "$ARCH" --variant "$VARIANT" \
    --workers "${SLURM_CPUS_PER_TASK:-1}" --save-ttgir
