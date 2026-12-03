# Sourced by every cfss job script: activate the conda env and set Triton paths.
# Assumes the env was created once with scripts/setup_env.sh.
module load conda/miniforge
bootstrap-conda >/dev/null 2>&1 || true
eval "$(conda shell.bash hook)"
conda activate cfss

cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_CACHE_DIR="/tmp/$USER/triton-${SLURM_JOB_ID:-local}"
export TRITON_DEFAULT_FP_FUSION=1
mkdir -p "$TRITON_CACHE_DIR" logs

echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  $(date -Is)"
nvidia-smi -L 2>/dev/null || echo "no GPU in this job"
