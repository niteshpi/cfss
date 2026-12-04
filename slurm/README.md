# slurm

Job scripts for Euler, following the course conventions (`Assignments/general/slurm_usage.md` in tsung-wei-huang/repo759):

- Submit with `sbatch slurm/<script>`; never run programs on the login node (installing packages and querying Slurm there is fine).
- Request only what the job uses: one GPU and one core for GPU jobs, several cores and no GPU for the CPU compile sweep.
- Output and errors go to `logs/<name>_%j.out` / `.err`.
- Measurement jobs run on the `research` partition. Until the account is added to a Slurm account, `research` jobs wait at low priority; short checks (probes, tests) run on `instruction`, which has the same RTX 4000 Ada GPUs (45-minute limit, meant for coursework, so no long sweeps there).
- Pin the GPU model with `--gres=gpu:<type>:1` (`a100`, `h100`, `rtxa4500`, `rtx4000ada`); `--constraint=ampere` alone would mix A100 and A4500.

| Script | Resources | What it does |
| --- | --- | --- |
| `env.sh` | (sourced) | Activates the `cfss` conda env, sets `TRITON_CACHE_DIR` per job and `PYTHONPATH` |
| `probe.sbatch` | 1 RTX 4000 Ada, 1 core, 20 min | Phase 1a checks: `check_env.py`, `probe_kernel.py`, GPU kernel tests |
| `compile_sweep.sbatch` | 8 cores, no GPU, 1 h | Offline compile of all 1,440 configs for one arch and variant; resumable |
| `sweep.sbatch`, `noise.sbatch` | GPU | Measurement sweep and noise study (not written yet) |

First-time setup, on the login node:

```
bash scripts/setup_env.sh          # conda env with torch 2.15 + requirements
bash scripts/probe_gpu.sh          # GPU inventory, time limits, my accounts
sbatch -p instruction --gres=gpu:1 slurm/probe.sbatch   # phase 1a GPU checks on an RTX 4000 Ada
```

Jobs on `research` can be preempted and requeued, so every long job resumes from what it already wrote.
