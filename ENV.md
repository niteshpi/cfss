# ENV.md: compute environment

## Euler GPU inventory (from `sinfo`, Nov 24 2026)

Partitions with GPUs: `interactive`, `research` (all types below), `instruction` (RTX 4000 Ada only).

| GPU | Arch (sm) | Nodes | GPUs | Slurm gres | Feature tags |
| --- | --- | --- | --- | --- | --- |
| H100 | Hopper (sm_90) | euler29, euler30 | 8 (4 per node) | `gpu:h100` | `hopper,ent_gpu` |
| A100 | Ampere (sm_80) | euler17, euler19 | 8 (4 per node) | `gpu:a100` | `ampere,ent_gpu` |
| RTX A4500 | Ampere (sm_86) | euler05–08 | 32 (8 per node) | `gpu:rtxa4500` | `ampere,quadro_gpu` |
| RTX 4000 Ada | Ada (sm_89) | euler01–04, 09, 10 | 48 (8 per node) | `gpu:rtx4000ada` | `ada,quadro_gpu` |
| RTX 2080 Ti | Turing (sm_75) | euler16 | 2 | `gpu:rtx2080ti` | `turing` |

No AMD GPUs on Euler.

Pin the GPU model with the gres type, not `--constraint=ampere` (that tag covers both A100 and A4500):

```
srun -p research --gres=gpu:rtx4000ada:1 -t 01:00:00 --pty bash
```

## Choice for experiments

- **Main GPU (all phase 1 measurements):** RTX 4000 Ada Generation, the full-size card (`gpu:rtx4000ada`, sm_89, 48 SMs, 20 GiB), on nodes **euler03 and euler04** (16 GPUs). On `instruction` (euler01–04), jobs use `--exclude=euler01,euler02` because the same gres name also covers the smaller RTX 4000 SFF Ada (70 W) on euler01. Both nodes also serve `research`.
- **Per-block shared-memory limit:** 101,376 bytes (same for both cards; confirmed by Triton's launch error).
- **Cross-GPU (E7):** A100 or H100 when available, plus RTX A4500.
- **Development:** RTX 3060 laptop (sm_86).
- **Not used:** RTX 2080 Ti (sm_75, outdated for current Triton).

## Access and limits

| Partition | Time limit | Priority tier | Our access |
| --- | --- | --- | --- |
| `research` | 16 days 16 h | 200 | Jobs accepted but wait at `Priority`: the account has no Slurm account association (`sshare` is empty), so priority is about 104. A100 estimate was a week; RTX A4500 and Ada gave no estimate |
| `interactive` | 16 days 16 h | 100 | Lower tier than `research`; not useful |
| `instruction` | 45 min | — | Allocates immediately (RTX 4000 Ada). Meant for coursework: short probes and tests only |

To fix: get added to the group's Slurm account (ask Yilong, or CAE with the advisor as sponsor), then add `-A <account>` to the job scripts.

## Software (Euler, from `scripts/check_env.py`)

| Item | Version |
| --- | --- |
| NVIDIA driver | 580.159.04 (CUDA 13.0) |
| Python | 3.12.16 |
| torch | 2.15.0+cu132 (CUDA 13.2) |
| Triton | 3.9.0 |
| numpy / xdsl / xgboost / lightgbm / scikit-learn | 2.5.4 / 0.78.0 / 3.4.1 / 4.7.0 / 1.9.1 |

Installed with `bash scripts/setup_env.sh cu132`.

## First GPU probe (job 139094, RTX 4000 Ada)

- 7 of 8 probe configs launched, all correct against the fp32 reference; 15 of 15 kernel tests passed.
- Offline (CPU) compile matched the GPU's JIT compile exactly for every launched config: shared memory and register count.
- The verifier rejected 2 configs (shared memory 147,456 B and 524,288 B); Triton refused both. It accepted 7; all 7 launched.
- Compile on the compute node's CPU (euler01): stop after TTGIR 0.076 s, full compile 0.74 s.

## Two cards behind one Slurm name

The `rtx4000ada` gres covers two different cards, so timings from different nodes are not comparable. Node check (`nvidia-smi` on each `instruction` node):

| Node | Card |
| --- | --- |
| euler01 | RTX 4000 SFF Ada Generation, 70 W, 3,105 MHz max (the probe ran here) |
| euler02 | unavailable at the time (down, drained or reserved) |
| euler03 | RTX 4000 Ada Generation, full-size (the timing smoke test ran here) |
| euler04 | RTX 4000 Ada Generation, full-size |

All measurement jobs run on euler03 or euler04 (`--exclude=euler01,euler02` on `instruction`); euler09 and euler10, which are `research`-only, are not checked yet. `src/sweep.py` records the GPU name in every row and refuses to add rows from a different GPU model to an existing results file.

## Timing smoke test (job 140053)

6 configurations × 2 shapes plus cuBLAS in 0.3 minutes; all 13 launches correct, the one refusal predicted by R1. Details: `results/processed/smoke_rtx4000ada.md`.

## Offline compilation (no GPU)

Triton compiles for any target without a GPU, so compiler feedback can be collected on CPU nodes:

```
python scripts/compile_sweep.py --arch 89 --variant aligned --workers 8
```

- Shared memory comes from Triton's metadata; registers and spills from the ptxas log of the cubin stage.
- `n_regs` and `n_spills` on a JIT-compiled kernel only appear after it loads on a GPU; `scripts/probe_kernel.py` checks they match the offline numbers.
- Triton 3.9 warns unless `TRITON_DEFAULT_FP_FUSION` is set; set it to 1 (the current default) in job scripts.
- Offline compiles must use the same Triton version as the GPU runs: 3.9.0 on Euler, the same version used for the CPU sweeps.
