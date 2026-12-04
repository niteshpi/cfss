# cfss: Compiler-Feedback-Guided Schedule Search

Most GPU kernel autotuners choose a schedule (tile sizes, warps, pipeline stages) by compiling and timing many candidates and reading only the measured latency. The compiler, however, already knows a lot about each candidate before it ever runs: whether it fits in shared memory, how many registers it needs, whether it spills, and how its IR is structured.

This project tests whether that compile-time information can make schedule search cheaper and more reliable. The setting is a Triton GEMM kernel, studied with a pre-compile verifier and a learned cost model.

## Research question

If schedule search uses what the compiler reports (static resource use and IR structure), not just measured latency:

- does it find near-optimal schedules with fewer GPU runs?
- does a static pre-compile verifier cut wasted compiles without rejecting good schedules?

## Hypotheses

| ID | Hypothesis | Measured by |
| --- | --- | --- |
| H1 | Compiler-feedback features (registers, spills, shared memory, occupancy, TTGIR op counts) predict latency better than config + shape features alone | Spearman ρ, top-5 recall on held-out shapes |
| H2 | Cost-model-guided search reaches 95% of the best latency in fewer measured runs than random search | Evaluations-to-95%, regret vs. runs |
| H3 | A cost model trained on some shape families still ranks schedules well on unseen families | ρ on held-out families |
| H4 | A static verifier rejects invalid schedules before compilation with few false rejections | False-reject rate, % of compile/launch failures caught |

## Approach

1. **Schedule representation.** Each candidate is described as a `sched.gemm_schedule` op in a small MLIR dialect (built with xDSL). The schedule is kept separate from the Triton backend that executes it.
2. **Static verifier.** Named rules check each schedule before compiling: shared-memory capacity, threads per block, accumulator registers, minimum `tl.dot` tile, and oversized tiles. Every rule is scored for false accepts and false rejects against real compile/launch outcomes.
3. **Compile feedback.** For each compiled kernel the pipeline records register count, spills, shared memory and op counts from Triton's TTGIR (itself an MLIR dialect).
4. **Exhaustive measurement.** Every schedule is measured on every shape once: a correctness check against an FP32 reference, then timed runs with an L2 flush between them. This gives the true best schedule per shape.
5. **Cost models.** A random forest, an XGBoost regressor and an XGBoost ranker are trained on two feature sets: A (config + shape + analytic features) and B (A + compiler feedback).
6. **Replay search.** Random search, a hand-picked heuristic list and cost-model-guided search (static and with online refit) are compared by replaying the measured table under the same run budget, over multiple seeds.

## Benchmark

**Schedule space (1,440 configs):**

| Parameter | Values |
| --- | --- |
| BLOCK_M | 16, 32, 64, 128, 256 |
| BLOCK_N | 32, 64, 128, 256 |
| BLOCK_K | 32, 64, 128 |
| num_warps | 2, 4, 8 |
| num_stages | 2, 3, 4, 5 |
| GROUP_M | 1, 8 |

**Workloads (78 GEMM shapes, FP16 inputs, FP32 accumulation):**

| Family | Count | Split |
| --- | --- | --- |
| Square (256 to 8192) | 6 | train |
| LLM projection shapes | 12 | train |
| Random rectangular, multiples of 64 | 42 | 18 train, 4 validation, 20 calibration |
| Non-aligned rectangular (all dimensions odd) | 9 | 3 recalibration, 6 test |
| Skinny decode (M = 8, 16, 32) | 9 | 3 recalibration, 6 test |

The test set holds out two whole shape families. No model or search setting is tuned or calibrated on test shapes. Calibration and recalibration shapes serve the proposed certified cascade (conformal cut thresholds).

**Baselines:** cuBLAS (`torch.matmul`), the Triton tutorial's autotune list, and the best single fixed config.

## Experiments

| ID | Question |
| --- | --- |
| E1 | How much headroom does per-shape tuning give over fixed configs and the heuristic list? |
| E2 | Does guided search need fewer runs than random search? |
| E3 | Which cost model ranks schedules best? |
| E4 | Does the model transfer to unseen shape families? |
| E5 | Do compiler-feedback features help (set A vs set B)? |
| E6 | How accurate is the verifier, and how much compile time does it save? |
| E7 | (optional) Does the cost model transfer to a second GPU? |

Results are reported with medians and 95% bootstrap confidence intervals. Only measured speedups are credited, never predicted ones.

## Roadmap

| Phase | Focus |
| --- | --- |
| 1a | Setup: environment, kernel, measurement, offline compile and the TTGIR check |
| 1b | Verifier R1–R5, full measurement sweep, benchmark freeze |
| 1c | Features, cost models, certified cascade (proposed), replay search; methodology freeze |
| 1d | Experiments E1–E7 and C1–C3, report |
| 2a | Novelty check, replay oracle and agent tools |
| 2b | Agents use the verifier and cost model as tools (levels 1–2) |
| 2c | Agents propose new verifier rules, features and stage filters, scored against the measured table (level 3) |
| Later | Port the schedule dialect and verifier to spatial dataflow NPUs (e.g. AMD XDNA via MLIR-AIE) |

## Repository layout

| Path | Contents |
| --- | --- |
| `configs/` | Schedule space, shapes + splits, measurement protocol |
| `kernels/` | Triton GEMM kernel |
| `mlir/` | `sched` dialect, verifier rules, MLIR text emit/parse |
| `src/` | Measurement, sweep, features, cost models, search, statistics |
| `src/agent/` | Phase 2: replay oracle, agent tools, prompts, harness evolution |
| `slurm/` | Cluster batch scripts |
| `scripts/` | Environment check, GPU probe, plotting |
| `tests/` | pytest suite |
| `notebooks/` | Exploratory analysis |
| `results/` | Raw measurements (not in git), processed tables, figures |
| `literature/` | Paper reviews |
| `report/` | Progress updates, methodology, paper, slides |
| `ENV.md` | Hardware, driver and software versions, dataset checksums |

## Status

Phase 1a done: tools to compile, verify and measure the Triton GEMM, proven on the GPU. Phase 1b pilot done: 25,920 measured points (18 shapes × 1,440 configs) on the full-size RTX 4000 Ada. The verifier's shared-memory rule predicted every refused launch and no others, and the verifier never rejected the fastest config for any shape; the best Triton config beats cuBLAS on 14 of 18 shapes. Summary: `results/processed/pilot_summary.md`. Next: the full 78-shape sweep (needs a Slurm account on Euler's `research` partition), then phase 1c.

## Setup

Requirements: Python ≥ 3.11 and an NVIDIA GPU (for measuring; compiling and the verifier run on CPU).

1. PyTorch, installed from the PyTorch index that matches the local CUDA driver. Triton ships with the torch wheel and is not installed separately.
2. Remaining dependencies: `pip install -r requirements.txt`.
3. GPU, driver and package versions are recorded in `ENV.md`.

On Euler, both steps are one script, run once on the login node (use `cu128` if the driver is older than 580):

```
bash scripts/setup_env.sh cu132
```

## How to run

All commands run from the repository root. On Euler, programs run only inside Slurm jobs; the login node is for setup, submitting jobs and reading results. Every job script sources `slurm/env.sh`, which activates the environment.

**Check access and GPUs** (login node, Slurm queries only):

```
bash scripts/probe_gpu.sh
```

**Tests** (CPU; the kernel test is skipped without a GPU):

```
pytest -q tests/
```

**GPU probe:** versions, kernel correctness, offline compile vs the GPU's compile, and the verifier's shared-memory rule against real launches. Writes `results/processed/probe_<gpu>.json`.

```
sbatch -p instruction --exclude=euler01,euler02 --gres=gpu:1 slurm/probe.sbatch
```

**Offline compile sweep** (CPU only, no GPU): compiles all 1,440 configs for one GPU arch and shape variant, recording stage times, shared memory, registers and spills. Writes `results/raw/compile_sm<arch>_<variant>.jsonl`.

```
sbatch slurm/compile_sweep.sbatch 89 aligned
```

**Timing smoke test:** 6 configs × 2 shapes plus cuBLAS, a few minutes. Writes `results/raw/measure_smoke_smoke_s0of1.jsonl`.

```
sbatch -p instruction --exclude=euler01,euler02 -t 0:15:00 --gres=gpu:1 slurm/sweep.sbatch smoke 1 smoke
```

**Measurement sweep:** a job array, one shard of the configs per task, resumable (resubmit the same line to continue). For example, the 18-shape pilot in 8 shards:

```
sbatch -p instruction --exclude=euler01,euler02 -t 0:40:00 --gres=gpu:1 --array=0-7 slurm/sweep.sbatch pilot 8
```

**Noise study:** a few points measured 30 times each.

```
sbatch -p instruction --exclude=euler01,euler02 -t 0:40:00 --gres=gpu:1 slurm/noise.sbatch
```

**Summarize results** (verifier accuracy, correctness, headroom, best config vs cuBLAS, noise, and optionally the same points on a second GPU). Writes a markdown report:

```
python scripts/analyze_sweep.py results/raw/measure_pilot_all_s*of8.jsonl \
    --noise results/raw/measure_noise_noise_s0of1.jsonl \
    --compare results/raw/sff/measure_pilot_all_s*of8.jsonl \
    --out results/processed/pilot_summary.md
```

**Check a results file** (rows, duplicates, launches, correctness, GPU model; run after `source slurm/env.sh`):

```
python -m src.sweep --check results/raw/measure_smoke_smoke_s0of1.jsonl
```

Job output goes to `logs/<name>_<jobid>.out` and `.err`. The Slurm name `rtx4000ada` covers two cards, mixed even within one node, so measurement jobs check their GPU at startup and exit at once on the wrong card (`--require-device`, default the full-size RTX 4000 Ada; see `ENV.md`): resubmit such a job, for example `--array=<shard>`. `--exclude=euler01,euler02` lowers the chance of landing on the 70 W SFF card. On a local GPU, the same programs run directly, for example `python scripts/probe_kernel.py --gpu rtx3060` or `python -m src.sweep --shapes smoke --configs smoke`.

## Key references

CAKE (arXiv:2608.12629) · Ansor (OSDI 2020) · TenSet (NeurIPS 2021) · Triton (MAPL 2019) · MetaSchedule (NeurIPS 2022)
