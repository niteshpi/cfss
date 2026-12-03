# Plan and status

Work is organized in phases and subphases. Status: `[x]` done, `[ ]` to do.

## Phase 1: compiler-feedback-guided schedule search

### 1a: setup

Gate: a correct, timed GEMM on Euler, and the partial-compile (TTGIR) check.

- [x] Schedule space, 78-shape set and measurement protocol (`configs/`)
- [x] Config and shape loaders with checks (`src/space.py`, `src/shapes.py`)
- [x] Triton GEMM kernel with all knobs exposed (`kernels/matmul.py`)
- [x] Stage-by-stage offline compiler and compile sweep (`src/compile.py`, `scripts/compile_sweep.py`)
- [x] TTGIR check on CPU: stopping after TTGIR works (about 0.15 s vs 0.8 s for a full compile)
- [x] Verifier rules R1–R5 (`mlir/verify.py`)
- [x] Euler setup, GPU probe and Slurm scripts (`scripts/`, `slurm/`)
- [x] Euler GPU inventory; A100 chosen (`ENV.md`)
- [ ] Access to the `research` partition and A100 nodes confirmed
- [ ] Conda environment on Euler; torch and Triton versions recorded in `ENV.md`
- [ ] GPU probe on an A100: correctness, offline-vs-GPU compile match, launch check (`slurm/probe.sbatch`)
- [ ] Compile sweep re-run with Euler's Triton version, for the aligned, non-aligned and decode variants
- [ ] Measurement of one (shape, config) point: correctness, timing, L2 flush (`src/measure.py`)
- [ ] Resumable measurement sweep (`src/sweep.py`, `slurm/sweep.sbatch`)
- [ ] First batch job (3 shapes × 20 configs); full-sweep GPU-hours estimated

### 1b: verifier and dataset

Gate: verifier scored against real launches, full dataset measured, benchmark frozen.

- [ ] Verifier audit against GPU launches (false rejects and misses per rule)
- [ ] Noise study: run-to-run timing variance (`slurm/noise.sbatch`)
- [ ] Full sweep: 112,320 (shape, config) points on the A100
- [ ] Schedules emitted as MLIR text (`mlir/emit.py`); optional xDSL dialect
- [ ] Benchmark frozen (`report/methodology.md` v1)

### 1c: models and search

Gate: models, search and (if adopted) the cascade done; methodology frozen.

- [ ] Feature sets A, A+ and B (`src/ttgir.py`, `src/features.py`)
- [ ] Cost models trained on train shapes, tuned on validation shapes (`src/models.py`)
- [ ] Baselines: cuBLAS, tutorial list, best fixed config, Triton's built-in pruning, tritonBLAS-style pick
- [ ] Certified cascade, if adopted: conformal cut thresholds on the 20 calibration shapes (`src/conformal.py`, `src/cascade.py`)
- [ ] Replay search over 10 seeds with bootstrap CIs (`src/search.py`, `src/stats.py`)
- [ ] Methodology frozen

### 1d: experiments and report

- [ ] Experiments E1–E7 (and C1–C3 for the cascade)
- [ ] Report as an 8-page paper, and the talk

## Phase 2: agents in the loop

- [ ] 2a: novelty check, replay oracle and agent tools (`src/agent/`)
- [ ] 2b: agents use the verifier and cost model as tools (levels 1–2)
- [ ] 2c: agents propose verifier rules, features and stage filters, scored against the measured table (level 3)

## Risks

| Risk | Why it matters | What we do |
| --- | --- | --- |
| No access to A100 nodes on `research` | All measurements are planned on the A100 | Check with `scripts/probe_gpu.sh`; fall back to the RTX A4500 |
| Euler's Triton differs from the 3.9 used so far | Compile results and verifier calibration may shift | Re-run the compile sweep on Euler before the freeze |
| Full sweep takes too long | 112,320 points, about 1.6x the original plan | Estimate from the first batch job; trim calibration shapes or the space before the freeze |
| Stopping Triton after TTGIR breaks in a new version | Cascade stage 1 needs it | Already works on CPU; fall back to a two-level cascade |
| Too few calibration shapes for the guarantee | Each shape is one calibration point | Keep all 20 through the freeze |
| Cascade savings only in cold starts | Compile features do not depend on the shape | State the cold-start scenario in the methodology |
| Tolerance-based correctness can hide bugs | 1e-2 tolerance on fp32 reference | Varied inputs; stated as a limitation |
