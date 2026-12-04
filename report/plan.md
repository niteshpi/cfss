# Plan and status

Work is organized in phases and subphases. Status: `[x]` done, `[ ]` to do.

## Phase 1: compiler-feedback-guided schedule search

### 1a: setup (done)

Delivers: the tools to compile, verify and measure one GEMM, proven on the GPU.

Gate: a correct, timed GEMM on Euler, and the partial-compile (TTGIR) check.

- [x] Schedule space, 78-shape set and measurement protocol (`configs/`)
- [x] Config and shape loaders with checks (`src/space.py`, `src/shapes.py`)
- [x] Triton GEMM kernel with all knobs exposed (`kernels/matmul.py`)
- [x] Stage-by-stage offline compiler and compile sweep (`src/compile.py`, `scripts/compile_sweep.py`)
- [x] TTGIR check on CPU: stopping after TTGIR works (about 0.15 s vs 0.8 s for a full compile)
- [x] Verifier rules R1–R5 (`mlir/verify.py`)
- [x] Euler setup, GPU probe and Slurm scripts (`scripts/`, `slurm/`)
- [x] Euler GPU inventory; main GPU: RTX 4000 Ada, sm_89 (`ENV.md`)
- [x] Conda environment on Euler: torch 2.15.0+cu132, Triton 3.9.0 (`ENV.md`)
- [x] GPU probe on the RTX 4000 Ada: all launched configs correct, offline compile matches the GPU exactly, verifier verdicts match launches
- [ ] Slurm account for the `research` partition (none yet; short jobs run on `instruction`)
- [x] Compile sweep for sm_89, aligned: 1,440 configs, verifier rejects 472 with no false rejects or misses
- [x] Compile sweep for sm_89, non-aligned and decode variants: no compile errors; verifier R1 has no false rejects or misses at any GPU's limit, and every R3 rejection spills (`results/processed/compile_sm89_summary.md`)
- [x] Measurement of one (shape, config) point: correctness, timing, L2 flush (`src/measure.py`)
- [x] Resumable measurement sweep, split into parallel jobs (`src/sweep.py`, `slurm/sweep.sbatch`)
- [x] Timing smoke test on Euler (6 configs × 2 shapes): all launches correct, R1's refusal confirmed, best Triton config 1.14× faster than cuBLAS on 1024³ (`results/processed/smoke_rtx4000ada.md`)
- [x] Main GPU pinned to one card: full-size RTX 4000 Ada on euler03/euler04 (the same Slurm name also covers a 70 W SFF card)

### 1b: verifier and dataset (pilot done; full sweep pending)

Delivers: the measured dataset and the verifier's accuracy on real launches, using 1a's tools (the pilot sweep runs on 1a's code but is 1b's output).

Gate: verifier scored against real launches, full dataset measured, benchmark frozen.

- [x] Analysis script: verifier audit, correctness, best vs cuBLAS, noise (`scripts/analyze_sweep.py`)
- [x] Pilot sweep: 18 shapes × 1,440 configs (25,920 points), all on the full-size RTX 4000 Ada
- [x] Verifier audit against GPU launches, on the pilot: no false rejects, no misses; never rejects the best config (`results/processed/pilot_summary.md`)
- [x] Noise study: median CV 0.14% over 30 repeats
- [x] GPU-model check at job start (`--require-device`), since one Slurm name covers two cards
- [ ] Full sweep: 112,320 (shape, config) points on the RTX 4000 Ada (needs a Slurm account)
- [x] Schedules emitted as MLIR text, parsed by xDSL (`mlir/emit.py`)
- [ ] Optional: typed xDSL dialect (`mlir/sched_dialect.py`)
- [x] Methodology draft, including how verifier accuracy is scored (`report/methodology.md`)
- [ ] Benchmark frozen (methodology v1 final)

### 1c: models and search

Delivers: feature sets, cost models and search methods (and the cascade, if adopted), evaluated on 1b's data.

Gate: models, search and (if adopted) the cascade done; methodology frozen.

- [ ] Feature sets A, A+ and B (`src/ttgir.py`, `src/features.py`)
- [ ] Cost models trained on train shapes, tuned on validation shapes (`src/models.py`)
- [ ] Baselines: cuBLAS, tutorial list, best fixed config, Triton's built-in pruning, tritonBLAS-style pick
- [ ] Certified cascade, if adopted: conformal cut thresholds on the 20 calibration shapes (`src/conformal.py`, `src/cascade.py`)
- [ ] Replay search over 10 seeds with bootstrap CIs (`src/search.py`, `src/stats.py`)
- [ ] Methodology frozen

### 1d: experiments and report

Delivers: the final experiments and the paper and talk.

- [ ] Experiments E1–E7 (and C1–C3 for the cascade)
- [ ] Report as an 8-page paper, and the talk

## Phase 2: agents in the loop

Delivers: agents that use, then improve, the verifier and cost model, scored against the measured table (no new GPU time).

- [ ] 2a: novelty check, replay oracle and agent tools (`src/agent/`)
- [ ] 2b: agents use the verifier and cost model as tools (levels 1–2)
- [ ] 2c: agents propose verifier rules, features and stage filters, scored against the measured table (level 3)

## Risks

Status labels: `open`, `watching`, `mitigated`, `closed` (left blank until reviewed).

| Risk | Why it matters | Mitigation | Status |
| --- | --- | --- | --- |
| No Slurm account, so `research` jobs barely start | The full sweep needs many GPU-hours | Ask to be added to the group's account; meanwhile short jobs on `instruction` (same GPU model) |  |
| Small 70 W GPU lowers clocks under load | Timing noise | Noise study in 1b; record clocks in the first batch job |  |
| Triton changes version | Compile results and verifier calibration may shift | Euler has Triton 3.9.0, the version used so far; pin it until the freeze |  |
| Full sweep takes too long | 112,320 points, about 1.6x the original plan | Estimate from the first batch job; trim calibration shapes or the space before the freeze |  |
| Stopping Triton after TTGIR breaks in a new version | Cascade stage 1 needs it | Already works on CPU; fall back to a two-level cascade |  |
| Too few calibration shapes for the guarantee | Each shape is one calibration point | Keep all 20 through the freeze |  |
| Cascade savings only in cold starts | Compile features do not depend on the shape | State the cold-start scenario in the methodology |  |
| Tolerance-based correctness can hide bugs | 1e-2 tolerance on fp32 reference | Varied inputs; stated as a limitation |  |
