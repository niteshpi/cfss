# Compiler-Feedback-Guided Schedule Search

**Verifying and ranking Triton GEMM schedules before execution**

Nitesh Kumar Pipralia · UW–Madison · Project report (draft, phase 1a)

## 1. Summary

GPU autotuners pick a kernel's schedule (tile sizes, warps, pipeline depth) by compiling and timing many candidates, and they use only the measured time. The compiler, however, already knows a lot about each candidate before it runs: how much shared memory it needs, how many registers it uses, whether it spills, and what its lowered IR looks like. This project tests whether using that information makes schedule search cheaper and more reliable, on a Triton matrix-multiply (GEMM) kernel.

Two components do the work: a **static verifier** that rejects schedules that cannot work, without compiling them, and a **cost model** that ranks the rest using compiler feedback, so that only the most promising few run on the GPU. A proposed add-on, **certified cascaded autotuning**, uses Triton's own compile stages as a sequence of filters, each with a stated statistical guarantee.

## 2. Problem

For one GEMM kernel, six schedule knobs already give 1,440 configurations, and the fastest one changes with the matrix shape. Triton's autotuner compiles and times every candidate it is given, including ones that fail to launch, spill registers or are obviously slow, and it reuses nothing across shapes. Recent work (CAKE, below) shows that a verifier plus a cost model can guide kernel search, but nobody has measured how often such a verifier wrongly rejects good schedules or misses bad ones.

**Research question:** can a static verifier and a cost model built on compiler feedback find a near-best Triton GEMM schedule in far fewer GPU runs than random search, including on shape families the model never saw?

## 3. Related work

| Paper | What it does | How this project differs |
| --- | --- | --- |
| **CAKE** (Ye et al., NVIDIA/CMU, arXiv 2608.12629, 2026) | Agents write a typed schedule IR; a verifier and a calibrated cost model filter candidates before GPU runs; recurring failures become new verifier rules, merged by a human | Measures the verifier's error rates and ablates each part, which CAKE does not report |
| **Triton** (Tillet, Kung and Cox, MAPL 2019) | Tile-level language and compiler for GPU kernels | The system under study: its knobs form the search space and its compile stages provide the feedback |
| **Ansor** (Zheng et al., OSDI 2020) | Learned cost model ranks sampled tensor programs before measuring them | Same "model ranks, GPU confirms" idea; Ansor's model never sees compiler outputs |
| **Hardware-Aware Features for CUTLASS Kernel Selection** (Chandran et al., arXiv 2609.35587, 2026) | Adds statically estimated hardware behavior to config features; cuts selection regret by up to 40% on held-out shapes | Closest prior work. We compare compiler-*reported* features against such *estimated* ones (hypothesis H1) |
| **tritonBLAS** (Swann et al., AMD, arXiv 2512.04226, 2025) | Analytic model picks Triton GEMM configs with no tuning; about 95% of exhaustive search on AMD GPUs | A strong baseline: a learned model has to beat a good formula |

## 4. Approach

1. **Verifier** (`mlir/verify.py`). Five rules check a schedule against the target GPU in microseconds: R1 shared memory, R2 threads per block, R3 accumulator registers, R4 minimum dot tile, R5 tile much larger than the problem (warning). During measurement its verdict is logged but every schedule is still compiled, so its false rejects and misses can be counted.
2. **Compiler feedback** (`src/compile.py`). Each schedule is compiled one stage at a time (TTIR, TTGIR, LLVM IR, PTX, cubin), recording each stage's time, the TTGIR, shared memory, registers and spills. This runs on a CPU, without a GPU.
3. **Cost model** (phase 1c). Trained on three feature sets: A (configuration), A+ (statically estimated hardware behavior) and B (what the compiler reports).
4. **Replay search** (phase 1c). Every schedule is measured once on every shape; search strategies are then compared by replaying that table, over 10 random seeds.
5. **Proposed add-on: certified cascade** (phase 1c, pending agreement). Compile stages act as filters of increasing cost (configuration only, TTGIR, full compile, GPU run). Each cut is set by conformal prediction so that, with a chosen probability, a near-best schedule survives to the GPU.

**Hypotheses**

| ID | Claim |
| --- | --- |
| H1 | Compiler-reported features predict performance better than configuration and estimated features, even when compile time is counted |
| H2 | Guided search reaches 95% of the best latency in fewer GPU runs than random search |
| H3 | The cost model still ranks well on held-out shape families (Spearman ρ ≥ 0.7) |
| H4 | The verifier wrongly rejects under 2% of schedules and catches at least 80% of compile and launch failures |

## 5. Benchmark

- **Schedules:** BLOCK_M × BLOCK_N × BLOCK_K × num_warps × num_stages × GROUP_M = 1,440 configurations.
- **Shapes:** 78 GEMM shapes in five families: square, LLM projections, random aligned, non-aligned and skinny decode. Split into 36 train, 4 validation, 20 calibration, 6 recalibration and 12 test. Non-aligned and skinny decode are held out for testing.
- **Measurement:** FP16 inputs, FP32 accumulation, on an NVIDIA RTX 4000 SFF Ada (UW–Madison Euler cluster). Correctness against `torch.matmul` in FP32 (tolerance 1e-2); 10 warm-up and 50 timed runs with CUDA events and an L2 flush between runs.
- **Baselines:** cuBLAS, the Triton tutorial's autotune list, the best single configuration, Triton's built-in pruning, and a tritonBLAS-style analytic pick.

## 6. Progress

### Phase 1a: setup (in progress)

Built:

- Schedule space, shape set and measurement protocol (`configs/`), with loaders and checks (`src/space.py`, `src/shapes.py`).
- The Triton GEMM kernel with all knobs exposed (`kernels/matmul.py`).
- Stage-by-stage offline compiler and a sweep script over all configurations (`src/compile.py`, `scripts/compile_sweep.py`).
- The verifier, rules R1–R5 (`mlir/verify.py`).
- Euler setup, GPU probe and Slurm job scripts (`scripts/`, `slurm/`).
- Measurement of one point (verifier verdict, launch, correctness, time-capped CUDA-event timing with L2 flush) and a resumable sweep split into parallel jobs, with a cuBLAS baseline (`src/measure.py`, `src/sweep.py`). Test suite: 41 tests pass.

First results. Compiler data comes from compiling all 1,440 configurations on a CPU for the RTX 4000 Ada (sm_89) with Triton 3.9.0, the version installed on Euler. The first GPU probe on Euler confirmed it: the CPU compile matched the GPU's own compile exactly in shared memory and registers for every configuration tried.

- **The kernel is correct on the GPU.** Every configuration that launched matched the FP32 reference, and all 15 kernel tests passed.
- **Stopping after TTGIR works:** about 0.14 s against 0.84 s for a full compile (median), so the cascade's first compile stage is feasible and all compiler feedback can be collected without a GPU.
- **Alignment changes the kernel.** Triton pipelines the loads only when N and K are divisible by 16, so the non-aligned test family compiles to a different, unpipelined kernel with different shared-memory and register use.
- **The verifier rejects 472 of 1,440 configurations** on the RTX 4000 Ada, leaving 968 for the GPU, with no mistakes so far:
    - R1 (shared memory): 348 aligned configurations exceed the 101,376-byte limit; no false rejects and no misses. For non-aligned shapes (unpipelined), the estimate was corrected from the GPU probe; it then has no false rejects or misses there either. On the GPU, Triton refused to launch exactly the configurations R1 rejected.
    - R3 (registers): rejects 240 configurations, all of which really spill; it catches 240 of the 392 spilling configurations.
- **No configuration failed to compile**, so verifier misses can only come from launch limits.

Remaining in phase 1a: a timing smoke test on Euler (6 configurations × 2 shapes), which closes the phase.

### Phase 1b: verifier and dataset (in progress)

Built:

- Schedules written as MLIR text in generic form and read back; xDSL parses them (`mlir/emit.py`).
- An analysis of measured sweeps (`scripts/analyze_sweep.py`): verifier accuracy, correctness, best configuration against cuBLAS, and noise.
- A methodology draft (`report/methodology.md`), including how verifier accuracy is scored. Validity rules (shared memory, threads, tile size) are judged against launches; performance rules (registers) by whether they ever reject a near-best configuration.
- A pilot set of 18 shapes covering every split, and a noise study (5 points × 3 shapes × 30 repeats).

Running: the pilot sweep (18 shapes × 1,440 configurations) and the noise study on the RTX 4000 Ada. The full 78-shape sweep needs a Slurm account on `research`.

### Phase 1c: models and search

Feature sets A, A+ and B; cost models; the certified cascade if adopted; replay search against the baselines; freeze the methodology.

### Phase 1d: experiments and report

Experiments E1–E7 (and C1–C3 for the cascade), then this report as an 8-page paper.

## 7. Phase 2 (planned)

LLM agents in the loop, using the measured table as a replay oracle, so no new GPU time is needed. An agent proposing configurations is already covered by prior work; the new part is an agent that proposes new verifier rules and cost-model features, each scored automatically against the measured table and compared with a decision-tree rule miner.

## 8. Open questions

- Whether the certified cascade is adopted, and its guarantee target (for example, 95% confidence of keeping a schedule within 3% of the best).
- A Slurm account on Euler's `research` partition, needed for the full measurement sweep.
- Exact non-aligned shape sizes and skinny decode M values (currently 8, 16 and 32).
