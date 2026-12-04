# Progress log

What was done in each phase, what changed along the way, and why. Newest entries at the bottom of each subphase. Numbers are from measurements or compiles, never predictions.

## Phase 1a: setup

### Project scope

- **Starting point:** CAKE (Ye et al., 2026) guides kernel agents with a verifier and a cost model but never measures how often the verifier is wrong, and never ablates either part.
- **Decision:** study a small, measurable version of that loop on one kernel: a Triton GEMM with six schedule knobs (1,440 configurations).

### Prior-work check changed the hypotheses

- **Found:** pruning and learned ranking of GEMM configurations already exist (Triton's own `early_config_prune` and `perf_model`; tritonBLAS, an analytic picker; the CUTLASS hardware-aware-features paper, which shows estimated hardware features beat raw configuration features).
- **Change:** H1 now compares compiler-*reported* features (B) against configuration features (A) and statically *estimated* hardware features (A+), and must still hold when compile time is counted. Triton's built-in pruning and a tritonBLAS-style pick were added as baselines.
- **Main claim moved to H4:** nobody reports how often such a verifier is wrong.

### Certified cascade proposed; shape set grown from 48 to 78

- **Idea:** use Triton's compile stages (configuration only, TTGIR, full compile, GPU run) as filters, each cut set by conformal prediction so a near-best configuration survives with a stated probability.
- **Problem found:** the guarantee is per shape, so each shape is one calibration point; 48 shapes left too few without using test shapes.
- **Change:** 20 calibration shapes added, and the two held-out families grew from 4 to 9 shapes each (3 for recalibration, 6 for test). 112,320 points in the full benchmark.
- **Caveat recorded:** compile stages see only the configuration (M, N, K are runtime arguments), so their savings are largest in cold starts.
- **Status:** pending the advisor's agreement.

### Shape choices

- Non-aligned shapes use odd sizes in every dimension, so none is divisible by 16.
- Skinny decode uses M = 8, 16, 32; recalibration takes one shape per M and per (N, K) pair.
- The 42 random shapes were drawn once with a fixed seed (2026).

### Compiling without a GPU

- **Found:** Triton compiles for any GPU target on a CPU. Shared memory comes from Triton's metadata; registers and spills come from the ptxas log. On a JIT-compiled kernel, `n_regs` and `n_spills` only exist after it loads on a GPU.
- **Problem:** the first offline compiles reported too little shared memory, because no software pipelining happened.
- **Cause:** Triton's JIT specializes arguments (divisibility by 16, unit strides as constants); without the same hints, loads cannot use async copies and are not pipelined.
- **Change:** `src/compile.py` reproduces the JIT's specialization. The GPU probe later confirmed the offline compile matches the GPU's exactly (shared memory and registers).
- **Finding:** non-aligned shapes (N or K not divisible by 16) compile to a different, unpipelined kernel; stopping after TTGIR takes about 0.14 s against about 0.8 s for a full compile.

### Verifier shared-memory rule (R1): three corrections

1. **First formula:** the larger of the pipeline buffers and the output tile. On all 1,440 aligned compiles it overestimated 74 configurations, giving 24 false rejects at the RTX A4500 limit.
2. **Second:** pipeline buffers only, (num_stages − 1) × (BM·BK + BK·BN) × 2 bytes. Exact for 1,424 of 1,440 aligned configurations; 0 false rejects and 0 misses at every GPU limit.
3. **Unpipelined case:** the GPU probe showed the estimate for non-aligned shapes was too low (1,024 B against 3,072 B for a 16×32×32 tile). A first fix (larger of input tiles and output tile) gave 48 false rejects on the non-aligned compile sweep. The final rule, one buffer of the input tiles, has 0 false rejects and 0 misses across all 1,440 non-aligned configurations.

### Verifier register rule (R3): threshold from data

- Every configuration needing more than 128 accumulator registers per thread spills (240 of 240), so it is rejected. At exactly 128, 128 of 216 spill, so it is a warning.

### Main GPU: A100 planned, RTX 4000 Ada chosen

- **Plan:** all measurements on an A100.
- **Problem:** the account has no Slurm account association, so `research` jobs run at very low priority (about 104). An A100 probe was estimated to start a week later; RTX A4500 and RTX 4000 Ada jobs had no estimated start.
- **Change:** the RTX 4000 Ada (`gpu:rtx4000ada`) became the main GPU. It is the only model on both `research` and `instruction` (where jobs start immediately), and the most numerous (48). A100 and H100 are kept for cross-GPU experiments in phase 1d.
- **Open:** a Slurm account for `research`, needed for the full sweep.

### First GPU probe

- **Problem:** the first run crashed when Triton refused a configuration needing more shared memory than the GPU allows.
- **Change:** a refused launch is now recorded as a result, next to the verifier's verdict; it is the ground truth for R1.
- **Result:** every launched configuration was correct; the verifier's verdicts matched the launches; offline compile matched the GPU exactly.

### Timing protocol

- **Original:** 10 warmup and 50 timed runs per point.
- **Problem:** slow configurations (for example, spilling ones) would take seconds per point and not fit in 40-minute jobs.
- **Change:** at most 10 warmup and 50 timed runs, at least 5 timed, within about 25 ms of warmup and 150 ms of timed runs per point. Fast kernels still get 50 runs.

### Timing smoke test: phase 1a closed

- 6 configurations × 2 shapes plus cuBLAS, in 0.3 minutes. All 13 launches correct; the one refused launch was R1's rejection. The same configuration runs on the odd shape, as R1 predicts. The configuration R3 rejects runs but is 6.4× (aligned) and 19× (odd) slower than the best. On 1024³ the best Triton configuration is 1.14× faster than cuBLAS.
- **Problem:** the cuBLAS row for 1024³ used only 5 timed runs, because cuBLAS's one-time setup was counted in the run-time estimate that sets the number of repetitions.
- **Change:** one untimed call before the estimate.

### Two cards behind one Slurm name

- **Found:** the probe ran on an RTX 4000 SFF Ada (euler01, 70 W) and the smoke test on a full-size RTX 4000 Ada (euler03). Both are `gpu:rtx4000ada` in Slurm, but their timings are not comparable.
- **Change:** the main GPU is the full-size card on euler03 and euler04; jobs on `instruction` exclude euler01 and euler02, and the sweep refuses to add rows from a different GPU model to an existing results file.

### Cards are mixed within a node

- **Found:** the first pilot run landed 4 of its 8 shards on RTX 4000 SFF Ada cards, and the noise study too, all on nodes that also have full-size cards (euler04 has both). Pinning by node is not enough.
- **Change:** every measurement job checks its GPU's name at startup and exits at once on the wrong card (`--require-device`, default the full-size RTX 4000 Ada); such jobs are resubmitted. The 4 SFF shards are kept aside as a same-configuration comparison between the two cards, not mixed into the main dataset.

### Pilot results

- 25,920 points (18 shapes × 1,440 configurations) on the full-size card, in 8 parallel jobs of about 16 minutes each. All launches correct.
- The verifier's shared-memory rule predicted every refused launch and no others (0 false rejects, 0 misses), and the verifier never rejected the fastest configuration for any shape. This is the first measured result for H4.
- The best Triton configuration beats cuBLAS on 14 of 18 shapes but loses on the 2 non-aligned ones, which compile to an unpipelined kernel.
- Noise is small (median CV 0.14%), except on the smallest shape, where the CUDA-event timer's resolution (about 0.5 µs) is about 1% of a run.
- The 4 shards that landed on the SFF card gave a cross-card comparison for free: 1.26× slower, but nearly the same ranking of configurations.

### Where results belong

- The pilot sweep runs on 1a's measurement code, but its data and analysis are 1b's output, so they go on the `phase-1b` branch; `phase-1a` is closed once its gate is met.

## Phase 1b: verifier and dataset

### Scoring the verifier (H4)

- **Problem:** R3 rejects configurations that spill; they still launch, so judging R3 against launches would count all its rejections as false rejects.
- **Change:** two scores. Validity rules (R1, R2, R4) are judged against launches (false rejects, misses). The verifier as a whole is judged by whether it rejects the fastest configuration for a shape, or any within 3% of it.

### Pilot dataset

- **Why:** without a Slurm account, only `instruction` (45-minute jobs, coursework partition) runs jobs promptly.
- **Change:** an 18-shape pilot covering every split (9 train, 2 validation, 3 calibration, 4 test) is measured first; the full 78-shape sweep follows once an account is available.

### Built

- MLIR emitter: each configuration as a `sched.gemm_schedule` op in generic form; all 1,440 round-trip and xDSL parses them.
- Sweep analysis: verifier audit, correctness, best configuration against cuBLAS, noise.
- Methodology draft.
