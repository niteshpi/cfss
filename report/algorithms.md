# Algorithms

How each part of the system works: what it computes, the formulas, and how it was checked. Parts marked *planned* are designed but not yet built.

Notation: a configuration (schedule) is BM, BN, BK (tile sizes), W (num_warps), S (num_stages) and G (GROUP_M). A shape is M, N, K for C[M,N] = A[M,K] · B[K,N] with FP16 inputs (2 bytes per element).

## 1. Shape variant (`src/shapes.py`)

Triton specializes integer arguments on whether they are divisible by 16. With row-major inputs, the row strides of A and B are K and N.

- **Variant:** which of M, N, K are divisible by 16, written `aligned` or `m{0|1}_n{0|1}_k{0|1}`.
- **Pipelined** if N and K are both divisible by 16: loads can use async copies, so Triton software-pipelines the main loop. Otherwise the kernel is unpipelined.
- Shapes with different variants compile to different kernels, so compiler feedback is collected per (configuration, variant).

## 2. Stage-by-stage compile (`src/compile.py`)

1. Build the kernel source with the same specialization Triton's JIT applies at launch: pointers 16-byte aligned, integers divisible by 16 marked as such, unit inner strides as constants.
2. Run Triton's compile stages one at a time: TTIR → TTGIR → LLVM IR → PTX → cubin, timing each. Stopping after any stage is allowed (the cascade's stage 1 stops after TTGIR).
3. Read the feedback: shared memory from Triton's metadata; registers and spill bytes from the ptxas log of the cubin stage.

Checked: on the GPU, these values equal those of Triton's own compile for every configuration tried.

## 3. Verifier (`mlir/verify.py`)

Five rules, each using only the configuration, the GPU's limits and optionally the shape. No compile; microseconds per configuration.

| Rule | Computes | Verdict |
| --- | --- | --- |
| R1 shared memory | Pipelined: (S − 1) · (BM·BK + BK·BN) · 2 bytes. Unpipelined: (BM·BK + BK·BN) · 2 bytes | Reject if above the GPU's per-block limit (101,376 B on the RTX 4000 Ada) |
| R2 threads | 32 · W | Reject if above 1,024 |
| R3 accumulator registers | BM · BN / (32 · W) FP32 values per thread | Reject if above 128; warning if above 64 |
| R4 dot tile | min(BM, BN, BK) | Reject if below 16 |
| R5 oversize | each tile dimension against the problem dimension rounded up to 16 | Warning if the tile is at least twice as large |

**Verdict:** a configuration is rejected if any rule gives an error; warnings are recorded only.

**Calibration** (all 1,440 configurations compiled for sm_89, Triton 3.9):

- R1 is exact for 1,424 of 1,440 aligned and 1,312 of 1,440 non-aligned configurations; the others also allocate an epilogue buffer, but none is near a limit, so R1 has no false rejects and no misses.
- R3: all 240 configurations above 128 registers per thread spill; at 128, 128 of 216 spill (hence a warning).
- On the RTX 4000 Ada the verifier rejects 472 of 1,440 aligned configurations.

## 4. Measuring one point (`src/measure.py`)

A point is one (shape, configuration) pair.

1. **Verdict.** Record the verifier's verdict; launch anyway.
2. **Launch.** A refused launch (for example, shared memory over the limit) is recorded as a result.
3. **Correctness.** Inputs ~ N(0, 1) with a fixed seed. Pass if every element satisfies |C − C_ref| ≤ atol + rtol · |C_ref|, with C_ref = A · B computed in FP32 (TF32 off) and atol = rtol = 0.01.
4. **Timing.** One run with CUDA events gives an estimate t (ms). Then:
    - warmup runs = clamp(⌈25 / t⌉, 1, 10)
    - timed runs = clamp(⌈150 / t⌉, 5, 50)
    - before every run, a 256 MB buffer is zeroed to flush the L2 cache; it is outside the timed region and also hides Python launch overhead.
    - stored: p10, median and p90 of the timed runs (linear interpolation), and throughput = 2·M·N·K / median.
5. **Baseline.** cuBLAS (`torch.matmul`) on the same inputs, timed the same way, once per shape.

## 5. Sweep (`src/sweep.py`)

- **Sharding:** shard i of n takes every n-th configuration (configurations i, i + n, i + 2n, …), so shards are equal in size and disjoint. Each shard measures its configurations on every chosen shape, configurations in the outer loop, so each (configuration, variant) compiles once per job.
- **Resume:** each row is appended to a JSONL file as soon as it is measured. On restart, rows already present (key: shape, configuration, repeat) are skipped; a line cut off by preemption is measured again.
- **Inputs:** created once per shape and reused across configurations.

## 6. MLIR form (`mlir/emit.py`)

Each configuration becomes one generic-form op, so any MLIR tool can parse it without a registered dialect:

```
"sched.gemm_schedule"() {block_m = 128 : i64, block_n = 64 : i64, block_k = 32 : i64,
    num_warps = 4 : i64, num_stages = 3 : i64, group_m = 8 : i64, target = "sm_89"} : () -> ()
```

All 1,440 configurations round-trip, and xDSL parses the module. *Planned:* a typed xDSL op with the verifier rules attached as op verification.

## 7. Scoring the verifier (`scripts/analyze_sweep.py`)

- **Validity** (R1, R2, R4) against launches:
    - false-reject rate = rejected but launched and correct / all launched
    - catch rate = rejected and failed / all failed
- **Performance** (all rules): per shape, find the fastest correct configuration. Report whether the verifier rejects it, how many rejected configurations are within 3% of it, and the slowdown of the best accepted configuration relative to the overall best.
- **Noise:** for points measured repeatedly, the coefficient of variation of the median and the range (max − min) / mean.

## 8. Planned for phase 1c

- **Features:**
    - A: the six knobs, plus analytic terms (tile counts, arithmetic intensity, wave quantization: tiles / SMs, padding waste).
    - A+: statically estimated hardware behavior (R1's shared-memory estimate, R3's register estimate, occupancy bound), as in the CUTLASS hardware-aware-features paper.
    - B: A plus compiler-reported values (shared memory, registers, spills, TTGIR operation counts).
- **Cost model:** gradient-boosted trees (XGBoost) trained to rank configurations within each shape (a pairwise ranking loss), on train shapes; settings chosen on validation shapes. Scored by Spearman ρ and top-k recall on held-out shapes.
- **Replay search:** with the measured table as the oracle, each method picks configurations one at a time and "measures" them by lookup. Methods: random order; verifier then random; verifier then model ranking; Triton's built-in pruning; a tritonBLAS-style analytic pick. Scored by runs needed to reach 95% of the best, and regret after k runs, over 10 seeds, with 95% bootstrap confidence intervals (resampling shapes).
- **Certified cascade (if adopted):** at each stage, a model score s(config) and a threshold τ chosen by conformal risk control on the 20 calibration shapes: the largest cut such that, on at most a fraction α of calibration shapes, every configuration within 3% of the best is cut. With n calibration shapes, the guarantee holds with probability at least 1 − α for a new shape exchangeable with them; it is tested on the held-out families, where exchangeability may fail.
