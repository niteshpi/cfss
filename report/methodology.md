# Methodology (v1 draft)

Status: draft. Frozen at the end of phase 1b, once the full sweep is measured. Until then, changes are recorded here with the reason.

## Hardware and software

- **GPU:** NVIDIA RTX 4000 Ada Generation, the full-size card (sm_89, 48 SMs, 20 GiB), on Euler nodes euler03 and euler04. One GPU model for all core experiments: the same Slurm name also covers the 70 W RTX 4000 SFF Ada, so jobs exclude the nodes that have it, and the sweep refuses to mix GPU models in one results file.
- **Software:** driver 580.159.04, torch 2.15.0+cu132, Triton 3.9.0. Offline compiles use the same Triton version.

## Schedule space and shapes

- 1,440 configurations: BLOCK_M {16, 32, 64, 128, 256} × BLOCK_N {32, 64, 128, 256} × BLOCK_K {32, 64, 128} × num_warps {2, 4, 8} × num_stages {2, 3, 4, 5} × GROUP_M {1, 8} (`configs/space.yaml`).
- 78 GEMM shapes with fixed splits: 36 train, 4 validation, 20 calibration, 6 recalibration, 12 test (`configs/shapes.yaml`). Test shapes come only from two held-out families (non-aligned, skinny decode).
- Pilot dataset: 18 of the 78 shapes covering every split (`configs/sets.yaml`).

## Rules on data use

- Models and search settings are trained on train shapes and tuned on validation shapes only.
- Calibration shapes are used only to set the certified cascade's thresholds.
- Recalibration shapes are used only for the per-family recalibration experiment (C2).
- Test shapes are never used for training, tuning or calibration.
- Only measured speedups are reported, never predicted ones.

## Measuring one point

A point is one (shape, configuration) pair (`src/measure.py`, `configs/measure.yaml`).

1. **Verifier verdict** is logged, and the configuration is launched anyway.
2. **Launch.** A launch Triton refuses (for example, shared memory over the limit) is recorded as a result, not an error.
3. **Correctness.** FP16 inputs drawn from a standard normal with a fixed seed; the FP16 output is compared with `torch.matmul` on FP32 copies (TF32 off), `atol = rtol = 1e-2`.
4. **Timing.** CUDA events around each run, with a 256 MB buffer zeroed before every run to flush the L2 cache (outside the timed region). Up to 10 warmup and 50 timed runs, at least 5 timed, within a budget of about 25 ms warmup and 150 ms timed per point. Stored: median, p10 and p90.
5. **Baseline.** cuBLAS (`torch.matmul` on the same FP16 inputs), timed the same way, once per shape.

Change from the original plan: the fixed "10 warmup + 50 timed runs" became count- and time-capped, so slow configurations (for example, ones that spill) cannot use up a job. Fast kernels still get the full 50 runs.

## Compiler feedback

Collected offline on CPU for every configuration and shape variant (`src/compile.py`): per-stage compile time (TTIR, TTGIR, LLVM IR, PTX, cubin), shared memory from Triton's metadata, registers and spills from the ptxas log. A GPU probe confirmed that the offline values equal those of Triton's own compile on the GPU.

## Verifier accuracy (H4)

The verifier's rules play two roles, so they are scored two ways:

- **Validity** (R1 shared memory, R2 threads, R4 dot tile size). Ground truth is the launch. A *false reject* is a configuration rejected by a validity rule that launches and runs correctly. A *miss* is a configuration accepted by the validity rules that fails to launch or gives a wrong result. H4 targets: false-reject rate under 2%, catch rate at least 80%.
- **Performance** (R3 accumulator registers, and all rules together). A configuration can launch and still be a poor choice. The cost of a rejection is judged by the search: the verifier *loses the winner* on a shape if its fastest correct configuration is rejected, and the report gives how many rejected configurations are within 3% of the best, and the slowdown from searching only accepted configurations.

## Noise

The same points are measured 30 times each (`slurm/noise.sbatch`). The coefficient of variation of the median sets the smallest difference treated as real when comparing configurations or methods. Pilot: median CV 0.14% over 15 points; the largest spread (5%) is on the smallest shape (about 40 µs per run), where the CUDA-event timer's resolution (about 0.5 µs) is about 1% of a run. Differences under 1% are treated as ties; on shapes with runs under 100 µs, under 2%.

## Open items before the freeze

- The full 78-shape sweep (needs a Slurm account on `research`).
- Whether the GPU lowers its clocks under sustained load (recorded by the noise study).
- The certified cascade's guarantee target, pending the advisor.
