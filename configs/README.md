# configs

- `space.yaml`: schedule parameters (BLOCK_M/N/K, num_warps, num_stages, GROUP_M), 1,440 configs.
- `shapes.yaml`: the 78 GEMM shapes with family and split (36 train / 4 val / 20 calibration / 6 recalibration / 12 test).
- `measure.yaml`: measurement protocol (dtype, correctness tolerance, warmup, reps, L2 flush, compile stages).

All three are frozen at the end of phase 1b and not changed afterwards.
