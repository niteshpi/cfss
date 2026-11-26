# mlir

- `verify.py`: static verifier (cascade stage 0). Named rules R1 shared memory, R2 threads, R3 accumulator registers, R4 dot tile size (errors) and R5 tile oversize (warning), with per-GPU limits. Each rule is scored for false rejects and misses against real compile and launch outcomes.
- `emit.py`: write and read the schedule as MLIR text.
- `sched_dialect.py`: the `sched.gemm_schedule` op in xDSL.
