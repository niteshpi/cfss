# Offline compile summary

All 1,440 configs compiled on CPU per shape variant (`scripts/compile_sweep.py`). Shared memory from Triton's metadata; registers and spills from the ptxas log.

## Compile stages (median seconds per config)

| Variant | Configs | Errors | frontend | ttir | ttgir | llir | ptx | cubin | Up to TTGIR | Full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aligned | 1440 | 0 | 0.014 | 0.005 | 0.135 | 0.469 | 0.048 | 0.154 | 0.159 | 0.844 |
| m0_n0_k0 | 1440 | 0 | 0.014 | 0.005 | 0.073 | 0.346 | 0.103 | 0.208 | 0.096 | 0.770 |
| m0_n1_k1 | 1440 | 0 | 0.013 | 0.005 | 0.119 | 0.399 | 0.044 | 0.145 | 0.141 | 0.736 |

## Verifier R1 (shared memory) against the compiler

Over limit = configs whose compiled shared memory exceeds the GPU's per-block limit.

| Variant | Estimate exact | GPU | Over limit | False rejects | Misses |
| --- | --- | --- | --- | --- | --- |
| aligned | 1424 / 1440 | rtx4000ada | 348 | 0 | 0 |
| aligned | 1424 / 1440 | a100 | 162 | 0 | 0 |
| aligned | 1424 / 1440 | h100 | 96 | 0 | 0 |
| aligned | 1424 / 1440 | rtxa4500 | 348 | 0 | 0 |
| aligned | 1424 / 1440 | rtx3060 | 348 | 0 | 0 |
| m0_n0_k0 | 1312 / 1440 | rtx4000ada | 24 | 0 | 0 |
| m0_n0_k0 | 1312 / 1440 | a100 | 0 | 0 | 0 |
| m0_n0_k0 | 1312 / 1440 | h100 | 0 | 0 | 0 |
| m0_n0_k0 | 1312 / 1440 | rtxa4500 | 24 | 0 | 0 |
| m0_n0_k0 | 1312 / 1440 | rtx3060 | 24 | 0 | 0 |
| m0_n1_k1 | 1424 / 1440 | rtx4000ada | 348 | 0 | 0 |
| m0_n1_k1 | 1424 / 1440 | a100 | 162 | 0 | 0 |
| m0_n1_k1 | 1424 / 1440 | h100 | 96 | 0 | 0 |
| m0_n1_k1 | 1424 / 1440 | rtxa4500 | 348 | 0 | 0 |
| m0_n1_k1 | 1424 / 1440 | rtx3060 | 348 | 0 | 0 |

## Verifier R3 (accumulator registers) against spills

| Variant | Configs that spill | R3 rejects | Of those, spill | Spilling configs caught |
| --- | --- | --- | --- | --- |
| aligned | 392 | 240 | 240 | 240 of 392 |
| m0_n0_k0 | 800 | 240 | 240 | 240 of 800 |
| m0_n1_k1 | 390 | 240 | 240 | 240 of 390 |
