# Timing smoke test (phase 1a)

Job 140053 on euler03, `instruction` partition. GPU: NVIDIA RTX 4000 Ada Generation (the full-size card; the earlier probe ran on euler01's RTX 4000 SFF Ada). torch 2.15.0+cu132, Triton 3.9.0. 6 configurations × 2 shapes plus cuBLAS; 14 rows, 12 points measured in 0.3 minutes.

Median time per run, L2 flushed before every run. Registers and spills as reported by the driver. Raw rows: `smoke_rtx4000ada.jsonl`.

One measurement issue: the cuBLAS row for 1024³ used only 1 warmup and 5 timed runs (all others used 10 and 50), because cuBLAS's one-time setup was counted in the run-time estimate that sets the number of repetitions. The timing code now makes one untimed call first; the pilot uses the fixed version.

## 1024 × 1024 × 1024 (aligned, pipelined)

| Config | Verifier | Result | Median ms | TFLOPS | Registers / spills |
| --- | --- | --- | --- | --- | --- |
| cuBLAS (5 timed runs, see above) | | correct | 0.0512 | 41.9 | |
| m64_n128_k64_w4_s4_g8 | accept | correct | 0.0451 | 47.6 | 168 / 0 |
| m128_n128_k64_w4_s3_g8 | accept | correct | 0.0492 | 43.6 | 255 / 0 |
| m64_n64_k32_w4_s2_g1 | accept | correct | 0.0659 | 32.6 | 96 / 2 |
| m16_n32_k32_w2_s2_g1 | accept | correct | 0.1341 | 16.0 | 56 / 0 |
| m256_n128_k32_w4_s2_g1 | reject (R3) | correct | 0.2908 | 7.4 | 255 / 312 |
| m128_n256_k64_w8_s4_g8 | reject (R1) | launch refused (shared memory) | | | |

## 999 × 999 × 999 (non-aligned, unpipelined)

| Config | Verifier | Result | Median ms | TFLOPS | Registers / spills |
| --- | --- | --- | --- | --- | --- |
| cuBLAS | | correct | 0.0768 | 26.0 | |
| m64_n128_k64_w4_s4_g8 | accept | correct | 0.0815 | 24.5 | 245 / 0 |
| m64_n64_k32_w4_s2_g1 | accept | correct | 0.0973 | 20.5 | 163 / 0 |
| m128_n256_k64_w8_s4_g8 | accept | correct | 0.1352 | 14.7 | 255 / 70 |
| m16_n32_k32_w2_s2_g1 | accept | correct | 0.1812 | 11.0 | 113 / 0 |
| m128_n128_k64_w4_s3_g8 | accept | correct | 0.2124 | 9.4 | 255 / 90 |
| m256_n128_k32_w4_s2_g1 | reject (R3) | correct | 1.5565 | 1.3 | 40 / 1008 |

## What it shows

- All 13 launches were correct; the one refused launch was the one the verifier rejected for shared memory (R1).
- The same configuration (m128_n256_k64, 4 stages) is refused on the aligned shape but runs on the odd shape, as R1 predicts: unpipelined kernels need less shared memory.
- The configuration R3 rejects (accumulator needs 256 registers per thread) runs correctly but spills heavily and is the slowest by far: 6.4× slower than the best on 1024³ and 19× on 999³.
- On 1024³ the best Triton configuration is 1.14× faster than cuBLAS; on 999³ cuBLAS is 1.06× faster than the best of these six.
- Across just six configurations, times on one shape differ by up to 6.4× (aligned) and 19× (odd).
