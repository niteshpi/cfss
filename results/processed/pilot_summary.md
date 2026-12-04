# Sweep summary

- Points: 25920 over 18 shapes and 1440 configs
- Launched: 20304; refused: 5616; incorrect: 0

## Verifier validity rules (R1, R2, R4) against launches

| | Launch refused | Launched |
| --- | --- | --- |
| Rejected | 5616 | 0 (false reject) |
| Accepted | 0 (miss) | 20304 |

False-reject rate 0.00%; catch rate 100.00%.

## Verifier and the best config per shape

- Shapes where the fastest config is rejected by the verifier: 0 of 18
- Rejected configs within 3% of the best: 0 (by rule: none)
- Worst slowdown from searching only verifier-accepted configs: 1.000x

- Rejected configs that still launch (2416, mostly R3: they spill) are 2.13x to 10.7x (median) slower than the best for their shape.

## Tuning headroom

| Shape | Launched configs | Median config / best | Worst config / best |
| --- | --- | --- | --- |
| dec_m16_n4096_k4096 | 1092 | 1.01x | 19.7x |
| dec_m32_n14336_k4096 | 1092 | 1.03x | 15.8x |
| llm_m128_n4096_k14336 | 1092 | 1.44x | 21.9x |
| llm_m2048_n14336_k4096 | 1092 | 4.07x | 52.9x |
| llm_m512_n4096_k4096 | 1092 | 2.28x | 14.9x |
| na_1 | 1416 | 2.94x | 177.9x |
| na_5 | 1416 | 3.52x | 207.6x |
| rand_00 | 1092 | 2.33x | 19.0x |
| rand_09 | 1092 | 2.28x | 37.3x |
| rand_10 | 1092 | 2.52x | 28.6x |
| rand_15 | 1092 | 2.39x | 41.1x |
| rand_18 | 1092 | 2.15x | 28.6x |
| rand_20 | 1092 | 2.53x | 49.0x |
| rand_23 | 1092 | 2.29x | 40.1x |
| rand_25 | 1092 | 2.48x | 46.2x |
| rand_36 | 1092 | 2.40x | 42.3x |
| sq_1024 | 1092 | 2.06x | 21.8x |
| sq_4096 | 1092 | 2.58x | 49.4x |

Best single config for all shapes: m128_n128_k32_w4_s4_g8 (1.071x slower than per-shape tuning on geometric mean, 1.47x on its worst shape; 1092 configs run on every shape).

## Best Triton config vs cuBLAS

| Shape | Split | Best config | Best ms | cuBLAS ms | Triton / cuBLAS speed |
| --- | --- | --- | --- | --- | --- |
| dec_m16_n4096_k4096 | test | m16_n64_k64_w4_s2_g1 | 0.144 | 0.146 | 1.01x |
| dec_m32_n14336_k4096 | test | m16_n256_k32_w2_s2_g1 | 0.438 | 0.443 | 1.01x |
| llm_m128_n4096_k14336 | train | m64_n64_k64_w2_s2_g1 | 0.450 | 0.459 | 1.02x |
| llm_m2048_n14336_k4096 | train | m256_n128_k32_w8_s4_g8 | 2.844 | 3.167 | 1.11x |
| llm_m512_n4096_k4096 | train | m128_n128_k32_w4_s4_g8 | 0.240 | 0.266 | 1.11x |
| na_1 | test | m64_n256_k32_w4_s2_g8 | 0.198 | 0.183 | 0.93x |
| na_5 | test | m64_n256_k32_w4_s4_g8 | 1.013 | 0.841 | 0.83x |
| rand_00 | train | m128_n128_k32_w4_s3_g1 | 0.382 | 0.427 | 1.12x |
| rand_09 | train | m128_n128_k32_w4_s3_g1 | 0.069 | 0.083 | 1.21x |
| rand_10 | train | m128_n128_k32_w4_s3_g1 | 0.132 | 0.153 | 1.16x |
| rand_15 | train | m128_n128_k32_w4_s4_g1 | 0.604 | 0.645 | 1.07x |
| rand_18 | val | m128_n128_k32_w4_s4_g1 | 0.768 | 0.792 | 1.03x |
| rand_20 | val | m256_n128_k32_w8_s5_g1 | 0.718 | 0.813 | 1.13x |
| rand_23 | calibration | m128_n128_k32_w4_s3_g1 | 0.171 | 0.192 | 1.12x |
| rand_25 | calibration | m128_n256_k32_w8_s5_g1 | 1.152 | 1.256 | 1.09x |
| rand_36 | calibration | m128_n256_k32_w8_s4_g8 | 0.427 | 0.467 | 1.09x |
| sq_1024 | train | m64_n128_k32_w4_s3_g8 | 0.037 | 0.051 | 1.38x |
| sq_4096 | train | m128_n256_k32_w8_s3_g1 | 1.587 | 1.746 | 1.10x |

## Noise (repeated measurements of the same point)

| Shape | Config | Repeats | Mean ms | CV | Range |
| --- | --- | --- | --- | --- | --- |
| llm_m512_n4096_k4096 | m128_n128_k64_w4_s3_g8 | 30 | 0.247 | 0.00% | 0.00% |
| llm_m512_n4096_k4096 | m128_n64_k64_w4_s3_g8 | 30 | 0.281 | 0.18% | 0.73% |
| llm_m512_n4096_k4096 | m32_n64_k32_w2_s3_g1 | 30 | 0.523 | 0.22% | 0.81% |
| llm_m512_n4096_k4096 | m64_n128_k64_w4_s4_g8 | 30 | 0.297 | 0.12% | 0.34% |
| llm_m512_n4096_k4096 | m64_n64_k32_w4_s2_g1 | 30 | 0.396 | 0.14% | 0.42% |
| na_0 | m128_n128_k64_w4_s3_g8 | 30 | 0.204 | 0.14% | 0.50% |
| na_0 | m128_n64_k64_w4_s3_g8 | 30 | 2.342 | 0.02% | 0.09% |
| na_0 | m32_n64_k32_w2_s3_g1 | 30 | 0.100 | 0.25% | 0.99% |
| na_0 | m64_n128_k64_w4_s4_g8 | 30 | 0.078 | 0.20% | 1.11% |
| na_0 | m64_n64_k32_w4_s2_g1 | 30 | 0.094 | 0.12% | 0.63% |
| sq_1024 | m128_n128_k64_w4_s3_g8 | 30 | 0.048 | 1.52% | 5.06% |
| sq_1024 | m128_n64_k64_w4_s3_g8 | 30 | 0.046 | 0.00% | 0.00% |
| sq_1024 | m32_n64_k32_w2_s3_g1 | 30 | 0.069 | 0.53% | 1.49% |
| sq_1024 | m64_n128_k64_w4_s4_g8 | 30 | 0.043 | 0.00% | 0.00% |
| sq_1024 | m64_n64_k32_w4_s2_g1 | 30 | 0.065 | 0.00% | 0.02% |

Median CV 0.14%; worst range 5.06%.

## Same points on a second GPU

['NVIDIA RTX 4000 SFF Ada Generation'] against ['NVIDIA RTX 4000 Ada Generation']: 9000 points over 18 shapes.

- Time on the second GPU / time on the first: median 1.26x (p10 1.14x, p90 1.37x)
- Per-shape Spearman rank correlation of configs: median 0.997, minimum 0.941
- Same fastest config on both GPUs: 10 of 18 shapes
- Using the second GPU's best config on the first: median slowdown 1.000x, worst 1.028x
