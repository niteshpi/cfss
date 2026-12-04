# tritonBLAS: Triton-based Analytical Approach for GEMM Kernel Parameter Selection

Swann et al., AMD. arXiv 2512.04226, Dec 2025.

**What it does.** A deterministic analytical model that picks Triton GEMM parameters with no runtime autotuning. It models the hierarchy of tiles (device, chiplet, compute unit, SIMD, register level), cache hit rates and data placement from a small set of calibrated hardware parameters, and predicts the best blocking for each shape.

**Key numbers.** About 94.7% of exhaustive autotuning performance across 150,000 GEMM shapes, with zero tuning time. Evaluated on AMD Instinct MI300X and MI350X only (Triton 3.4). Future work: multi-GPU and other algorithm classes.

**For this project.** A strong baseline: a learned, compiler-informed model has to beat a good formula, not just random search. CFSS includes a tritonBLAS-style analytic pick among its baselines. It is also a reference point for later NVIDIA-to-AMD transfer work, since tritonBLAS covers AMD and this project's measurements cover NVIDIA.
