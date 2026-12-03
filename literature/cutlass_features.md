# Hardware-Aware Features for CUTLASS Kernel Selection

Chandran et al., ETH Zurich. arXiv 2609.35587, Sep 2026. Code: github.com/spcl/cutlass-selector.

**What it does.** Picks a CUTLASS GEMM kernel for a problem without running any candidate. Each candidate is described by its configuration plus statically computed estimates of the hardware behavior it induces: occupancy, shared-memory and register pressure, pipeline overlap, wave quantization and similar. The feature set was designed from 408 Nsight Compute profiles, but every feature is computable before execution. Gradient-boosted and neural learning-to-rank models are trained on 4.9 million measured CUTLASS kernels (BF16, GH200).

**Key numbers.** On held-out problems swept exhaustively, the hardware-aware features cut selection regret by up to 40% against configuration-only features and by 64.2% against NVIDIA's matrix-multiply heuristics. The conclusion argues that better performance models come more from better representations than from bigger models.

**For this project.** The closest prior work to hypotheses H1 and H3. Its features are estimates, not what the compiler reports, and it covers CUTLASS on one NVIDIA GPU. CFSS therefore compares three feature sets: configuration only (A), CUTLASS-style estimates (A+) and compiler-reported values (B). It also measures when collecting the compiler's values is worth its compile time.
