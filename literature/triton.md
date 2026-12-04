# Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations

Tillet, Kung and Cox. MAPL 2019. (Not on arXiv; summary from the paper and the Triton documentation.)

**What it does.** A Python-embedded language where the programmer writes kernels over blocks (tiles) of data, and the compiler handles what happens inside a tile: memory coalescing, shared-memory use, synchronization and instruction selection. Kernels are lowered through a stack of MLIR dialects: TTIR (Triton IR), TTGIR (Triton GPU IR, where layouts and software pipelining are decided), LLVM IR, PTX and finally a cubin from ptxas.

**What matters here.**

- **The search space.** A GEMM schedule is set by constexpr tile sizes (BLOCK_M/N/K, GROUP_M) and compile options (num_warps, num_stages). `@triton.autotune` compiles and times every config in a hand-written list.
- **The compiler feedback.** The compiled kernel exposes `metadata.shared` and the IR at every stage; registers and spills come from the ptxas log (or `n_regs` and `n_spills` after loading on a GPU).
- **Specialization.** Triton specializes integer arguments on divisibility by 16, and only pipelines loads when strides allow async copies. In this project's compile sweep, non-aligned shapes compile to a different, unpipelined kernel.
- **Compiling without a GPU.** Triton compiles for any target on a CPU, so all compiler feedback can be collected on CPU nodes.

**For this project.** The system under study: its knobs are the search space, its compile stages are the cascade's filters, and its built-in pruning (`early_config_prune`, `perf_model`, `top_k`) is a baseline.
