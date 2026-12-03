# kernels

`matmul.py`: tiled Triton GEMM based on the official tutorial. FP16 in, FP32 accumulate, FP16 out. Every schedule knob is a launch parameter, and loads/stores are masked so non-aligned shapes work.

Triton specializes on whether M, N, K and the strides are divisible by 16. With row-major inputs, N and K decide whether loads can be pipelined, so non-aligned shapes compile to a different (unpipelined) kernel. `src/compile.py` reproduces this specialization offline.
