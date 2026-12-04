# CAKE: Compiler–Agent Co-Design for Frontier Kernel Evolution

Ye et al., NVIDIA and CMU. arXiv 2608.12629, Aug 2026. Read in full.

**What it does.** Kernel agents write CAKE IR, a typed schedule language that makes warp roles, memory movement, synchronization and pipelines explicit. Before any GPU run, a harness checks each candidate with pre-compile gates (program safety, hardware conformance, data consistency, schedule semantics) and ranks it with a calibrated cost model that also reports the likely bottleneck (Sections 3 and 4, Table 1). Survivors are compiled to CUDA/PTX and measured on the GPU. The harness itself evolves: a recurring crash becomes a verifier rule, a systematic misprediction becomes a calibration target, and every change is tested on a kernel corpus and merged by a human (Section 3.2).

**Key numbers.** On the Flash-KMeans "assign" kernel on B200, the best CAKE IR candidate at an 80M-token budget reaches 1.144x the tuned FlashML Triton baseline, against 0.928x when the agent writes CUDA/PTX directly (Section 5, three runs per arm).

**Gaps it states** (Section 8, Appendix C):

- NVIDIA only; transfer to other vendors is unmeasured.
- The timing model is calibrated only for B200 and H100.
- The verifier can produce false positives and false negatives, but their rates are not measured.
- Compiler evolution is still human-guided at merge gates.
- No ablation of the verifier or the cost model.

**For this project.** CFSS is a small, measurable version of CAKE's verify-then-rank loop on one kernel (Triton GEMM). It measures the verifier's error rates (H4) and ablates the cost model's features (H1), the two things CAKE leaves out. Phase 2 targets the human merge gate: agent-proposed rules scored automatically against a measured table.
