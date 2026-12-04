# What is new in this project

Each part of phase 1 exists somewhere: pruning configurations before running them (Triton's `early_config_prune`, the CUTLASS selector's validity filter), ranking with a learned model (Ansor, the CUTLASS selector), and testing on unseen shapes. What has not been done is to combine them on Triton with what the compiler actually reports, and to measure how accurate the pruning is.

| Gap | Who leaves it open | What this project does |
| --- | --- | --- |
| Verifier error rates are never measured | CAKE (false positives and negatives "can occur", Appendix C); Triton's built-in pruning | H4: false-reject and miss rates per rule, against every measured configuration |
| Learned models use configuration or estimated features, never compiler-reported ones | Ansor; CUTLASS hardware-aware features | H1: compiler-reported features (B) against configuration (A) and estimated features (A+) |
| Compile time is not counted when comparing search cost | LLM-guided autotuners count benchmarked configs only | Search is scored by total time, compile plus run |
| A strong analytic pick exists | tritonBLAS | Used as a baseline the learned model has to beat |
| Harness changes need a human | CAKE | Phase 2: agent-proposed rules and features scored automatically against the measured table |

**Proposed add-on: certified cascaded autotuning.** Use Triton's compile stages (configuration only, TTGIR, full compile, GPU run) as filters of increasing cost, each cut set by conformal prediction so that a near-best configuration survives with a stated probability. No prior use of conformal prediction in kernel or compiler autotuning was found; the nearest is conformal filtering in neural architecture search. To be re-checked on OpenReview, Google Scholar and the 2026 MLSys, CGO and PACT proceedings before committing to it.
