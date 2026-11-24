# src

| File | Purpose |
| --- | --- |
| `space.py` | Enumerate configs from `configs/space.yaml` |
| `shapes.py` | Load shapes and splits; shape variant (divisibility by 16) |
| `compile.py` | Stage-by-stage Triton compile on CPU: stage times, TTGIR, shared memory, registers, spills |
| `measure.py` | Correctness check, timing, compile feedback for one (shape, config) |
| `sweep.py` | Measure everything, resumable after preemption |
| `ttgir.py` | Op counts from Triton's TTGIR |
| `features.py` | Feature sets A (config + analytic) and B (+ compiler feedback) |
| `models.py` | Random forest, XGBoost regressor and ranker |
| `conformal.py` | Conformal calibration of cascade cut thresholds (phase 1c) |
| `cascade.py` | Cascaded search over compile stages (phase 1c) |
| `search.py` | Replay search: random, heuristic, guided |
| `stats.py` | Bootstrap CIs, regret, evaluations-to-95% |
| `agent/` | Phase 2 |
