# Ansor: Generating High-Performance Tensor Programs for Deep Learning

Zheng et al. OSDI 2020. arXiv 2006.06762.

**What it does.** Ansor (part of TVM) samples tensor programs from a large hierarchical search space, then refines them with evolutionary search guided by a learned cost model. The cost model ranks candidates from features of the program itself, so only the top-ranked ones are measured on hardware, and new measurements retrain the model. A task scheduler spreads the tuning budget over the subgraphs of a network.

**Key numbers.** Up to 3.8x (Intel CPU), 2.6x (ARM CPU) and 1.7x (NVIDIA GPU) faster than prior state-of-the-art tuners.

**For this project.** Ansor is the classic form of "the model ranks, the hardware confirms", which CFSS's cost model and replay search follow. Its features describe the program before compilation; it never sees what the backend compiler reports (registers, spills, shared memory). Whether those compiler outputs add predictive power is hypothesis H1.
