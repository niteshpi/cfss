"""Print the versions ENV.md needs and run a tiny GPU matmul.

    python scripts/check_env.py
"""

from __future__ import annotations

import importlib
import platform
import subprocess


def version(mod: str) -> str:
    try:
        return getattr(importlib.import_module(mod), "__version__", "installed")
    except Exception as e:  # missing or broken install
        return f"MISSING ({type(e).__name__})"


def main() -> None:
    print(f"python   {platform.python_version()}")
    for mod in ("torch", "triton", "numpy", "xdsl", "xgboost", "lightgbm", "sklearn", "yaml"):
        print(f"{mod:8s} {version(mod)}")
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        print("nvidia-smi:", smi.stdout.strip() or smi.stderr.strip())
    except FileNotFoundError:
        print("nvidia-smi: not found")

    import torch
    print(f"torch cuda {torch.version.cuda}, available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"gpu{i} {p.name} sm_{p.major}{p.minor} {p.multi_processor_count} SMs "
              f"{p.total_memory / 2**30:.0f} GiB")
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    err = (a @ a - (a.float() @ a.float()).half()).abs().max().item()
    print(f"fp16 matmul ok, max abs diff vs fp32 = {err:.3g}")


if __name__ == "__main__":
    main()
