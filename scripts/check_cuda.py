"""Verify the project Jupyter CUDA environment and repair missing device files."""
from __future__ import annotations

import subprocess

# The binary is setuid root by NVIDIA and safely recreates /dev/nvidia* if a
# reboot or module reload removed them.  It is a no-op when they already exist.
subprocess.run(["nvidia-modprobe", "-u", "-c=0"], check=False)

import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "CUDA is unavailable. Start Jupyter with the 'PyTorch CUDA 12.8 (A6000)' "
        "kernel, then rerun this check."
    )

print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
for index in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(index)
    free, total = torch.cuda.mem_get_info(index)
    print(f"GPU {index}: {name}; free {free / 2**30:.1f}/{total / 2**30:.1f} GiB")

value = torch.ones(4, device="cuda").square().sum().item()
print(f"CUDA smoke test: {value}")
