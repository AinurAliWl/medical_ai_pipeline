# Reported local verification: 2026-10-19

Source: terminal output supplied by the project owner.

Environment: Windows 11, Python 3.13.1, PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126; NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB.

- Ruff: all checks passed.
- Full pytest suite after the Windows/CUDA fixes: **23 passed, 6 warnings in 20.51 seconds**.
- pip check: **No broken requirements found**.

The warnings concern deprecated TorchScript APIs and the Starlette/httpx test client. The suite uses small fixtures; real-data performance is documented separately in [the exported reports](../results/reproduced_seed42/README.md).

This export script records the supplied verification result; it does not execute pytest or pip check.
