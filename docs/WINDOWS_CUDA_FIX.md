# Windows Unicode paths and CUDA gradient inspection

The Windows/CUDA test run reported on 2026-10-19 completed with 20 passing tests and two failures.
The failures affected TorchScript benchmark export and BiLSTM gradient inspection. The completed
real-data classifier/GAN runs and their saved checkpoints do not need to be retrained for these fixes.

## TorchScript export

The benchmark already creates its output directory. Passing a Windows path containing non-ASCII
characters to `ScriptModule.save` can still fail in the native file writer. Export now opens a binary
file with Python's `Path.open` and passes the stream to `torch.jit.save`.

The regression check uses a Cyrillic output directory, verifies stream-based export, and reloads the
CPU TorchScript artifact through a binary stream before running inference.

## BiLSTM gradients

Classifier loading sets eval mode for inference. cuDNN RNN backward requires a forward pass in training
mode. Gradient inspection now switches its locally loaded model to train mode, computes descriptive
gradients without an optimizer step, and clears gradients/restores eval mode in a `finally` block.
Dropout is enabled during this training-gradient measurement; it is not an eval-mode sensitivity test.

The integration test checks training mode during the gradient forward pass, finite gradient statistics,
cleanup, and an unchanged checkpoint checksum. It runs explicitly on CPU and additionally on CUDA when
available; CPU-only hosts skip the CUDA case.

## Verification

Executed on 2026-10-18 UTC in a fresh Linux / Python 3.12 CPU environment, with PyTorch 2.14.1+cpu,
torchvision 0.29.1+cpu, and the project's CPU constraints:

- Ruff: all checks passed.
- Full pytest suite: **22 passed, 1 skipped**, in 8.75 seconds.
- The skipped case is the CUDA-specific gradient inspection test; no GPU is available on this host.
- Four upstream deprecation warnings were reported: the Starlette/httpx test client and TorchScript
  scripting, saving, and loading. They did not fail the checks.

The project owner subsequently reported a successful Windows/CUDA rerun: **23 passed, 6 warnings in
20.51 seconds**, with Ruff passing and no broken requirements reported by `pip check`. See
[LOCAL_VALIDATION_2026_10_19.md](LOCAL_VALIDATION_2026_10_19.md). This is user-supplied terminal evidence;
the local CPU verification above was executed separately.

## Apply to an existing checkout

Merge the fix archive's `src`, `tests`, `docs`, and `README.md` into the project root, replacing the
included files. It contains no datasets, virtual environment, or trained run bundles.

With the project's existing virtual environment active, run:

```bat
python -m ruff check src tests
python -m pytest -q
```

No PyTorch reinstall or real-data retraining is required. The two upstream deprecation warnings
(TorchScript and the Starlette/httpx test client) are separate from the reported failures.
