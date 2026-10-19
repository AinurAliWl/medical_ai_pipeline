# Validation record

This is the original CPU verification record. See [WINDOWS_CUDA_FIX.md](WINDOWS_CUDA_FIX.md) for the
subsequent Windows/CUDA failures, fixes, and follow-up verification.

Performed 2026-10-16T05:53:35.047681+00:00 on Linux / Python 3.12.14, CPU.

- Offline regression/integration suite: **22 passed**, 0 failures, 0 errors, 0 skipped.
- Ruff: passed on source and tests.
- Notebook: valid nbformat schema and Python cell syntax; execution outputs cleared.
- Dependency resolver: clean-install dry run passed using the recorded CPU constraints.
- Removed credential: confirmed absent from every deliverable file.
- Legacy checkpoint files: byte-for-byte preservation verified.

The suite actually trains small models on generated fixtures, reloads their artifacts, evaluates held-out
fixture data, checks API responses and compares eager/TorchScript predictions. The transformer path uses
a small randomly initialized offline BERT fixture; original pretrained BioBERT weights were not downloaded.
MRI/GAN fixtures are artificial noise. No fixture accuracy is presented as real dataset performance.

Two non-failing upstream warnings were observed: TorchScript deprecation and the Starlette test client
deprecation of its httpx compatibility path. The optional TorchScript benchmark is documented accordingly.

The original MRI/PubMed datasets and complete trained MRI/BioBERT bundles were not available. Full-data
training, original-model accuracy, patient independence without IDs, GPU latency and GAN quality/privacy
were not established. Docker was not built because a Docker executable/daemon was unavailable. GitHub
Actions configuration is supplied but was not run on a remote repository.

## Versions

| Package | Version |
| --- | --- |
| torch | 2.14.1+cpu |
| torchvision | 0.29.1+cpu |
| transformers | 4.57.6 |
| numpy | 2.5.2 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| fastapi | 0.143.2 |
| pytest | 9.1.1 |
