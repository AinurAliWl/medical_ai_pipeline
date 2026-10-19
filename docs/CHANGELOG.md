# Changes in 0.2.0

This refactor replaces the original monolithic notebook with importable workflows and a controlled
notebook entry point. The original two checkpoint files are retained byte-for-byte under `models/legacy`.
Their missing training/tokenization context is documented; the new API never loads them automatically.

## Correctness and reporting

- Removed the embedded Kaggle credential and notebook credential assignments. Account-side revocation
  remains the owner's action; no remote account setting was changed.
- Removed the hand-entered LSTM loss plot and incorrectly selected LSTM accuracy plot from current results.
  New plots use measured histories from exactly one run configuration.
- Replaced fixed benchmark accuracy with evaluation of every model/device/format variant.
- Separated eager-versus-TorchScript comparisons by device and recorded timing scope, threads and versions.
- Removed unconditional vanishing-gradient, high-bias, fairness, realism, mode-collapse and privacy claims.
- Replaced the "production end-to-end" description with the actual implemented research scope.
- Historical records are labeled as unverified and are not promoted as results of this implementation.

## Data and training

- Added explicit MRI and original PubMed TXT/CSV readers; no working-directory-wide auto-detection.
- Persisted exact splits, data checksums and class mappings; detect changed files and group overlap.
- Deduplicated decoded MRI pixels before splitting; preserve the official holdout in priority.
- Added optional complete patient-ID mapping, patient-disjoint validation and holdout-patient removal.
- Sample whole PubMed abstracts and use the same manifest for BiLSTM and BioBERT.
- Fit the word vocabulary on the selected training set and pack actual sequence lengths.
- Select and restore checkpoints by validation macro-F1; use one frozen checkpoint for final train/val metrics.
- Record online training metrics separately, with actual measured losses and no automatic gap diagnosis.
- Added separate held-out evaluation, per-class metrics, confusion matrices and saved predictions/errors.
- Added complete classifier bundles with locally reusable preprocessing/tokenization and integrity checks.

## GAN and engineering

- Sample GAN inputs randomly with stratification from the training split only.
- Implemented spectral normalization, one-sided label smoothing and decaying Gaussian input noise.
- Describe the actual upsample/Conv2d architecture and checkpoint selection (last epoch).
- Use fixed-noise eval-mode grids and descriptive nearest-training-image auditing.
- Added CLI workflows, local MRI FastAPI service, a CPU Dockerfile and offline GitHub Actions checks.
- Added regression/integration tests using small artificial datasets and an offline tiny BERT.

## Results requiring new experiments

Full-data training, held-out test metrics, GPU latency, near-duplicate audits, patient independence without
IDs, demographic fairness, calibration, external validation, GAN realism and privacy guarantees were not
established by this refactor. API/CPU integration tests verify execution and consistency, not clinical quality.
