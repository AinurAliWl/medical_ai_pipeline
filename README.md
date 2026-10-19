# Medical AI Experiments

PyTorch research workflows for brain MRI image classification, sentence classification in PubMed
abstracts, and unconditional 64×64 image generation. The project includes persisted dataset splits,
validation-based checkpoint selection, held-out evaluation, a local FastAPI service, Docker packaging,
and execution-format benchmarks.

**Status:** the refactored workflows have been run on the MRI and PubMed datasets. The results below
come from those runs. MRI inference was also exercised locally and inside Docker. The GAN completed
30 epochs and a small visual/similarity audit. Historical files under `results/legacy/` are unverified
records and are not the source of the results reported here.

See `START_HERE_RU.md` for additional Russian setup instructions. The commands in this README include
the subsequently verified Windows/Python 3.13 and NVIDIA GPU setup.

## Measured results

All classifier runs used seed 42. Checkpoints were selected by validation **macro F1** and restored
before final evaluation. Training does not evaluate the test split.

| Task | Model | Selected epoch | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MRI | ResNet-18 | 4 / 5 | 98.02% | 0.9801 | Not evaluated | Not evaluated |
| MRI | ResNet-50 | 5 / 5 | 98.30% | 0.9829 | **93.10%** | **0.9296** |
| PubMed | BiLSTM | 4 / 5 | 81.82% | 0.7540 | 81.32% | 0.7508 |
| PubMed | BioBERT | 2 / 3 | 86.48% | 0.8061 | **86.00%** | **0.8030** |

These are single-seed results, not estimates of variation across repeated experiments. ResNet-50 and
BioBERT were selected using validation results; test results are reported after selection.

### MRI classification

The saved manifest contains **4,239 train, 1,060 validation, and 1,579 test images**, after preparation
and exact decoded-image deduplication. The four classes are `glioma`, `meningioma`, `notumor`, and
`pituitary`. The reported split is image-level; patient independence has not been established.

ResNet-50 correctly classified 1,470 of 1,579 test images. Its validation-to-test accuracy drop was
5.20 percentage points. Test recall was 82.77% for glioma, 89.39% for meningioma, 100.00% for notumor,
and 99.75% for pituitary. The confusion matrix includes **59 tumor images predicted as notumor**.
These errors and the split limitations matter when interpreting the overall accuracy.

### PubMed sentence classification

Both models used the same `PubMed_20k_RCT_numbers_replaced_with_at_sign` manifest: **4,000 training
abstracts / 47,828 sentences**, **1,000 validation abstracts / 12,082 sentences**, and the full test
split of **30,135 sentences**. Abstract IDs are checked for overlap between splits.

BioBERT exceeded BiLSTM test accuracy by 4.68 percentage points and had higher test F1 in every class.
Its test weighted F1 was 0.8600, compared with 0.8104 for BiLSTM. BioBERT's validation and test accuracy
differed by 0.47 percentage points. Its weakest test class was OBJECTIVE (F1 0.6464); METHODS and
RESULTS had F1 scores of 0.9318 and 0.9169 respectively. This comparison includes differences in
pretraining, model size, and optimization; it does not isolate an architecture-only effect.

### GAN experiment

An unconditional upsample/Conv2d GAN was trained for **30 epochs**, with batch size **16**, on a
stratified subset of **3,000 MRI train images**. Counts were glioma 793, meningioma 728, notumor 711,
and pituitary 768. Output resolution is **64×64**. The final epoch is saved; there is no quality-based
checkpoint selection. Final generator/discriminator losses were 0.9126 / 0.6512.

A separate audit generated 20 samples and compared RGB features average-pooled to 16×16:

| Descriptive audit measure | Value |
| --- | ---: |
| Mean distance to the nearest training image (pooled RGB RMSE) | 0.14346 |
| Mean pairwise distance between generated images (pooled RGB RMSE) | 0.29118 |

Visual inspection found varied MRI-like outlines and orientations, together with blur, distorted forms,
and inconsistent internal detail. No obvious exact copies of the displayed training neighbors were
identified in this small comparison. The audit does **not** establish anatomical validity, privacy,
absence of memorization, or absence of mode collapse. The distances are not accuracy or realism scores.
Synthetic images were not used to train the classifiers, and augmentation utility was not evaluated.

## Implemented workflows

| Workflow | Models / interface | Outputs |
| --- | --- | --- |
| MRI classification | ImageNet-initialized ResNet-18 / ResNet-50 | Checkpoints, histories, class metrics, predictions, errors, confusion matrices |
| PubMed classification | BiLSTM / fine-tuned BioBERT | Shared abstract-disjoint manifest, tokenizers/configuration, classifier evaluation |
| Image generation | Unconditional upsample/Conv2d GAN | Fixed-noise previews, measured losses, final weights, nearest-neighbor audit |
| Inference | Classifier CLI; MRI FastAPI service | Predictions from completed, checksum-validated bundles |
| Execution benchmark | Eager PyTorch / optional TorchScript | Same-device latency and prediction comparisons |

These are separate research experiments. No clinical validation, demographic fairness measurement,
formal privacy guarantee, or public production deployment has been established. Softmax scores are
uncalibrated model outputs, not diagnostic guarantees.

## Environment and installation

The real-data classifier runs used **Windows 11, Python 3.13.1, and PyTorch 2.14.1+cpu**. BioBERT used
Transformers 4.57.6. PyTorch was subsequently changed to **2.14.1+cu126** with torchvision
**0.29.1+cu126**. CUDA availability and an **NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB VRAM** were
confirmed; the NLP test evaluations and GAN training were then run with `--device cuda`.

The separately recorded offline verification environment used Python 3.12 and CPU dependencies.
`requirements-cpu.txt` and `constraints-verified-cpu.txt` describe that CPU environment. General
requirements use compatible ranges and are not a complete environment lock.

### Windows CMD: NVIDIA GPU

Run from the project root in a fresh checkout:

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable')"
medical-ai --help
```

The CUDA wheel pair above was verified on the reported laptop. For different hardware/drivers, consult
the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). A GPU being present
in Task Manager does not establish that the active Python environment can use it. Check CUDA availability
before a long run. Installing GPU packages cannot move an already running CPU process onto the GPU.

### CPU setup

In an activated Python 3.12 virtual environment:

```bash
python -m pip install -r requirements-cpu.txt
medical-ai --help
```

Do not use the CPU-specific requirements file to set up the GPU environment. BioBERT took approximately
4 hours 25–29 minutes per epoch in the measured CPU run; this is a hardware-specific observation.

Optional notebook tools: `python -m pip install ".[notebook]"`.

## Obtain the data

**MRI:** download the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
and extract it into `data/mri`. Both `Training` and `Testing` must contain the directories `glioma`,
`meningioma`, `notumor`, and `pituitary`. Dataset files and credentials are not bundled. No Kaggle token
is embedded or required by the training code; manual download is sufficient. Any previously exposed
credential must be revoked in the account where it was issued.

**PubMed:** clone the [original PubMed RCT repository](https://github.com/Franck-Dernoncourt/pubmed-rct):

```bash
git clone --depth 1 https://github.com/Franck-Dernoncourt/pubmed-rct.git data/pubmed-rct
```

Use the explicitly named variant below, containing `train.txt`, `dev.txt`, and `test.txt`. The original
tab-separated TXT format is supported directly. CSV input is also supported with `abstract_id`,
`text`/`abstract_text`, and `label`/`target`. Do not mix variants or provide both TXT and CSV for a split.
Dataset licensing and attribution are separate from the MIT license covering this code.

## MRI workflow

Create the split manifest once:

```bash
medical-ai prepare-mri --data-dir data/mri --out data/mri_splits.csv --seed 42
```

Preparation prioritizes the supplied Testing holdout, deduplicates decoded RGB images, removes exact
holdout copies from the training pool, and creates a stratified train/validation split. Identical images
with conflicting labels stop preparation. The accompanying report records split details and removals.
Existing manifests are not overwritten silently.

If real patient IDs are available, add `--patients-csv data/patients.csv`, with
`relative_path,patient_id` columns mapping every image. Paths are relative to `data/mri` and use forward
slashes. Known holdout patients are excluded from training, and train/validation are separated by patient.
Without this metadata, patient-level and near-duplicate independence are unverified. Arbitrary filenames
must not be treated as patient IDs.

Training example for a configured GPU environment:

```bash
medical-ai train-mri --data-dir data/mri --splits data/mri_splits.csv --out artifacts/mri_resnet50_seed42 --model resnet50 --epochs 5 --batch-size 16 --device cuda
```

This GPU example uses a smaller batch than the reported CPU classifier run. The reported MRI runs used
batch size 32. Defaults include ImageNet initialization, AdamW, dropout 0.5, augmentation, and 224×224
inputs. Both ResNet architectures receive the configured dropout and augmentation. The first pretrained
run requires internet. `--no-pretrained` requests a separate from-scratch experiment.

The highest validation macro F1 selects `best.pt`; early stopping uses the same metric. The selected
weights are restored before final train/validation evaluation with deterministic preprocessing and eval
mode. Online training metrics are labeled separately in `history.csv`.

After model selection:

```bash
medical-ai evaluate --run artifacts/mri_resnet50_seed42 --data-dir data/mri --split test --device cuda --batch-size 16
medical-ai predict-image --run artifacts/mri_resnet50_seed42 --image data/mri/Testing/glioma/example.jpg --device cuda
```

Replace `example.jpg` with an existing filename. Evaluation writes measured metrics, predictions, errors,
and a confusion matrix under the run's `evaluation/` directory. Do not use test results to select
hyperparameters.

## PubMed workflow

```bash
medical-ai prepare-pubmed --data-dir data/pubmed-rct/PubMed_20k_RCT_numbers_replaced_with_at_sign --out data/pubmed_splits.csv --max-train-abstracts 4000 --max-val-abstracts 1000
medical-ai train-nlp --splits data/pubmed_splits.csv --out artifacts/nlp_lstm_seed42 --model lstm --epochs 5 --batch-size 32 --device cuda
medical-ai train-nlp --splits data/pubmed_splits.csv --out artifacts/nlp_biobert_seed42 --model biobert --epochs 3 --batch-size 4 --device cuda
```

These are GPU-oriented examples. The reported BiLSTM and BioBERT models were trained on CPU with batch
sizes 32 and 16 respectively. A BioBERT GPU training batch of 4 is a starting point for limited VRAM,
not an already measured training configuration. Changing batch size changes the optimization run;
the reported scores are not promised for a rerun.

Size limits select whole abstracts. Both models consume the same saved examples; abstract IDs are
checked for overlap. BiLSTM learns its vocabulary only from selected training texts and uses packed
sequences so trailing padding is excluded. Tokenizers, class mappings, and configuration are saved.

BioBERT uses `dmis-lab/biobert-base-cased-v1.2`. The requested revision and resolved commit are recorded;
`--model-revision COMMIT_SHA` requests an immutable revision. Its tokenizer and model configuration are
saved locally, so loading a completed bundle does not redownload pretrained weights.

The following test commands were successfully executed on the configured GPU:

```bash
medical-ai evaluate --run artifacts/nlp_biobert_seed42 --split test --device cuda --batch-size 8
medical-ai evaluate --run artifacts/nlp_lstm_seed42 --split test --device cuda --batch-size 32
```

For single-sentence inference:

```bash
medical-ai predict-text --run artifacts/nlp_biobert_seed42 --text "The objective was to compare the interventions." --device cuda
```

If an evaluation runs out of GPU memory, reduce its batch size. Evaluation uses saved weights and does
not train the model again.

Additional analysis:

```bash
medical-ai gradients --run artifacts/nlp_lstm_seed42 --batches 5 --device cuda
medical-ai compare-runs --runs artifacts/nlp_lstm_seed42 artifacts/nlp_biobert_seed42 --out artifacts/nlp_comparison.csv
```

`gradients` records training-mode parameter L2/RMS gradient norms, with dropout enabled and no
optimizer step. It clears gradients and restores eval mode afterward. It does not automatically
diagnose vanishing gradients. `compare-runs` exports **validation** results and requires matching tasks, class order, and
exact manifests. Test metrics remain in each run's `evaluation/test_metrics.json`.

## GAN workflow

The measured full run used:

```bash
medical-ai train-gan --data-dir data/mri --splits data/mri_splits.csv --out artifacts/gan_seed42 --epochs 30 --batch-size 16 --max-images 3000 --device cuda
medical-ai audit-gan --run artifacts/gan_seed42 --data-dir data/mri --samples 20 --device cuda
```

Only classifier train images are eligible. Sampling is stratified rather than taking a class-ordered
prefix. The generator uses upsampling/Conv2d with BatchNorm, ReLU, and Tanh; the discriminator uses
spectral normalization, LeakyReLU, dropout, and logits. Training uses BCEWithLogitsLoss, one-sided real
label smoothing (0.9), fake targets 0.0, generator targets 1.0, decaying Gaussian input noise, and StepLR
schedules. The generator is unconditional and does not assign tumor-class labels.

Each epoch saves an eval-mode fixed-noise preview. Useful artifacts under `artifacts/gan_seed42/` are
`fixed_samples_epoch_030.png`, `nearest_training_neighbors.png`, `nearest_training_neighbors.csv`,
`history.csv`, `sample_audit.json`, and final generator/discriminator weights. The audit uses fresh
samples, so its rows do not correspond to the fixed-noise preview grid.

## Measured CPU execution benchmark

The reported ResNet-50 benchmark used validation data, batch size 1, one CPU thread, 10 warmup passes,
and 50 timed repetitions. No GPU measurements were present in this report.

| Format | Median latency | p95 latency | Validation accuracy | Agreement with eager |
| --- | ---: | ---: | ---: | ---: |
| Eager PyTorch | **132.01 ms** | **193.53 ms** | 98.30% | 100% |
| TorchScript | 146.97 ms | 256.15 ms | 98.30% | 100% |

TorchScript median latency was approximately 11.3% higher in this measurement; no acceleration was
demonstrated. Timing covers only model forward passes on preprocessed device-resident tensors,
excluding image loading, preprocessing, and transfer. It is not end-to-end API latency. Current
PyTorch emits a TorchScript deprecation warning; the demo API uses eager execution.

To measure a new environment, choose a new output directory:

```bash
medical-ai benchmark --run artifacts/mri_resnet50_seed42 --data-dir data/mri --out artifacts/benchmark_resnet50_new --split val
```

The benchmark compares execution formats separately on each available device and recomputes metrics
for each variant. With CUDA now enabled, a new report may contain GPU rows; these would be new
measurements. `--no-torchscript` requests eager-only benchmarking.

## Local MRI API and Docker

The service loads a completed MRI bundle. Windows CMD:

```bat
set MODEL_RUN_DIR=artifacts/mri_resnet50_seed42
uvicorn medical_ai.api:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs). `/health` checks the process; `/ready` checks model
availability; `POST /predict` accepts a PNG/JPEG through the multipart `file` field. Upload limits are
10 MiB and 16 million pixels. A missing or invalid bundle produces 503 rather than a fallback model.

The local and Docker-backed service both returned successful predictions in the completed checks.
The reported API model identifier was `37b2bc987e28`, matching the selected ResNet-50 checkpoint.
Responses contain `label`, per-class `scores`, `model_id`, and `scope: research_demo`. Swagger currently
shows a generic success-response schema; the actual prediction response is a JSON object.

With Docker Desktop running in Linux-container mode, Windows CMD:

```bat
docker build -t medical-ai-demo .
docker run --rm -p 127.0.0.1:8000:8000 -v "%cd%\artifacts\mri_resnet50_seed42:/model:ro" medical-ai-demo
```

Linux/macOS shell:

```bash
docker run --rm -p 127.0.0.1:8000:8000 -v "$(pwd)/artifacts/mri_resnet50_seed42:/model:ro" medical-ai-demo
```

The image is CPU-only and runs as a non-root user; the model bundle is mounted read-only. Changing the
host virtual environment to CUDA does not change the container image. This is a local research demo.

## Run bundles and provenance

Commands above assume a fresh experiment directory. **Do not rerun training into an existing nonempty
run directory.** Choose a new `--out` for a new experiment and retain the original metadata. Automatic
resume is not implemented. Classifier checkpoints contain weights and selection information, not a
complete optimizer/scheduler state for exact continuation.

Each completed classifier bundle includes `run.json`, `best.pt`, `splits.csv`, `history.csv`, validation
metrics, and its task-specific tokenizer/configuration. Checksums bind evaluations to the selected
checkpoint and manifest. The real-data evaluations used these identities:

| Item | SHA-256 |
| --- | --- |
| MRI split manifest | `be870d9a1e5a472b6a1ff858f3313c9d9b3f08bfa9394ec3df3265ab71fb610b` |
| Selected MRI ResNet-50 checkpoint | `37b2bc987e28b20f8e7b43d27ce34d6d6a5ee4aeb64de25e545c67753592251a` |
| PubMed split manifest | `e42543cf838a05bd474a4b9b5e23b893e2976d4eef56744ba85d02ae3a281dca` |
| Selected BiLSTM checkpoint | `43f8b8b727462458f0be293107d2051448d0eb71e485defa7bbcf77682eabb00` |
| Selected BioBERT checkpoint | `e77184e8acc3f74a8246333382369e516d6d9837b89bc96584a80484c0c827a6` |

Seeds and environment details are recorded. Bitwise reproducibility across hardware/library versions
is not guaranteed. Datasets and new run bundles are not committed by default; a fresh checkout must
prepare the data and train models or obtain complete bundles separately.

## Verification and layout

```bash
python -m pip install ".[dev]"
python -m ruff check src tests
python -m pytest -q
```

The refactor's recorded CPU verification passed **22 tests** and lint checks using small offline
fixtures. This is separate from the real-data experiments and does not establish model quality. Tests
cover split leakage, changed files, padding invariance, checkpoint restoration, small training runs,
model round trips, evaluation, the API, CPU TorchScript comparison, and GAN auditing. See
`docs/VALIDATION.md` for that original verification record. A GitHub Actions workflow is included.

The subsequent Windows/CUDA run reported 20 passing tests and two failures in TorchScript export and
BiLSTM gradient inspection. Both have source fixes and regression checks documented in
[docs/WINDOWS_CUDA_FIX.md](docs/WINDOWS_CUDA_FIX.md). After the fixes, the project owner reported
**23 passed, 6 warnings in 20.51 seconds** on Windows/CUDA, with Ruff passing and no broken requirements
reported by `pip check`. See [the local verification record](docs/LOCAL_VALIDATION_2026_10_19.md).

## Prepare results for GitHub

After completing the reported experiments, run from the project root:

```bash
python prepare_publish.py
```

The standard-library helper copies an explicit list of small reports and sample grids from the seed-42
runs into `results/reproduced_seed42/`, with a summary and copied-file checksums. It verifies matching
checkpoint hashes between validation/test reports and matching NLP test-manifest hashes. If an expected
artifact is missing, it stops before writing. It preserves existing `.gitignore` content and adds
exclusions for local environments, datasets, generated run bundles, and model weights. It also records
the supplied local verification result; it does not rerun tests, train models, stage files, or push Git.
Previously tracked files remain tracked despite ignore rules.

| Path | Purpose |
| --- | --- |
| `main.ipynb` | Local/Colab workflows with explicit controls for long-running tasks |
| `src/medical_ai/` | Data, models, training, inference, API, benchmarks, and GAN workflows |
| `tests/` | Offline regression and integration checks |
| `prepare_publish.py` | Export selected small reports and update local-file ignore rules |
| `models/legacy/` | Original weights retained as historical references |
| `results/legacy/` | Historical records with explicit caveats |
| `docs/` | Change notes, experiment protocol, and verification record |
| `artifacts/` | Locally generated runs and evaluations, ignored by Git |

## License

The code retains the original MIT license. Dataset and pretrained-model terms apply separately.
