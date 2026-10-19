# Reproduced experiments: seed 42

Reports below are copied from completed local runs; no training was performed during export.

| Run | Selected epoch | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [mri_resnet18_seed42](mri_resnet18_seed42/validation_metrics.json) | 4 | 98.02% | 0.9801 | Not evaluated | Not evaluated |
| [mri_resnet50_seed42](mri_resnet50_seed42/validation_metrics.json) | 5 | 98.30% | 0.9829 | 93.10% | 0.9296 |
| [nlp_lstm_seed42](nlp_lstm_seed42/validation_metrics.json) | 4 | 81.82% | 0.7540 | 81.32% | 0.7508 |
| [nlp_biobert_seed42](nlp_biobert_seed42/validation_metrics.json) | 2 | 86.48% | 0.8061 | 86.00% | 0.8030 |

Test reports are under each tested run's `evaluation/` directory.

## GAN

[Training summary](gan_seed42/training_summary.json) and [sample audit](gan_seed42/sample_audit.json).

![Fixed-noise samples after epoch 30](gan_seed42/fixed_samples_epoch_030.png)

![Generated samples and nearest training images](gan_seed42/nearest_training_neighbors.png)

This small pooled-RGB audit does not establish anatomical validity, privacy, or augmentation utility.

## Execution benchmark

[Original benchmark report](benchmark_resnet50_seed42/benchmark.json) and [comparison table](benchmark_resnet50_seed42/comparison.csv).

These are the original measurements; enabling CUDA afterward does not change the recorded CPU report.

`files.json` records copied-file checksums. Weights, dataset manifests, and sentence-level predictions are excluded. See the project README for the experimental protocol and limitations.
