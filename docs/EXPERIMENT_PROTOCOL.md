# Experiment protocol

1. Record the dataset source/version and keep the raw files unchanged. Review licensing separately.
2. Create one manifest. For MRI, review duplicate-removal counts and provide patient IDs when available.
   Without patient IDs, explicitly report the remaining limitation. Exact deduplication does not detect
   near duplicates, alternative crops or scans from the same patient.
3. Use the same manifest for models being compared. Keep the test set out of checkpoint/hyperparameter
   selection. Choose model settings using validation; use at least several seeds when comparing small gains.
4. Use new run directories for every configuration/seed. Save the complete run bundle, not just a weight file.
5. Evaluate the restored validation-selected checkpoint on the held-out test set when choices are final.
   Report sample counts, accuracy, macro-F1, weighted-F1, per-class recall and confusion matrix. If patients
   contribute several images, account for grouping in uncertainty estimates rather than treating all images
   as independent. This implementation does not yet compute grouped confidence intervals.
6. Compare regularization with a controlled ablation: same architecture, split, optimizer, training budget
   and seeds, changing one factor at a time. A smaller train/val accuracy gap alone is not proof of improvement.
7. Benchmark formats on the same device, model and data; state batch size, precision, preprocessing scope,
   device, thread count, warmup and repeat count. Record actual measured quality after export.
8. For GANs, preserve the training subset and fixed-noise grids. A loss curve, a small gallery or a
   nearest-neighbor audit does not establish clinical/anatomical realism or privacy. Do not assign an
   arbitrary quality score. Class-conditioned augmentation and its downstream utility are separate experiments.

The ethical discussion is a risk assessment, not a completed fairness audit. Demographic performance gaps
require genuine group metadata, group sample counts and measured group-wise outcomes. Formal privacy or
regulatory claims require evidence beyond the generation of synthetic images.

References: [grouped evaluation](https://scikit-learn.org/stable/modules/cross_validation.html),
[PyTorch variable-length sequences](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html),
[PyTorch benchmark utilities](https://docs.pytorch.org/docs/stable/benchmark_utils.html),
[generative-model membership inference](https://arxiv.org/abs/1705.07663).
