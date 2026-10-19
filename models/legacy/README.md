# Legacy checkpoints

The original `lstm_pubmed_best.pt` and `gan_brain_mri_generator.pt` are retained unchanged for reference.
They are not current run bundles and are not loaded by the new prediction CLI or API.

- The LSTM checkpoint lacks its original word-to-ID vocabulary and complete preprocessing/label metadata.
  Fitting a new tokenizer and attaching it to these weights would not reliably recover the original model.
- The generator matches the legacy upsample/Conv2d architecture, but its exact training subset, run
  environment and quantitative quality/utility evaluation were not supplied.
- Trained ResNet-50 and BioBERT bundles were absent from the uploaded archive.

Train with the updated workflows to create complete bundles in `artifacts/`. No historic accuracy is
guaranteed by preserving a checkpoint file.
