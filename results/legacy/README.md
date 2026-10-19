# Historical outputs — not revalidated

These selected files were copied from the supplied archive. They are not results of the corrected code.
The original datasets, complete model bundles, exact environments and prediction-level evidence were not supplied.

| Record | Known limitation |
| --- | --- |
| `model_comparison_full.csv` | Uses last-epoch train accuracy and best validation accuracy for some rows; the Overfitting column is not a consistent checkpoint comparison |
| `part4_deployment_comparison.csv` | Accuracy was copied from a hard-coded value; CPU-to-GPU speedup does not isolate TorchScript |
| MRI prediction gallery | Selected validation examples; not a held-out patient-independent evaluation |
| GAN sample gallery and losses | Descriptive outputs; no measured realism rating, mode-collapse proof or privacy guarantee |

The incorrectly sourced LSTM training-curves figure and unsupported written narratives are excluded from
the updated report. New metrics belong in run-specific artifact directories after rerunning the experiments.
