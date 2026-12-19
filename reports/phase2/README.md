# Phase 2 — results and ablation

VisA PCB1, 12 epochs, batch size 16, three repeated seeds (42, 123, 2026), 408 optimizer updates per run; all metrics below on the same 132 real validation images. Values are mean ± sample standard deviation in percent; class metrics use a common threshold of 0.5. AP/AUROC are threshold-independent.

| Metric | G0 real only | G1 ordinary augmentation | G2 GAN + ordinary augmentation |
|---|---:|---:|---:|
| Accuracy | 94.95 ± 1.16 | 91.41 ± 7.66 | 95.20 ± 1.16 |
| Balanced accuracy | 82.22 ± 3.13 | 82.78 ± 7.71 | 86.11 ± 7.10 |
| AP | 87.96 ± 2.14 | **90.00 ± 1.72** | 87.51 ± 4.27 |
| AUROC | 98.15 ± 0.67 | **98.59 ± 0.42** | 97.59 ± 1.83 |
| Normal precision | 96.72 ± 0.73 | 97.33 ± 2.43 | 97.54 ± 1.58 |
| Normal recall | 97.78 ± 2.10 | 93.33 ± 10.83 | 97.22 ± 2.68 |
| Normal F1 | 97.23 ± 0.67 | 94.97 ± 4.83 | 97.35 ± 0.69 |
| Defect precision | 79.00 ± 18.67 | 74.39 ± 35.17 | 76.81 ± 13.89 |
| Defect recall | 66.67 ± 8.33 | 72.22 ± 25.46 | 75.00 ± 16.67 |
| Defect F1 | 70.83 ± 2.48 | 64.64 ± 12.69 | 73.86 ± 4.16 |

G1 improves AP over G0 in 3/3 seeds. G2 improves AP over G1 in only 1/3 seeds (mean paired change −2.48 percentage points), but improves balanced accuracy and defect F1 at threshold 0.5 in 3/3 seeds. Do not force GAN augmentation into deployment on this evidence. The two verified scratch candidates are proof-of-concept data only.

**Selected experimental detector:** G1, seed 123, epoch 8, AP 0.911926. Validation-tuned threshold 0.0036713579, TN 115, FP 5, FN 0, TP 12, cost 5. The frozen Phase 1 detector is preserved; the test set was not evaluated.

## Files
- `all_seed_results.csv`, `seed42_results.csv`, `repeated_seed_summary.csv`: nine classifier runs and aggregate metrics.
- `class_by_class_comparison.csv`, `ablation_table.csv`: per-class mean/std and paired differences.
- `optimized_operating_points.csv`, `selected_detector.csv`, `phase2_config.json`: validation selection and threshold config.
- `synthetic_quality_audit.csv`: all eight reviewed candidates and provenance (file names are references to private artifacts, not files committed to Git).
- `nearest_neighbor_audit.csv`: pixel-level audit of the two pilot-pass images.
- `dcgan_training_losses.csv`, `inpainting_training_losses.csv`: loss histories recovered from the printed notebook output, rounded to four decimal places; not raw full-precision training logs.
- `single_mask_experiment.csv`, `different_defect_experiment.csv`, `compositing_ablation.csv`: supplemental pilot measurements recovered from notebook display tables; displayed numerical precision only.

See [Phase 2 handoff](../../docs/phase2_handoff.md) for the full protocol and limitations.
