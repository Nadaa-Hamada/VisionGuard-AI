# VisionGuard AI — Phase 2: GAN Defect Augmentation

Phase 2 evaluates whether GAN-generated PCB defects improve classification beyond conventional augmentation. VisA PCB1's frozen splits and Phase 1 detector remain unchanged.

## Completed work
- Extracted 138 defect patches using training data only.
- Evaluated a failed conditional DCGAN and trained a conditional inpainting GAN.
- Generated eight full-board candidates using patch matching, orientation correction and original-mask compositing; two scratches passed pilot review.
- Completed quality/provenance and nearest-neighbor audits.
- Ran G0 (real only), G1 (ordinary augmentation), and G2 (GAN + ordinary augmentation) with Partial ResNet18, three seeds and 408 updates per run.

## Main validation results
| Metric (mean across 3 seeds) | G0 | G1 | G2 |
|---|---:|---:|---:|
| AP | 87.96% | **90.00%** | 87.51% |
| AUROC | 98.15% | **98.59%** | 97.59% |
| Balanced accuracy at threshold 0.5 | 82.22% | 82.78% | **86.11%** |
| Defect F1 at threshold 0.5 | 70.83% | 64.64% | **73.86%** |

**Decision:** Ordinary augmentation has the highest mean AP. G2 improves some fixed-threshold metrics but does not demonstrate consistent incremental AP improvement. Do not deploy GAN augmentation on this pilot. Preserve the frozen Phase 1 model; test remains unevaluated.

## Files
- [Full Phase 2 report](Phase2_Report.md)
- [Research notebook](../../notebooks/VisionGuard_AI_Phase2_GAN.ipynb)
- [Handoff documentation](../../docs/phase2_handoff.md)
- [All experiments](all_seed_results.csv) · [Class comparison](class_by_class_comparison.csv) · [Ablation](ablation_table.csv) · [Quality audit](synthetic_quality_audit.csv)
- [Experiment configuration](phase2_config.json)

The private handoff ZIP contains checkpoints, synthetic images, masks, manifest and reports. Keep it outside GitHub. The two accepted scratches are a proof-of-concept pilot, not a validated large-scale augmentation dataset.
