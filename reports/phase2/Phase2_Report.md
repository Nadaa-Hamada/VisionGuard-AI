# VisionGuard AI — Phase 2 Report
## GAN-based defect augmentation and controlled evaluation

### 1. Objective
Determine whether GAN-generated defects improve PCB defect classification beyond ordinary augmentation. A conditional DCGAN baseline failed visually. A conditional inpainting GAN generated eight candidate defects, of which two passed preliminary screening. A nine-run controlled comparison found mixed benefits, with no consistent incremental improvement in validation average precision (AP). GAN augmentation is not recommended for deployment on this evidence; Phase 1 remains unchanged.

### 2. Dataset and leakage prevention
VisA PCB1, frozen split pcb1_v1; Kaggle, Tesla T4, PyTorch/CUDA. All GAN fitting, reference defects, masks, and normal target boards came exclusively from the training partition. Training and validation file hashes matched Phase 1. Test split metadata and file availability were checked, but no test pixels were used for GAN fitting, synthetic generation, detector selection or evaluation.

| Partition | Normal | Defective | Total |
|---|---:|---:|---:|
| Train | 482 | 48 | 530 |
| Validation | 120 | 12 | 132 |
| Test (sealed for final evaluation) | 402 | 40 | 442 |

### 3. Patch extraction
Connected-component analysis (8-connectivity, minimum area 5 pixels) yielded 138 training defect patches. 126 were native 256×256 crops and 12 were native 512×512 crops resized to 256×256. Original masks were preserved; GAN conditioning masks were enlarged with a 7×7 elliptical dilation. Mean original defect coverage was approximately 4.21%, median 0.785%.

| Size | Coverage | Patches |
|---|---|---:|
| Tiny | <0.1% | 37 |
| Small | 0.1–<1% | 34 |
| Medium | 1–<5% | 46 |
| Large | ≥5% | 21 |

The patch manifest records the source image, source mask, component ID, dimensions, area, crop size and split.

### 4. GAN experiments
**Conditional DCGAN (failed baseline):** 30 epochs. Noise, checkerboard artifacts, incorrect colors and poor PCB structure led to rejection. None of its generated samples were used for detector augmentation. Loss history: [dcgan_training_losses.csv](dcgan_training_losses.csv).

**Conditional inpainting GAN:** U-Net-like encoder–decoder with skip connections, GroupNorm and Tanh output (7,853,667 parameters), and mask-conditioned PatchGAN discriminator (2,763,969 parameters; output 1×16×16). Input: corrupted RGB patch and binary conditioning mask. Training: 50 epochs, batch size 4, seed 42; Adam generator LR 0.0002, discriminator LR 0.0001, betas (0.5, 0.999), BCE adversarial loss and masked L1 reconstruction with weight 100. The selected generation state was epoch 20, confirmed by exact state comparison. The live discriminator matched epoch 50; the private handoff exports the matched epoch-20 pair from the same checkpoint. Epoch 20 is not claimed to be formally optimal.

| Epoch | G loss | D loss | Masked L1 |
|---:|---:|---:|---:|
| 1 | 45.7616 | 0.6964 | 0.4494 |
| 10 | 28.0223 | 0.6320 | 0.2701 |
| 20 | 23.0545 | 0.6260 | 0.2199 |
| 50 | 16.6098 | 0.6230 | 0.1561 |

PCB structure improved relative to DCGAN; some tiny defects remained faint and larger defects were over-smoothed. Loss alone does not establish realism. See [inpainting_training_losses.csv](inpainting_training_losses.csv).

### 5. Patch-based generation and compositing
Direct full-board resizing to 256×256 was unsuccessful because it changed the scale relative to GAN training. Native-scale masked template matching at 0° and 180° identified matching regions, with visual component review. The generator input remained the expanded conditioning mask, while the final composite used the intersection of original and conditioning masks. The original mask reduced halos and overly wide scratches. Each synthetic patch was restored inside the original full-resolution board (1404×1070), with its original orientation; outside-edit-mask pixel preservation was verified.

| Defect size | Expanded coverage (%) | Final support (%) |
|---|---:|---:|
| Tiny | 0.232 | 0.058 |
| Small | 0.374 | 0.130 |
| Medium | 5.760 | 2.698 |
| Large | 9.767 | 6.331 |

All four compositing checks had zero maximum change outside the final support. The masks define edited regions, not independently validated segmentation labels.

### 6. Candidate quality and provenance
Eight candidates were generated from different training normal boards and source anomaly images. Two scratches passed preliminary review; four borderline and two rejected cases were excluded from G2.

| Candidate | Patch | Matching score | Review | Reason |
| --- | --- | --- | --- | --- |
| synthetic_0000 | patch_0119.png | 0.789 | pilot_pass | Plausible scratch |
| synthetic_0001 | patch_0120.png | 0.552 | pilot_pass | Plausible scratch with simplified texture |
| synthetic_0002 | patch_0055.png | 0.642 | rejected | Missing pin not removed |
| synthetic_0003 | patch_0101.png | 0.757 | borderline | Unrealistic solder texture |
| synthetic_0004 | patch_0062.png | 0.845 | rejected | Missing pin not removed |
| synthetic_0005 | patch_0020.png | 0.805 | borderline | Overly smooth solder bridge |
| synthetic_0006 | patch_0021.png | 0.864 | borderline | Plausible geometry but unrealistic texture |
| synthetic_0007 | patch_0132.png | 0.822 | borderline | Artificial scratch texture |

Nearest-neighbor search over 138 training patches found the source reference as closest for both accepted examples, with masked MAE 27.49 and 26.20 (0–255 scale). Neither was an exact masked-pixel copy. This limited pixel-based check cannot rule out memorization. Both accepted scratches remained visible after resizing, including the final 512-square letterbox. Only two samples were accepted; this is a proof of concept rather than sufficient large-scale class balancing.

### 7. Controlled comparison
Use independent Partial ResNet18 copies (ImageNet pretrained initialization, trainable layer4 and classifier, backbone batch-normalization frozen). Phase 1 orientation standardization, 512×512 letterbox, ImageNet normalization; AdamW (layer4 LR 0.0001, head LR 0.001, weight decay 0.0001), weighted cross-entropy using fixed real-training class weights. G1 and G2 both use mild brightness and gamma transforms.

| Arm | Data per epoch | Ordinary transforms |
|---|---|---|
| G0 | 530 real + 2 repeated real source defects | No |
| G1 | Same real draws as G0 | Yes |
| G2 | 530 real + 2 pilot GAN defects | Yes |

Every arm has 532 examples drawn per epoch (482 normal, 50 defective), batch size 16, 34 updates per epoch, 12 epochs and 408 successful optimizer updates per run. Seeds 42, 123 and 2026 give nine runs. The budget is shorter than the historical 30-epoch Phase 1 run, so G0 is not a direct reproduction of that historical result. Best checkpoints are selected by AP on the identical 132 real validation images.

### 8. Validation results
#### 8.1 Individual runs
Fixed threshold 0.5 for class metrics and balanced accuracy; AP and AUROC are threshold-independent.

| Arm | Seed | Best epoch | AP | AUROC | Balanced accuracy | Defect recall | Defect F1 | Updates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 42 | 9 | 86.15% | 97.43% | 85.42% | 75.00% | 69.23% | 408 |
| G1 | 42 | 12 | 88.02% | 98.19% | 90.42% | 100.00% | 51.06% | 408 |
| G2 | 42 | 12 | 88.91% | 98.47% | 92.92% | 91.67% | 73.33% | 408 |
| G0 | 123 | 10 | 87.40% | 98.26% | 79.17% | 58.33% | 73.68% | 408 |
| G1 | 123 | 8 | 91.19% | 99.03% | 75.00% | 50.00% | 66.67% | 408 |
| G2 | 123 | 7 | 90.91% | 98.82% | 78.75% | 58.33% | 70.00% | 408 |
| G0 | 2026 | 12 | 90.32% | 98.75% | 82.08% | 66.67% | 69.57% | 408 |
| G1 | 2026 | 10 | 90.77% | 98.54% | 82.92% | 66.67% | 76.19% | 408 |
| G2 | 2026 | 10 | 82.72% | 95.49% | 86.67% | 75.00% | 78.26% | 408 |

#### 8.2 Class-by-class results
Mean ± sample standard deviation over three seeds in percent. Seed variation on a shared validation set is not an independent-data confidence interval.

| Metric | G0 | G1 | G2 |
| --- | --- | --- | --- |
| Accuracy | 94.95 ± 1.16% | 91.41 ± 7.66% | 95.20 ± 1.16% |
| Balanced accuracy | 82.22 ± 3.13% | 82.78 ± 7.71% | 86.11 ± 7.10% |
| AP | 87.96 ± 2.14% | 90.00 ± 1.72% | 87.51 ± 4.27% |
| AUROC | 98.15 ± 0.67% | 98.59 ± 0.42% | 97.59 ± 1.83% |
| Normal precision | 96.72 ± 0.73% | 97.33 ± 2.43% | 97.54 ± 1.58% |
| Normal recall | 97.78 ± 2.10% | 93.33 ± 10.83% | 97.22 ± 2.68% |
| Normal F1 | 97.23 ± 0.67% | 94.97 ± 4.83% | 97.35 ± 0.69% |
| Defect precision | 79.00 ± 18.67% | 74.39 ± 35.17% | 76.81 ± 13.89% |
| Defect recall | 66.67 ± 8.33% | 72.22 ± 25.46% | 75.00 ± 16.67% |
| Defect F1 | 70.83 ± 2.48% | 64.64 ± 12.69% | 73.86 ± 4.16% |

#### 8.3 Paired ablation: G2 minus G1
Differences are paired by seed and expressed in percentage points (pp).

| Metric | Mean paired change (pp) | Sample SD (pp) | Improved seeds |
| --- | --- | --- | --- |
| AP | -2.48 | 4.86 | 1/3 |
| AUROC | -1.00 | 1.80 | 1/3 |
| balanced_accuracy | +3.33 | 0.72 | 3/3 |
| defect_recall | +2.78 | 9.62 | 2/3 |
| defect_f1 | +9.22 | 11.32 | 3/3 |

G1 improves AP over G0 in all three seeds (mean +2.04 pp). G2 improves fixed-threshold balanced accuracy and defect F1 over G1 in all three seeds but improves AP in just one seed, with mean AP falling by approximately 2.48 pp. Thus, GAN augmentation did not demonstrate consistent incremental ranking performance.

### 9. Detector selection
G1 achieved the highest mean AP (90.00%). Its highest-AP model was seed 123, epoch 8.

| Metric | Selected G1 |
|---|---:|
| Validation AP | 91.19% |
| Validation AUROC | 99.03% |
| Validation-tuned threshold | 0.0036713579 |
| Accuracy at tuned threshold | 96.21% |
| Balanced accuracy at tuned threshold | 97.92% |
| Defect recall at tuned threshold | 100% |
| TN / FP / FN / TP | 115 / 5 / 0 / 12 |
| Cost (5FN + FP) | 5 |

Threshold optimization used the same validation partition and is not a test evaluation; 100% recall means 12/12 validation defects, not guaranteed future recall. The historical frozen Phase 1 model achieved 92.93% AP under a different budget. Do not replace it on the basis of this pilot.

### 10. Deliverables and conclusion
- [Notebook](../../notebooks/VisionGuard_AI_Phase2_GAN.ipynb), [handoff documentation](../../docs/phase2_handoff.md).
- [Nine-run results](all_seed_results.csv), [class comparison](class_by_class_comparison.csv), [ablation](ablation_table.csv), [quality audit and provenance](synthetic_quality_audit.csv), [nearest-neighbor audit](nearest_neighbor_audit.csv), [operating points](optimized_operating_points.csv) and [configuration](phase2_config.json).
- Private handoff: VisionGuard_Phase2_Final_skjqst5x.zip contains generated images, edit masks, synthetic manifest, paired GAN checkpoints, selected experimental detector and reports. Keep these assets outside GitHub.

Limitations: only two accepted scratches, unsuccessful missing-pin synthesis, qualitative audit and limited memorization check, only 12 defective validation boards, short training budget, and repeated seeds on the same validation set. The cleaned notebook was syntax-checked, not rerun after organizational edits. No test performance improvement is claimed.

**Conclusion:** Phase 2 demonstrated controlled GAN defect generation and measured its effect under matched conditions. GAN improved some fixed-threshold performance indicators but not the primary AP selection metric consistently. Ordinary augmentation is preferred within the study; the frozen Phase 1 detector is preserved.
