# Phase 2 handoff — GAN defect augmentation (VisA PCB1)

## Status and decision
The controlled pilot is complete. Do **not** deploy GAN augmentation on the present evidence. Ordinary photometric augmentation (G1) has the highest mean validation average precision (AP) across three seeds; GAN augmentation (G2) has higher mean defect F1 and balanced accuracy at the fixed threshold of 0.5, but lower AP and AUROC. The frozen Phase 1 detector remains unchanged. The best Phase 2 experimental checkpoint is G1, seed 123, epoch 8 (AP 0.911926). It is not a replacement for the frozen Phase 1 detector by default.

## Dataset contract
Use the existing `data/processed/pcb1_v1` split manifests and the VisA root. Training: 482 normal + 48 defective = 530; validation: 120 normal + 12 defective = 132; test: 402 normal + 40 defective = 442. Training and validation CSV hashes matched Phase 1. Test split metadata and file existence were inspected for integrity, but no test images or masks were used to fit a GAN, generate synthetic images, select a model, or evaluate a detector. Both the target normal board and source defect for each generated candidate came from real training data.

## Generation and review
- Connected components (8-connectivity, minimum five pixels) yielded 138 patches. Native 256×256 crops: 126; native 512×512 crops resized to 256: 12. Preserve the original component masks; condition on a 7×7 elliptical dilation.
- Conditional DCGAN, 30 epochs: visible checkerboard/noise artifacts, weak structure and color fidelity. Rejected for augmentation. Inpainting GAN: U-Net-like generator (7,853,667 parameters), PatchGAN discriminator (2,763,969 parameters), 50 epochs, batch 4, Adam learning rates 0.0002/0.0001, masked L1 weight 100, BCE adversarial loss.
- Actual candidate generation used the **epoch-20 generator**, identified by exact state-dict comparison. The live discriminator matched epoch 50; the private handoff deliberately exports the matched epoch-20 generator/discriminator pair from the same checkpoint. This is not a claim that epoch 20 was formally optimal.
- Resized full-board generation failed to transfer patch scale. Native-size masked template matching compared 0° and 180° orientation. Condition on the expanded mask, composite only over the original component support intersecting it. Restore each full board to its original orientation and 1404×1070 dimensions. Pixels outside the edit support were checked for exact preservation before resizing.
- Eight candidates: two pilot-pass scratches (0000, 0001), four borderline, two rejected. Missing pins were not convincingly removed. The two accepted samples survived visual inspection at 384×384 and the final 512-square letterbox setting. The mask is edit support, not independently established segmentation ground truth.
- Masked-pixel nearest-neighbor search over the 138 training patches located the source reference in both cases (MAE 27.4864 and 26.2042). Neither was an exact masked-pixel copy. This is a limited memorization check, not proof of novelty; the generated defects intentionally reuse source mask geometry. Diversity remains very limited.

## Controlled detector experiments
The original Phase 1 model and code were not modified. Train independent ImageNet-initialized Partial ResNet18 copies with frozen backbone batch-normalization statistics, trainable layer4 and classifier, 512-square orientation-standardized letterboxing and ImageNet normalization. Batch size 16; AdamW (layer4 LR 1e-4, classifier LR 1e-3, weight decay 1e-4); class weights from the original 530 real training samples. Fixed 12-epoch budget (shorter than Phase 1's historical 30-epoch budget), 34 updates per epoch and 408 per run. Seeds 42, 123, 2026. Each arm has 532 example draws per epoch (482 normal, 50 defective), with all real training images included:
- **G0:** real-only, plus two repeated real source-defect examples.
- **G1:** same draws as G0, with mild brightness and gamma transformations.
- **G2:** replace the two repeated defect draws with the two pilot GAN images, keeping G1 transformations.

The duplicates are intentional controls for class composition and training budget, not additional unique real images. All nine runs use the same real validation set and select checkpoints by AP. Precision/recall/F1 are measured at 0.5 for controlled comparisons. Repeated seeds quantify initialization/training variability on the same validation partition, not independent-data confidence intervals.

## Selected operating point
G1 seed 123 epoch 8 was selected by the highest AP within the arm with the highest mean AP. Its validation-tuned threshold is 0.0036713579 using the Phase 1 cost 5×FN + FP: TN=115, FP=5, FN=0, TP=12, cost=5, accuracy 96.21%, balanced accuracy 97.92%. This is a validation-tuned operating point, not independent test performance or a calibrated probability. The historical Phase 1 model has AP 92.93% under a different training budget. Do not replace it on the basis of the current experiment.

## Reproduction and handoff
- Notebook: [VisionGuard_AI_Phase2_GAN.ipynb](../notebooks/VisionGuard_AI_Phase2_GAN.ipynb). The 52 executed research code cells are retained, stripped of execution outputs, grouped by stage, with fresh artifact paths and split-hash checks. The notebook is an experimental record, not an independently rerun production pipeline. Run each section in a fresh GPU Kaggle session; attach the PCB1 and frozen splits inputs, make ImageNet ResNet18 pretrained weights available. Review candidate images again after regeneration rather than reusing historical pass/reject decisions blindly.
- Reports: [Phase 2 results](../reports/phase2/README.md).
- Private delivery: `VisionGuard_Phase2_Final_skjqst5x.zip` contains accepted images/masks, their manifest, the paired epoch-20 GAN checkpoints, the selected G1 checkpoint and results. Request it from the Phase 2 owner. Keep it outside Git. Paths in the synthetic manifest are relative to its pilot directory; do not merge the pilot into the frozen split CSVs.
- Recommended Phase 3 baseline: keep the original frozen Phase 1 detector unless the team formally chooses a different model using validation criteria; no GAN generator is required for inference. Preserve test for the agreed final evaluation.

## Limitations
Only two of eight generated candidates passed the preliminary review; the pilot is not a large-scale class-balance intervention. Visual checks were qualitative, the nearest-neighbor audit pixel-based, and the validation set contains only 12 defective boards. G2 improves some operating metrics but is less consistent in AP across seeds; more synthetic data or a different generator would require a new controlled evaluation. No test performance or generalization improvement is claimed.
