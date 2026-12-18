# Phase 1 handoff · VisA PCB1

[Setup and verification](model_setup.md) · [Results](../reports/phase1/README.md) · [Notebook](../notebooks/VisionGuard_AI_Phase1.ipynb)

Use the existing data/processed/pcb1_v1 manifests. Training has 482 normal and 48 defective images. Validation has 120 normal and 12 defective images. Keep all 442 test records sealed for the agreed final evaluation. Each CSV refers to files under the VisA root. No raw images or weights are included.

## Model contract

The classifier is partial ResNet18 at epoch 12. Its defect score is an uncalibrated class-1 softmax value. The selected rule is score >= 0.00792345218360424. The balanced U-Net uses epoch 15, sigmoid threshold 0.20, 8-connectivity and a minimum of 30 pixels per component. Both use orientation correction, 512-square letterboxing and ImageNet normalization.

A positive classifier decision produces FAIL, including when no region is available. A negative decision with a mask produces REVIEW. A negative decision without a mask produces PASS. This prototype policy requires operator validation. The mask is spatial evidence, and Grad-CAM is only an approximate explanation.

## Next experiments

Keep the frozen baseline unchanged. Fit the GAN on real training data only. Compare independent detector copies trained on real-only, conventional augmentation and verified synthetic augmentation with the same real validation set, model initialization policy and matched compute budgets. Track source image IDs, quality checks, seed, number of updates and uncertainty. Compare classifier scores separately from the review policy. Use the same fixed reference for robustness experiments.

## Optional research entry points

These commands start substantial CPU training. They are unnecessary for inference. Choose new output directories outside the repository. The classifier downloads ImageNet weights on first use. Both recipes use the original orientation templates.

```sh
python -m src.training.train_classifier --raw /path/to/VisA --checkpoints /path/to/checkpoints --output /new/run_classifier
python -m src.training.train_unet --raw /path/to/VisA --checkpoints /path/to/checkpoints --output /new/run_unet
```

The scripts are compact reference implementations for the selected architectures. They save newly trained weights by validation AP or foreground soft Dice. They do not reproduce the full historical sweep, resume logic or threshold selection. The notebook preserves that research history. Its legacy cells use Colab paths, some select CUDA automatically, and some assume earlier session state. Do not use Run all. The standalone modules use CPU.

## Attribution

VisA by Zou et al., SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation (2022). [AWS dataset record](https://registry.opendata.aws/visa/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The team created PCB1 splits and used the supplied annotations for evaluation. Check software and pretrained-weight terms separately before redistribution.
