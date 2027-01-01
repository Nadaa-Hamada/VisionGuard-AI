# VisionGuard AI --- Phase 3: Adversarial Attacks

## Overview

Phase 3 evaluates the vulnerability of the original Phase 1 PCB defect
classifier to adversarial perturbations. The experiments use the VisA
`pcb1` subset and apply two gradient-based attacks:

-   Fast Gradient Sign Method (FGSM)
-   Projected Gradient Descent (PGD)

The purpose is to measure how small, deliberately generated input
perturbations affect the model's defect predictions and classification
performance.

## Notebook

-   `VisionGuard_AI_Phase3_v2.ipynb`

Run the notebook in Google Colab. The project uses Google Drive for
storing the dataset, checkpoints, and experiment outputs.

## Dataset

Dataset subset: **VisA --- pcb1**

Expected image folders:

``` text
VisionGuard-AI-main/
└── VisionGuard-AI-main/
    └── Dataset/
        └── VisA/
            └── pcb1/
                └── Data/
                    └── Images/
                        ├── Anomaly/
                        └── Normal/
```

Class mapping:

  Class                   Label
  --------------------- -------
  Normal                      0
  Defective / Anomaly         1

The preserved test set contains 442 images:

-   402 normal images
-   40 defective images

The test split is kept unchanged for evaluation.

## Model Under Evaluation

Phase 3 evaluates the original Phase 1 classifier using its saved
checkpoint:

``` text
pcb1_classifier_v1/
├── best_model.pt
└── classifier.py
```

The model uses a ResNet18-based backbone with a binary classification
head. Its original decision threshold is:

``` text
0.00792345218360424
```

A sample is classified as defective when its defect score is greater
than or equal to this threshold.

## Preprocessing

The evaluation follows the preprocessing used by the classifier:

1.  Standardize image orientation.
2.  Resize while preserving aspect ratio and pad to a `512 × 512` image.
3.  Convert the image to RGB.
4.  Normalize using ImageNet statistics:
    -   Mean: `[0.485, 0.456, 0.406]`
    -   Standard deviation: `[0.229, 0.224, 0.225]`

It is important to use the same preprocessing for clean and adversarial
inputs.

## Attack Configuration

### FGSM

FGSM generates an adversarial example using one gradient-based update.

Epsilon values:

``` text
[0.0, 0.001, 0.003, 0.005, 0.01, 0.02]
```

The epsilon values are applied in the input pixel space. The attack uses
one step and does not use a random start.

### PGD

PGD iteratively updates the input and projects the perturbation back
into the allowed epsilon range.

Configuration:

  Parameter                                   Value
  ------------------- -----------------------------
  Epsilon values        `0.001, 0.003, 0.005, 0.01`
  Iterations                                     10
  Step size (alpha)                          0.0005
  Random start                              Enabled
  Random seed                                    42

The attacks are evaluated on the original Phase 1 model.

## Evaluation Metrics

The notebook reports classification metrics including:

-   Accuracy
-   Balanced accuracy
-   Defect recall
-   Precision
-   F1-score
-   ROC-AUC

The experiments also calculate Attack Success Rate (ASR). ASR is
computed over samples that were correctly classified by the model on
clean inputs. An attack is successful when it changes a clean-correct
prediction into an incorrect prediction.

## Main Results

Clean test performance:

  Metric                   Clean
  ------------------- ----------
  Accuracy              0.947964
  Balanced accuracy     0.960137
  Defect recall         0.975000
  Precision             0.639344
  F1-score              0.772277
  ROC-AUC               0.995025

Selected adversarial results:

  Attack             Epsilon   Accuracy   Defect recall    ROC-AUC      ASR
  -------- ----------------- ---------- --------------- ---------- --------
  FGSM                 0.001   0.226244           0.450   0.232090   0.7613
  FGSM       0.003 and above   0.000000           0.000        ---   1.0000
  PGD                  0.001   0.056561           0.300   0.065361   0.9403
  PGD        0.003 and above   0.000000           0.000        ---   1.0000

`—` means a value is not listed here; use the experiment CSV for the
exact recorded value.

## Results and Output Files

The Phase 3 results are stored under:

``` text
Phase3_Results/
├── FGSM_Results.csv
├── PGD_Results.csv
├── PGD_Reproducibility.csv
└── FGSM_vs_PGD_Comparison.csv
```

The experiment also produces sample-level prediction outputs. Keep the
CSV files together with the notebook so that the reported results can be
checked and reproduced.

## Interpretation

The original classifier is highly sensitive to the tested adversarial
perturbations. At epsilon `0.001`, both attacks cause a substantial
reduction in performance, and PGD is more damaging than FGSM. At epsilon
`0.003` and above, the reported test accuracy falls to zero.

These results indicate that strong clean-test performance does not by
itself guarantee robustness against adversarial inputs.

## Reproducibility Notes

-   Run the notebook with the correct Google Drive project directory
    mounted.
-   Confirm that the Phase 1 checkpoint and preprocessing code are
    available.
-   Preserve the original test split.
-   Keep the attack parameters and random seed unchanged when
    reproducing the reported experiments.
-   Do not compare results produced with different preprocessing,
    thresholds, or test splits as if they were the same experiment.
