# VisionGuard AI --- Phase 4: Adversarial Defense

## Overview

Phase 4 investigates whether adversarial training can improve the
robustness of the original Phase 1 PCB defect classifier.

The defense uses mixed adversarial training. Each training batch
combines clean samples with adversarial samples generated using FGSM and
PGD. The defended model is then evaluated on clean and adversarial test
inputs and compared with the original Phase 1 model.

## Notebook

-   `VisionGuard_AI_Phase4_Adversarial_Defense.ipynb`

Run the notebook in Google Colab. The project uses Google Drive to
access the dataset and save model checkpoints and evaluation outputs.

## Dataset and Split

Dataset subset: **VisA --- pcb1**

Class mapping:

  Class                   Label
  --------------------- -------
  Normal                      0
  Defective / Anomaly         1

The existing split is preserved:

  Split          Total   Normal   Defective
  ------------ ------- -------- -----------
  Training         530      482          48
  Validation       132      120          12
  Test             442      402          40

The official test split is not randomly regenerated for Phase 4. It is
retained for comparison with the earlier evaluation.

## Starting Model

The defended model is initialized from the Phase 1 classifier
checkpoint:

``` text
pcb1_classifier_v1/best_model.pt
```

The model is copied before fine-tuning, so the original Phase 1
checkpoint remains the baseline.

The ResNet18-based backbone and binary classification head are retained.
The `backbone.layer4` and classifier head are trainable; the other
parameters are frozen. Batch-normalization layers are kept in evaluation
mode.

## Adversarial Training Configuration

Mixed training uses approximately equal portions of:

-   Clean samples
-   FGSM adversarial samples
-   PGD adversarial samples

Attack settings used during training:

  Parameter              FGSM      PGD
  ------------------- ------- --------
  Epsilon               0.001    0.001
  Iterations                1        5
  Step size (alpha)       ---   0.0002
  Random start             No      Yes

Training configuration:

  Parameter                     Value
  -------------------------- --------
  Epochs                           10
  Batch size                        8
  Random seed                      42
  Optimizer                     AdamW
  Backbone learning rate       0.0001
  Classifier learning rate      0.001
  Weight decay                 0.0001

The checkpoint is selected using clean validation loss.

## Checkpoint

The selected checkpoint is:

``` text
Phase4_Adversarial_Defense/
└── checkpoints/
    ├── defended_phase1_best.pt
    └── defended_phase1_latest.pt
```

The best checkpoint was selected at epoch 10:

-   Best validation loss: `0.05743296671778697`

## Decision Threshold

The defended model uses a threshold selected from validation predictions
by minimizing the cost:

``` text
Cost = 5 × FN + FP
```

The threshold selection prioritizes lower missed-defect cost, with
recall and accuracy used as tie-break criteria.

Defended threshold:

``` text
0.12178642302751541
```

The original model retains its original threshold:

``` text
0.00792345218360424
```

Each model is evaluated using its own selected threshold.

## Clean Test Comparison

  Metric                Original Phase 1   Defended Phase 4
  ------------------- ------------------ ------------------
  Threshold                       0.0079             0.1218
  Accuracy                        0.9480             0.9729
  Balanced accuracy               0.9601             0.9738
  Precision                       0.6393             0.7800
  Defect recall                   0.9750             0.9750
  F1-score                        0.7723             0.8667
  ROC-AUC                         0.9950             0.9963
  Average precision               0.9646             0.9637
  False positives                     22                 11
  False negatives                      1                  1

The defended model improves clean accuracy and reduces false positives
while maintaining the same defect recall on the test set.

## Adversarial Evaluation

Both the original and defended models are evaluated using white-box
attacks. Each model's own gradients are used to generate its adversarial
inputs.

Evaluation settings:

-   FGSM: one step.
-   PGD: 10 iterations, alpha `0.0005`, random start enabled, seed `42`.
-   FGSM epsilon values: `0.001, 0.002, 0.003, 0.005, 0.01, 0.02`.
-   PGD epsilon values: `0.001, 0.002, 0.003, 0.005, 0.01`.

The `0.002` epsilon evaluation is included in the Phase 4 comparison.

### Defended model --- selected results

  --------------------------------------------------------------------------
  Attack         Epsilon     Accuracy     Balanced       Defect          ASR
                                          accuracy       recall 
  --------- ------------ ------------ ------------ ------------ ------------
  FGSM             0.001       0.7715       0.7280        0.675       0.2070

  FGSM             0.002       0.4729       0.4738        0.475       0.5140

  FGSM             0.003       0.1742       0.2308        0.300       0.8209

  FGSM             0.005       0.0136       0.0637        0.125       0.9860

  FGSM             0.010       0.0045       0.0250        0.050       0.9953

  PGD              0.001       0.6742       0.6295        0.575       0.3070

  PGD              0.002       0.0769       0.1549        0.250       0.9209

  PGD              0.003       0.0045       0.0250        0.050       0.9953

  PGD              0.005       0.0023       0.0125        0.025       0.9977

  PGD              0.010       0.0000          ---        0.000       1.0000
  --------------------------------------------------------------------------

ASR is calculated over samples correctly classified by each model on
clean inputs. The original model has 419 clean-correct samples; the
defended model has 430.

## Results and Output Files

The main Phase 4 output structure is:

``` text
Phase4_Adversarial_Defense/
├── checkpoints/
│   ├── defended_phase1_best.pt
│   └── defended_phase1_latest.pt
├── results/
│   ├── clean_test_comparison.csv
│   └── phase4_adversarial_test_results.csv
└── reports/
    └── defense_config.json
```

The adversarial results CSV includes the additional epsilon `0.002`
evaluation. Use the saved CSV files as the source of truth when
preparing final tables.

## Interpretation

Mixed adversarial training improves the defended model's robustness at
the smaller tested perturbation levels compared with the original Phase
1 model. The improvement is visible at epsilon `0.001` and `0.002`,
particularly for FGSM.

However, robustness decreases as epsilon increases. PGD remains
especially challenging: the defended model's accuracy is very low at
epsilon `0.002` and reaches zero at epsilon `0.01`.

Therefore, the defense improves robustness but does not eliminate
adversarial vulnerability.

## Limitations

-   The training split is imbalanced, with substantially more normal
    than defective images.
-   The checkpoint is selected using clean validation loss, not
    adversarial validation loss.
-   The validation set contains only 12 defective images, so the
    selected decision threshold may be sensitive to a small number of
    samples.
-   The evaluation uses white-box attacks generated separately for each
    model.
-   Results depend on the exact preprocessing, thresholds, attack
    settings, and preserved test split.

## Reproducibility Notes

-   Mount Google Drive and verify the project paths before running the
    notebook.
-   Keep the original Phase 1 checkpoint unchanged.
-   Use the same preserved train, validation, and test split.
-   Keep the training seed, optimizer settings, attack parameters, and
    preprocessing unchanged when reproducing the experiment.
-   Use the saved CSV files to verify reported metrics.
