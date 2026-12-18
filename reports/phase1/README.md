# PCB1 validation results

The original Colab evaluation covered 132 validation boards. No test metrics are reported. Partial ResNet18 flagged 12/12 defective and 7/120 normal boards. The 95% exact recall interval was 73.54% to 100%. Its AP advantage over the custom CNN was 3.41 percentage points, with a paired bootstrap interval of −9.36 to +16.79 points. This does not establish superiority. Thresholds were tuned on this same small split.

![Validation ROC and precision-recall curves](figures/roc_pr.png)

[Classifier comparison](classification_results.csv) · [Confusion matrices](figures/confusion.png) · [Operating points](figures/performance.png)

The plots use saved predictions. The CPU reload changed one decision each for HOG-SVM, custom CNN and frozen ResNet18 near their cutoffs. Cost is 5 × FN + FP. The CPU benchmark used one thread, batch one, five warmups and 132 images, decoding through score without Drive I/O. Incremental memory is sampled process RSS peak minus pre-load baseline on 12 images, including runtime overhead.

[Segmentation comparison](segmentation_results.csv) · [System decisions](decision_counts.csv)

Balanced sampling increased batches per epoch from 67 to 81. Dice and IoU average the 12 defective boards. Precision and recall pool pixels. The selected U-Net overlapped 10 defects and missed 070.JPG and 078.JPG. Grad-CAM peaks were inside the annotation in only 1 of 12 defects.

The integrated policy passed 103 normal boards, referred 10 normal boards and failed 7 normal and all 12 defective boards. Review added workload without catching another defect here. These are PCB1 validation observations, not deployment guarantees.
