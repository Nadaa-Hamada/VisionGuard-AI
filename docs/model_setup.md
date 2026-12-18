# Run the PCB1 prototype on CPU

Use Python 3.11–3.13 from the repository root in a fresh environment. The Colab run used Python 3.13.18, PyTorch 2.14.1, torchvision 0.29.1, NumPy 2.4.6, Pillow 13.0 and OpenCV 4.14. The requirements list is unpinned. Record your own versions and check for numerical drift.

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_phase1.py -v
```

The tests use synthetic inputs. For actual inference obtain the original private_models.zip from the team owner. Keep it outside the repository. Check its SHA-256 against the following value before extracting.

```text
1022faab1ef4fffbc35e5145c3f29bfbf2e046390d9436b47d5169726e375df9
```

Set the checkpoint path to the extracted checkpoints directory containing pcb1_classifier_v1 and pcb1_unet_balanced_v1. Leave both folder names unchanged. The manifests under experiments/phase1 describe the original Colab packages. The repository code verifies the assets it uses against those manifests and does not execute Python from the archive.

```python
from src.inference.pcb1_inspector import PCB1Inspector
inspector = PCB1Inspector("/path/to/checkpoints")
record, mask = inspector.predict("board.JPG")
print(record)
if mask is not None:
    mask.save("mask.png")
```

Use landscape PCB1 RGB images that letterbox to 512 by 390 valid pixels. The mask PNG matches original image dimensions and orientation. The pixel count is measured before restoring original dimensions. Uncertain orientation returns REVIEW with no score or mask. Invalid geometry raises an exception. Do not turn an exception into PASS.

## Verify the refactor before use

Place the VisA directory containing pcb1 at the raw path. The following reads validation only. It checks the image identities, classifier decisions and mask areas against the original exports. Equal areas alone do not establish pixel equality.

```sh
python -m src.evaluation.evaluate_models --checkpoints /path/to/checkpoints --raw /path/to/VisA
```

Expected counts are in reports/phase1/decision_counts.csv. Investigate discrepancies, particularly the threshold-sensitive anomaly 095.JPG. Preserve the original cut and environment for comparisons.
