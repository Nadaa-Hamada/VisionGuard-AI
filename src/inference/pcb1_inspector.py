"""PCB1 batch-one CPU inference. Only load project-approved model assets."""
from pathlib import Path
import hashlib
import json
import torch
import numpy as np
from PIL import Image
from src.data.preprocessing import detect_orientation_from_image, preprocess_image
from src.models.classifier import PartialResNet18
from src.models.unet import LightweightUNet, filter_mask

ROOT = Path(__file__).resolve().parents[2] / "experiments/phase1"
CLS, SEG = "pcb1_classifier_v1", "pcb1_unet_balanced_v1"


def route(label, pixels):
    if label is None:
        return "REVIEW", "uncertain_orientation"
    if label:
        return "FAIL", "defect_localized" if pixels else "defect_without_location"
    return ("REVIEW", "mask_only") if pixels else ("PASS", "no_defect_flag")


def asset(root, version, filename):
    kind = "classification" if version == CLS else "segmentation"
    hashes = json.loads((ROOT / kind / "sha256.json").read_text())
    path = Path(root) / version / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[filename]:
        raise ValueError(f"Unexpected asset checksum: {path}")
    return path


def templates(root, version=CLS):
    with np.load(asset(root, version, "pcb_orientation_templates.npz"), allow_pickle=False) as z:
        return z["upright_template"], z["inverted_template"]


def load(root, version, model):
    file = asset(root, version, "best_model.pt")
    checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()


class PCB1Inspector:
    def __init__(self, checkpoints):
        self.templates = templates(checkpoints)
        if not all(np.array_equal(a,b) for a,b in zip(self.templates, templates(checkpoints, SEG))):
            raise ValueError("Orientation templates differ")
        self.classifier = load(checkpoints, CLS, PartialResNet18())
        self.segmenter = load(checkpoints, SEG, LightweightUNet())
        config = json.loads((ROOT / "classification/model_config.json").read_text())
        self.threshold = float(config["decision"]["primary_threshold"])
        if self.threshold != 0.00792345218360424:
            raise ValueError("Unexpected classifier threshold")

    @torch.inference_mode()
    def predict(self, image):
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            with Image.open(image) as im:
                rgb = im.convert("RGB")
        w,h = rgb.size
        if round(h*512/w) != 390:
            raise ValueError("Expected a landscape PCB1 image with a 512 x 390 valid region")
        direction, margin = detect_orientation_from_image(rgb, *self.templates)
        info = dict(classifier=CLS, segmenter=SEG, threshold=self.threshold,
                    orientation=direction, orientation_margin=float(margin))
        if direction == "Uncertain":
            return dict(info, decision="REVIEW", reason="uncertain_orientation",
                        prediction=None, defect_score=None, mask_pixels=None), None
        if direction == "Inverted":
            rgb = rgb.transpose(Image.Transpose.ROTATE_180)
        x = preprocess_image(rgb)[None]
        score = float(self.classifier(x).softmax(1)[0,1])
        prob = self.segmenter(x).sigmoid()[0,0,61:451].numpy()
        if not np.isfinite(score) or not np.isfinite(prob).all():
            raise ValueError("Nonfinite output")
        mask = filter_mask(prob)
        label, pixels = int(score >= self.threshold), int(mask.sum())
        action, reason = route(label, pixels)
        original = Image.fromarray(mask.astype("uint8")*255).resize((w,h), Image.Resampling.NEAREST)
        if direction == "Inverted":
            original = original.transpose(Image.Transpose.ROTATE_180)
        return dict(info, decision=action, reason=reason, prediction=label,
                    defect_score=score, mask_pixels=pixels), original
