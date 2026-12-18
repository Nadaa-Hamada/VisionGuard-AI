import math, torch
import numpy as np
from torch.utils.data import Sampler
import torch.nn.functional as F
UNET_DICE_WEIGHT = 5.0
class BalancedPCBBatchSampler(Sampler):

    def __init__(self, labels, seed=42):
        labels = np.asarray(labels)
        self.normal = torch.tensor(np.flatnonzero(labels == 0))
        self.defective = torch.tensor(np.flatnonzero(labels == 1))
        self.seed = seed
        self.epoch = 0
        self.normal_per_batch = 6
        self.defective_per_batch = 2

    def __len__(self):
        return math.ceil(len(self.normal) / self.normal_per_batch)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        normal_indices = self.normal[torch.randperm(len(self.normal), generator=g)]
        required_defects = len(self) * self.defective_per_batch
        defective_indices = []
        while len(defective_indices) < required_defects:
            shuffled = self.defective[torch.randperm(len(self.defective), generator=g)]
            defective_indices.extend(shuffled.tolist())
        for i in range(len(self)):
            normals = normal_indices[i * 6:(i + 1) * 6].tolist()
            defects = defective_indices[i * 2:(i + 1) * 2]
            batch = normals + defects
            order = torch.randperm(len(batch), generator=g).tolist()
            yield [batch[j] for j in order]
def valid_image_region(tensor):
    return tensor[:, :, 61:451, :]

def segmentation_loss(logits, masks):
    logits = valid_image_region(logits)
    masks = valid_image_region(masks)
    bce = F.binary_cross_entropy_with_logits(logits, masks, reduction='none').mean(dim=(1, 2, 3))
    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * masks).sum(dim=(1, 2, 3))
    denominator = probabilities.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
    soft_dice = (2 * intersection + 1e-06) / (denominator + 1e-06)
    positive_images = masks.sum(dim=(1, 2, 3)) > 0
    foreground_loss = torch.where(positive_images, 1 - soft_dice, torch.zeros_like(soft_dice))
    loss = (bce + UNET_DICE_WEIGHT * foreground_loss).mean()
    return (loss, soft_dice, positive_images)

if __name__ == "__main__":
    from src.training.phase1 import train
    train(seg=True)
