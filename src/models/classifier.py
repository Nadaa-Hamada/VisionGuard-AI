import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class PartialResNet18(nn.Module):

    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        for param in self.backbone.parameters():
            param.requires_grad = False
        for p in self.backbone.layer4.parameters():
            p.requires_grad = True
        self.classifier = nn.Linear(num_features, num_classes)
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)
