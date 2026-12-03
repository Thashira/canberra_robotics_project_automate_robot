import torch
from torch import nn 
from torchvision.models import resnet18

class VisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = resnet18(weights=None)
        self.output_dim=self.backbone.fc.in_features
        self.backbone.fc=nn.Identity()

    def forward(self,images):
        return self.backbone(images)


