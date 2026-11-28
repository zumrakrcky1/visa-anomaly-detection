"""PaDiM model tanımı ve özellik çıkarımı şablonu."""

import torch
import torch.nn as nn


class PaDiMModel(nn.Module):
    """Pretrained CNN (örn. ResNet18 / WideResNet50) tabanlı PaDiM şablonu."""

    def __init__(self, backbone_name: str = "resnet18"):
        super().__init__()
        self.backbone_name = backbone_name
        # TODO: Pretrained backbone ve katman hook'ları buraya eklenecek.

    def forward(self, x: torch.Tensor):
        raise NotImplementedError("PaDiM feature extraction henüz implemente edilmedi.")
