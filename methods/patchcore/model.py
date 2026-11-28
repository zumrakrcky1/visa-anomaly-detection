"""PatchCore model ve memory bank şablonu."""

import torch
import torch.nn as nn


class PatchCoreModel(nn.Module):
    """Pretrained CNN + Coreset Memory Bank tabanlı PatchCore şablonu."""

    def __init__(self, backbone_name: str = "wide_resnet50_2"):
        super().__init__()
        self.backbone_name = backbone_name
        # TODO: Pretrained backbone, patch embedding ve coreset subsampling buraya eklenecek.

    def forward(self, x: torch.Tensor):
        raise NotImplementedError("PatchCore feature extraction henüz implemente edilmedi.")
