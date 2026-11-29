"""U-Net for one mosquito per crop, with a ResNet-34 encoder (ImageNet weights).

U-Net idea: an encoder shrinks the picture and learns WHAT is in it; a decoder grows it back and decides WHERE,
reusing the encoder's higher-resolution layers ("skip connections") so that thin legs are not lost.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)        # ImageNet, expected by the pretrained encoder


def block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs),
                         nn.ReLU(inplace=True),
                         nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs),
                         nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Input: (batch, 3, H, W) normalised RGB. Output: (batch, 1, H, W) logits; above 0 means mosquito."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        e = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(e.conv1, e.bn1, e.relu)                      # 1/2 size, 64 channels
        self.pool = e.maxpool
        self.layers = nn.ModuleList([e.layer1, e.layer2, e.layer3, e.layer4])  # 1/4 .. 1/32
        self.up = nn.ModuleList([block(512 + 256, 256), block(256 + 128, 128), block(128 + 64, 64),
                                 block(64 + 64, 64)])
        self.head = nn.Sequential(block(64 + 3, 32), nn.Conv2d(32, 1, 1))      # full size, with the input again

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.stem(x)]
        y = self.pool(skips[0])
        for layer in self.layers:
            y = layer(y)
            skips.append(y)
        y = skips.pop()
        for up in self.up:
            skip = skips.pop()
            y = up(torch.cat([F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([y, x], 1))


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy (every pixel) plus soft Dice (overlap), so that the small mosquito area is not ignored."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    dice = (2 * (p * target).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + (1 - dice.mean())
