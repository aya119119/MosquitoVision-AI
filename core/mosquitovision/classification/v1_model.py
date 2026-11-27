import torch.nn as nn


class MosquitoCNN(nn.Module):
    """Visual AI Baseline V1 network (FROZEN). Same architecture as in the original training notebook."""

    def __init__(self, num_classes=3, channels=(32, 64, 128), dropout=0.5, use_bn=False):
        super().__init__()
        layers, in_c = [], 3
        for out_c in channels:
            layers.append(nn.Conv2d(in_c, out_c, kernel_size=3, padding=1))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=False))
            layers.append(nn.MaxPool2d(2))
            in_c = out_c
        self.features = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_c, num_classes))

    def forward(self, x):
        return self.classifier(self.gap(self.features(x)))
