"""
value_net.py — 3-layer MLP value network.

Input:  871-float feature vector (value_features.compute_features)
Output: scalar in [-1, 1], White's perspective
"""
import torch
import torch.nn as nn

from .value_features import FEATURE_SIZE


class ValueNet(nn.Module):
    def __init__(self, hidden: tuple[int, ...] = (512, 256, 128)):
        super().__init__()
        self.hidden = hidden
        layers: list[nn.Module] = []
        prev = FEATURE_SIZE
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, 1), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # [B, 1]
