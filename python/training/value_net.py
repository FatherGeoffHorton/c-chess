"""
value_net.py — 3-layer MLP value network + checkpoint helpers.

Input:  871-float feature vector (value_features.compute_features)
Output: scalar in [-1, 1], White's perspective
"""
from __future__ import annotations

from pathlib import Path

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


def save_checkpoint(net: ValueNet, cycle: int) -> Path:
    """Save to CKPT_DIR/value_cycle{N:04d}.pt and update value_latest.pt."""
    import shutil
    from core.utils import CKPT_DIR
    path = CKPT_DIR / f"value_cycle{cycle:04d}.pt"
    torch.save({"model": net.state_dict(),
                "hidden": list(net.hidden),
                "cycle": cycle}, path)
    shutil.copy2(path, CKPT_DIR / "value_latest.pt")
    return path
