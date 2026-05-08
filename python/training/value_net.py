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


def train_value_steps(net: "ValueNet", opt, all_samples: list,
                      steps: int, batch_size: int, device: str) -> float:
    """Run `steps` gradient steps; return average MSE loss (nan if too few samples)."""
    import numpy as np
    import torch.nn.functional as F

    if len(all_samples) < batch_size:
        return float("nan")

    feats_np = np.stack([s[0] for s in all_samples])
    vals_np  = np.array([s[1] for s in all_samples], dtype=np.float32)
    n        = len(all_samples)

    net.train()
    total_loss = 0.0
    for _ in range(steps):
        idx     = np.random.randint(0, n, batch_size)
        feats_t = torch.from_numpy(feats_np[idx]).to(device)
        vals_t  = torch.from_numpy(vals_np[idx]).to(device)
        pred    = net(feats_t).squeeze(-1)
        loss    = F.mse_loss(pred, vals_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
    net.eval()
    return total_loss / steps


def load_checkpoint(path: "str | Path", device: str) -> "tuple[ValueNet, int]":
    """Load a ValueNet checkpoint; return (net, cycle)."""
    data = torch.load(path, map_location=device, weights_only=True)
    net  = ValueNet(hidden=tuple(data.get("hidden", (512, 256, 128)))).to(device)
    net.load_state_dict(data["model"])
    net.eval()
    return net, int(data.get("cycle", 0))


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
