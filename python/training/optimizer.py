"""
optimizer.py — Optimizer and LR-scheduler setup.
"""
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from .model import ChessNet


def make_optimizer(model: ChessNet, lr: float = 1e-3,
                   weight_decay: float = 1e-4) -> optim.Adam:
    return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def make_scheduler(optimizer: optim.Optimizer,
                   total_steps: int) -> CosineAnnealingLR:
    return CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
