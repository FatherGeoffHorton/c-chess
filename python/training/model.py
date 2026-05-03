"""
model.py — Dual-head chess network (policy + value).

Architecture: stem conv → 6 residual blocks → policy head + value head.

Two separate instances are used: midgame (≥9 pieces) and endgame (<9 pieces).
Both share this class; the piece-count threshold is handled by the caller.

Input shape:   (batch, 18, 8, 8)  or  (batch, 1152)  — reshaped internally
Policy output: (batch, 4672)  — 8×8×73 AlphaZero encoding (from_sq*73 + channel)
Value output:  (batch, 1)     — tanh-squashed score from White's perspective
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

POLICY_SIZE = 4672   # 64 from-squares × 73 move channels
TENSOR_SIZE = 1152   # 18 × 64; reshape to (18, 8, 8) before the conv tower


class ResBlock(nn.Module):
    def __init__(self, n_filters: int):
        super().__init__()
        self.conv1 = nn.Conv2d(n_filters, n_filters, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(n_filters)
        self.conv2 = nn.Conv2d(n_filters, n_filters, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(n_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x   = F.relu(self.bn1(self.conv1(x)))
        x   = self.bn2(self.conv2(x))
        return F.relu(x + res)


class ChessNet(nn.Module):
    def __init__(self, n_filters: int = 128, n_blocks: int = 6):
        super().__init__()
        self.n_filters = n_filters
        self.n_blocks  = n_blocks

        self.stem = nn.Sequential(
            nn.Conv2d(18, n_filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(n_filters),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([ResBlock(n_filters) for _ in range(n_blocks)])

        # Policy head: 1×1 conv to 73 channels → [B, 73, 8, 8] → reshape [B, 4672]
        self.policy_conv = nn.Conv2d(n_filters, 73, 1, bias=False)
        self.policy_bn   = nn.BatchNorm2d(73)

        # Value head: 1×1 conv → flatten → two FCs → tanh scalar
        self.value_conv  = nn.Conv2d(n_filters, 1, 1, bias=False)
        self.value_bn    = nn.BatchNorm2d(1)
        self.value_fc1   = nn.Linear(64, 64)
        self.value_fc2   = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        # Accept flat (B, 1152) or spatial (B, 18, 8, 8)
        if x.dim() == 2:
            x = x.view(-1, 18, 8, 8)

        x = self.stem(x)
        for block in self.blocks:
            x = block(x)

        # Policy: [B, n_filters, 8, 8] → [B, 73, 8, 8] → [B, 8, 8, 73] → [B, 4672]
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = p.permute(0, 2, 3, 1).reshape(p.size(0), POLICY_SIZE)

        # Value: [B, 1, 8, 8] → flatten [B, 64] → scalar
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy, value
