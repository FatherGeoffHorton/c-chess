"""
model.py — Dual-head chess network (policy + value).

Architecture: ResNet-style conv tower → policy head (4096 logits) + value head (scalar).

Two separate instances are used: one for the midgame, one for the endgame
(endgame = fewer than 9 total pieces).  Both share the same class.

Input shape:  (batch, 18, 8, 8)   — see features.hpp for plane layout
Policy output: (batch, 4096)       — from_sq*64 + to_sq; promotions excluded for now
Value output:  (batch, 1)          — tanh-squashed score from white's perspective
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

POLICY_SIZE = 4096   # 64 from-squares × 64 to-squares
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
        self.conv_in = nn.Sequential(
            nn.Conv2d(18, n_filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(n_filters),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList([ResBlock(n_filters) for _ in range(n_blocks)])

        # Policy head
        self.policy_conv = nn.Conv2d(n_filters, 2, 1, bias=False)
        self.policy_bn   = nn.BatchNorm2d(2)
        self.policy_fc   = nn.Linear(2 * 64, POLICY_SIZE)

        # Value head
        self.value_conv  = nn.Conv2d(n_filters, 1, 1, bias=False)
        self.value_bn    = nn.BatchNorm2d(1)
        self.value_fc1   = nn.Linear(64, 256)
        self.value_fc2   = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor):
        # x: (B, 1152) or (B, 18, 8, 8)
        if x.dim() == 2:
            x = x.view(-1, 18, 8, 8)

        x = self.conv_in(x)
        for block in self.blocks:
            x = block(x)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)
        policy = self.policy_fc(p)

        # Value
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy, value
