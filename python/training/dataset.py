"""
dataset.py — Replay buffer for self-play / imitation data.

Each sample is a tuple:
    tensor       : np.ndarray  shape (1152,)   float32 board features
    policy_target: np.ndarray  shape (4096,)   float32 move probability distribution
    value_target : float                        game outcome from white's POV
"""
from __future__ import annotations

import random
from collections import deque
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class ReplayBuffer(Dataset):
    def __init__(self, max_size: int = 500_000):
        self._buf: deque[tuple] = deque(maxlen=max_size)

    def push(self, tensor: np.ndarray, policy: np.ndarray, value: float):
        self._buf.append((tensor, policy, np.float32(value)))

    def push_many(self, samples: Sequence[tuple]):
        for s in samples:
            self.push(*s)

    def __len__(self) -> int:
        return len(self._buf)

    def __getitem__(self, idx: int):
        tensor, policy, value = self._buf[idx]
        return (
            torch.from_numpy(tensor),
            torch.from_numpy(policy),
            torch.tensor(value),
        )

    def sample(self, n: int) -> list[tuple]:
        return random.sample(list(self._buf), min(n, len(self._buf)))
