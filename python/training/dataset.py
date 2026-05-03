"""
dataset.py — PyTorch datasets for chess training data.

NPZDataset   — loads .npz chunk files written by data_gen.py (imitation).
ReplayBuffer — in-memory ring buffer for self-play samples.

Both yield (features, policy_target, value_target) tensors.
policy_target is dense float32[4672] expanded from sparse storage.
"""
from __future__ import annotations

import random
from collections import deque
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .move_encoding import POLICY_SIZE


class NPZDataset(Dataset):
    """
    Reads all .npz chunk files in a directory.  Each file stores:
        features    float32[N, 1152]
        value       float32[N]
        policy_idx  int16  [N, n_pv]
        policy_wt   float32[N, n_pv]

    Sparse policy is expanded to a dense float32[4672] vector on access.
    Pass network="midgame" or "endgame" to filter by piece count;
    the piece count is computed from the feature tensor (plane 0-11 sum).
    """

    ENDGAME_THRESHOLD = 9   # mirrors Position.is_endgame()
    BLEND_LO          = 7
    BLEND_HI          = 11

    def __init__(self, data_dir: str | Path, network: str = "midgame"):
        self._network = network
        chunks = sorted(Path(data_dir).glob("chunk_*.npz"))
        if not chunks:
            raise FileNotFoundError(f"No chunk_*.npz files found in {data_dir}")

        features_list, value_list, idx_list, wt_list = [], [], [], []
        for c in chunks:
            d = np.load(c)
            features_list.append(d["features"])
            value_list.append(d["value"])
            idx_list.append(d["policy_idx"])
            wt_list.append(d["policy_wt"])

        self._features = np.concatenate(features_list, axis=0)
        self._value    = np.concatenate(value_list,    axis=0)
        self._p_idx    = np.concatenate(idx_list,      axis=0)
        self._p_wt     = np.concatenate(wt_list,       axis=0)

        # Filter by midgame / endgame using piece-plane sum (planes 0-11)
        piece_counts = self._features[:, :11 * 64].reshape(-1, 11, 64).sum(axis=(1, 2)).astype(int)
        if network == "endgame":
            mask = piece_counts < self.ENDGAME_THRESHOLD
        else:  # midgame
            mask = piece_counts >= self.ENDGAME_THRESHOLD

        self._features = self._features[mask]
        self._value    = self._value[mask]
        self._p_idx    = self._p_idx[mask]
        self._p_wt     = self._p_wt[mask]

    def __len__(self) -> int:
        return len(self._value)

    def __getitem__(self, idx: int):
        features = torch.from_numpy(self._features[idx])
        value    = torch.tensor(self._value[idx])

        # Expand sparse policy to dense
        policy = torch.zeros(POLICY_SIZE, dtype=torch.float32)
        for i_pv in range(self._p_idx.shape[1]):
            pi = int(self._p_idx[idx, i_pv])
            pw = float(self._p_wt[idx, i_pv])
            if pw > 0 and 0 <= pi < POLICY_SIZE:
                policy[pi] += pw

        return features, policy, value


class ReplayBuffer(Dataset):
    """In-memory ring buffer used during self-play training."""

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
