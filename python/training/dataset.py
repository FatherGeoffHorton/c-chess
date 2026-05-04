"""
dataset.py — PyTorch datasets for chess training data.

NPZDataset      — loads .npz chunk files written by data_gen.py (imitation).
AugmentedSubset — wraps a slice of NPZDataset with random colour-swap augmentation.
ReplayBuffer    — in-memory ring buffer for self-play samples.

Both NPZDataset and AugmentedSubset yield (features, policy_target, value_target).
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


# ── Colour-swap (vertical rank-flip) augmentation ────────────────────────────
#
# A vertical rank-flip + White/Black colour swap is a valid chess augmentation:
# any position can be viewed from the other side with colours swapped.  It is
# an involution (applying twice returns the original), so the policy remapping
# is simply a numpy gather: new_policy = old_policy[_FLIP_IDX].
#
# Direction remapping (rank-flip negates the rank component of each direction):
#   N(0)↔S(4)   NE(1)↔SE(3)   E(2)=E(2)   SW(5)↔NW(7)   W(6)=W(6)

_QUEEN_DIR_FLIP = [4, 3, 2, 1, 0, 7, 6, 5]  # dir_idx → flipped_dir_idx

# Knight offsets (drank, dfile) indexed 0-7 (see move_encoding.py).
# Flipping rank negates drank; the new offset maps to a different index.
#   (2,1)↔(-2,1): 0↔3   (1,2)↔(-1,2): 1↔2
#   (-2,-1)↔(2,-1): 4↔7  (-1,-2)↔(1,-2): 5↔6
_KNIGHT_FLIP = [3, 2, 1, 0, 7, 6, 5, 4]


def _build_flip_table() -> np.ndarray:
    """
    Precompute policy_index → flipped_policy_index for the colour-swap.
    Underpromotion channels are unchanged (only from_sq moves).
    """
    table = np.empty(POLICY_SIZE, dtype=np.int16)
    for idx in range(POLICY_SIZE):
        from_sq, ch = divmod(idx, 73)
        rank, file  = divmod(from_sq, 8)
        new_from_sq = (7 - rank) * 8 + file
        if ch < 56:                             # queen-like
            dir_idx, dist_m1 = divmod(ch, 7)
            new_ch = _QUEEN_DIR_FLIP[dir_idx] * 7 + dist_m1
        elif ch < 64:                           # knight
            new_ch = 56 + _KNIGHT_FLIP[ch - 56]
        else:                                   # underpromotion — from_sq only
            new_ch = ch
        table[idx] = new_from_sq * 73 + new_ch
    return table


_FLIP_IDX: np.ndarray = _build_flip_table()    # shape (4672,) int16


def _flip_sample(
    features: np.ndarray,   # float32 (1152,)
    policy:   np.ndarray,   # float32 (4672,)
    value:    float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply rank-mirror + colour-swap to one sample."""
    f = features.reshape(18, 8, 8).copy()
    f = f[:, ::-1, :]                               # rank-mirror all planes
    f[:6],  f[6:12] = f[6:12].copy(), f[:6].copy() # swap White↔Black pieces
    f[[12, 14]] = f[[14, 12]].copy()                # swap WK↔BK castling
    f[[13, 15]] = f[[15, 13]].copy()                # swap WQ↔BQ castling
    f[16] = 1.0 - f[16]                             # flip side-to-move
    # plane 17 (EP square) is already rank-mirrored above
    return (
        f.reshape(1152).astype(np.float32),
        policy[_FLIP_IDX],   # involution: gather == scatter for bijections
        -value,              # negate: White's advantage becomes opponent's
    )


# ── NPZDataset ────────────────────────────────────────────────────────────────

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

        # Filter by midgame / endgame using piece-plane sum (planes 0-11, all 12 planes)
        piece_counts = self._features[:, :12 * 64].reshape(-1, 12, 64).sum(axis=(1, 2)).astype(int)
        if network == "endgame":
            mask = piece_counts < self.ENDGAME_THRESHOLD
        else:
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


# ── AugmentedSubset ───────────────────────────────────────────────────────────

class AugmentedSubset(Dataset):
    """
    Wraps a slice of an NPZDataset.  Each call to __getitem__ randomly applies
    the colour-swap augmentation with probability 0.5, effectively doubling the
    diversity of the training set without storing extra data.
    """

    def __init__(self, base: NPZDataset, indices: list[int]):
        self._base    = base
        self._indices = indices

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, i: int):
        features, policy, value = self._base[self._indices[i]]
        if random.random() < 0.5:
            f_np, p_np, v = _flip_sample(
                features.numpy(), policy.numpy(), value.item()
            )
            return (
                torch.from_numpy(f_np),
                torch.from_numpy(p_np),
                torch.tensor(v, dtype=torch.float32),
            )
        return features, policy, value


# ── ReplayBuffer ──────────────────────────────────────────────────────────────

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
