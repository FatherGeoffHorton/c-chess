"""
value_features.py — Extract ML value features from a raw board tensor.

Input:  1152-float list from pos.to_tensor() (18 planes × 64 squares)
Output: 871-float numpy array

Layout:
  [0:768]    Piece bitboards — planes 0-11 (White P N B R Q K, Black P N B R Q K)
  [768:772]  Castling flags  — WK WQ BK BQ (one scalar per plane)
  [772]      Side to move    — 1.0=White, 0.0=Black
  [773:837]  En-passant      — plane 17, 64 floats (one-hot on EP square)
  [837:863]  Material thermometer — 26 bits, step 3 points, range [-36, +39]
  [863:871]  Piece-count thermometer — 8 bits, step 4 pieces, thresholds 4..32
"""
from __future__ import annotations
import numpy as np

# Piece point values: P=1, N=3, B=3, R=5, Q=9, K=0
_PVAL = (1, 3, 3, 5, 9, 0)

# Thermometer thresholds (precomputed as float32 arrays for fast comparison)
_MAT_THR = np.arange(-36, 40, 3, dtype=np.float32)   # 26 values: -36,-33,...,+39
_PC_THR  = np.arange(4,  33, 4, dtype=np.float32)    #  8 values:   4,  8,..., 32

FEATURE_SIZE = 768 + 4 + 1 + 64 + len(_MAT_THR) + len(_PC_THR)  # 871

# Module-level buffer — safe for multiprocessing (each process gets its own copy)
_buf = np.zeros(FEATURE_SIZE, dtype=np.float32)


def compute_features(tensor) -> np.ndarray:
    """
    Convert pos.to_tensor() output to the 871-float value feature vector.

    Returns a view into a per-process buffer.  Call .copy() if you need to
    store the result across multiple calls.
    """
    t = np.asarray(tensor, dtype=np.float32)

    # Piece bitboards (planes 0-11, already flat)
    _buf[:768] = t[:768]

    # Castling: one scalar per plane (all squares have the same value)
    _buf[768] = t[12 * 64]
    _buf[769] = t[13 * 64]
    _buf[770] = t[14 * 64]
    _buf[771] = t[15 * 64]

    # Side to move
    _buf[772] = t[16 * 64]

    # En-passant square (one-hot, 64 floats)
    _buf[773:837] = t[17 * 64:18 * 64]

    # Material balance: white points minus black points
    mat = 0.0
    for i, v in enumerate(_PVAL):
        mat += v * (t[i * 64:(i + 1) * 64].sum()
                  - t[(i + 6) * 64:(i + 7) * 64].sum())
    _buf[837:863] = (mat >= _MAT_THR).astype(np.float32)

    # Piece count (all 12 planes)
    pc = int(t[:768].sum())
    _buf[863:871] = (pc >= _PC_THR).astype(np.float32)

    return _buf
