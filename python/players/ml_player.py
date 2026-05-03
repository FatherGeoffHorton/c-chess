"""
ml_player.py — Chess player backed by a trained ChessNet ONNX model.

Uses the policy head to select moves (no alpha-beta search).
Supports optional temperature sampling; temperature=0 → greedy argmax.

Blending: if both mid_onnx and end_onnx are provided, value and policy
outputs are linearly blended based on piece count:
    ≤7 pieces  → pure endgame
    ≥11 pieces → pure midgame
    7–11       → linear interpolation
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .base import Player

_BLEND_LO = 7
_BLEND_HI = 11


def _piece_count(tensor: list[float]) -> int:
    """Count total pieces from a flat 1152-element feature tensor (planes 0-11)."""
    return int(sum(1 for v in tensor[:11 * 64] if v > 0.5))


class MLPlayer(Player):
    """
    Parameters
    ----------
    mid_onnx    Path to the midgame ONNX model.
    end_onnx    Path to the endgame ONNX model (optional; mid_onnx used for all if omitted).
    temperature Sampling temperature.  0 = greedy argmax.
    """

    def __init__(self, mid_onnx: str, end_onnx: str | None = None,
                 temperature: float = 0.0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1

        self._mid  = ort.InferenceSession(mid_onnx,  sess_options=opts)
        self._end  = ort.InferenceSession(end_onnx,  sess_options=opts) if end_onnx else None
        self._temp = temperature

        # Import here to avoid requiring the package at module level
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from training.move_encoding import move_to_index, POLICY_SIZE
        self._move_to_index = move_to_index
        self._policy_size   = POLICY_SIZE

    @property
    def name(self) -> str:
        tag = "MLBlend" if self._end else "ML"
        return f"{tag}(T={self._temp})"

    def _infer(self, session, features: np.ndarray):
        """Run one ONNX inference pass; returns (policy_logits, value)."""
        out = session.run(None, {"features": features})
        return out[0][0], out[1][0, 0]   # policy[4672], value scalar

    def choose_move(self, pos) -> str:
        tensor  = pos.to_tensor()
        feat    = np.array(tensor, dtype=np.float32).reshape(1, -1)
        legal   = pos.legal_moves()

        if not legal:
            return ""

        # Blend midgame / endgame outputs if both models are loaded
        if self._end is not None:
            n_pieces = _piece_count(tensor)
            if n_pieces <= _BLEND_LO:
                w_mid = 0.0
            elif n_pieces >= _BLEND_HI:
                w_mid = 1.0
            else:
                w_mid = (n_pieces - _BLEND_LO) / (_BLEND_HI - _BLEND_LO)
            pol_mid, _ = self._infer(self._mid, feat)
            pol_end, _ = self._infer(self._end, feat)
            policy_logits = w_mid * pol_mid + (1.0 - w_mid) * pol_end
        else:
            policy_logits, _ = self._infer(self._mid, feat)

        # Mask illegal moves
        mask = np.full(self._policy_size, -1e9, dtype=np.float32)
        for uci in legal:
            idx = self._move_to_index(uci)
            if idx is not None:
                mask[idx] = policy_logits[idx]

        # Select move
        if self._temp == 0.0:
            best_idx = int(np.argmax(mask))
        else:
            logits = mask / self._temp
            logits -= logits.max()
            probs   = np.exp(logits)
            probs[probs < 1e-9] = 0.0
            s = probs.sum()
            if s < 1e-9:
                best_idx = int(np.argmax(mask))
            else:
                probs  /= s
                best_idx = int(np.random.choice(self._policy_size, p=probs))

        # Decode back to UCI
        from_sq, channel = divmod(best_idx, 73)
        from_rank, from_file = divmod(from_sq, 8)
        from_name = chr(ord('a') + from_file) + str(from_rank + 1)

        # Find the legal move that matches this policy index
        for uci in legal:
            if self._move_to_index(uci) == best_idx:
                return uci

        # Fallback: return first legal move if decode fails
        return legal[0]
