"""
ml_search_player.py — Alpha-beta player using a trained value head as the
leaf evaluator instead of the built-in heuristic.

The value head output (tanh(cp/600), White's POV) is registered as a C++
callback via set_leaf_eval(); the full search structure (TT, killers, NMP,
LMR, aspiration windows) is unchanged.  clear_leaf_eval() is always called
in finally so the heuristic is restored if another search follows.
"""
from __future__ import annotations

import numpy as np

from .base import Player

_BLEND_LO = 7
_BLEND_HI = 11


class MLSearchPlayer(Player):
    """
    Parameters
    ----------
    mid_onnx   Path to midgame ONNX model.
    end_onnx   Path to endgame ONNX model (optional; mid used for all if omitted).
    depth      Alpha-beta search depth (passed to pos.search()).
    time_ms    Time budget in ms; 0 = depth-only.
    """

    def __init__(self, mid_onnx: str, end_onnx: str | None = None,
                 depth: int = 4, time_ms: int = 0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1

        self._mid    = ort.InferenceSession(mid_onnx,  sess_options=opts)
        self._end    = ort.InferenceSession(end_onnx,  sess_options=opts) if end_onnx else None
        self._depth  = depth
        self._time   = time_ms

    @property
    def name(self) -> str:
        tag    = "MLBlend" if self._end else "ML"
        suffix = f"t{self._time}ms" if self._time else f"d{self._depth}"
        return f"{tag}({suffix})"

    def _eval(self, tensor: list) -> float:
        """Leaf evaluator callback: receives 1152-float board tensor, returns value in [-1,1]."""
        feat = np.array(tensor, dtype=np.float32).reshape(1, -1)
        if self._end is not None:
            n_pieces = int(feat[0, :12 * 64].sum())
            if n_pieces <= _BLEND_LO:
                w_mid = 0.0
            elif n_pieces >= _BLEND_HI:
                w_mid = 1.0
            else:
                w_mid = (n_pieces - _BLEND_LO) / (_BLEND_HI - _BLEND_LO)
            val_mid = float(self._mid.run(None, {"features": feat})[1][0, 0])
            val_end = float(self._end.run(None, {"features": feat})[1][0, 0])
            return w_mid * val_mid + (1.0 - w_mid) * val_end
        return float(self._mid.run(None, {"features": feat})[1][0, 0])

    def choose_move(self, pos) -> str:
        from engine import set_leaf_eval, clear_leaf_eval
        set_leaf_eval(self._eval)
        try:
            uci, _score, _depth, _nodes = pos.search(
                depth=self._depth, time_ms=self._time)
            return uci
        finally:
            clear_leaf_eval()
