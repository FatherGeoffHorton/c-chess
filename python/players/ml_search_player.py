"""
ml_search_player.py — Alpha-beta player using a trained value head as the
leaf evaluator instead of the built-in heuristic.

The value head output (tanh(cp/600), White's POV) is registered as a C++
callback via set_leaf_eval(); the full search structure (TT, killers, NMP,
LMR, aspiration windows) is unchanged.  clear_leaf_eval() is always called
in finally so the heuristic is restored if another search follows.

Inference acceleration (tried in order, first available wins):
  CoreMLExecutionProvider  — Apple Neural Engine (macOS/Apple Silicon)
  CPUExecutionProvider     — fallback

The feature buffer is pre-allocated and reused to avoid per-call allocation.
A warm-up inference is run in __init__ so CoreML compilation does not add
latency to the first move of the first game.
"""
from __future__ import annotations

import numpy as np

from .base import Player

_BLEND_LO = 7
_BLEND_HI = 11

_FEAT_SIZE = 1152


def _make_session(model_path: str):
    import onnxruntime as ort

    available  = ort.get_available_providers()
    providers  = []
    if "CoreMLExecutionProvider" in available:
        providers.append("CoreMLExecutionProvider")
    providers.append("CPUExecutionProvider")

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.log_severity_level   = 3   # suppress warnings

    sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    active = sess.get_providers()
    print(f"  ORT providers for {model_path}: {active}")
    return sess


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
        self._mid   = _make_session(mid_onnx)
        self._end   = _make_session(end_onnx) if end_onnx else None
        self._depth = depth
        self._time  = time_ms

        # Pre-allocated feature buffer — avoids np.array() allocation per call
        self._feat = np.zeros((1, _FEAT_SIZE), dtype=np.float32)

        # Warm up: CoreML compiles the model on first inference; do it now
        # so the first game move isn't penalised.
        dummy = [0.0] * _FEAT_SIZE
        self._eval(dummy)
        if self._end:
            self._eval_end(dummy)

    @property
    def name(self) -> str:
        tag    = "MLBlend" if self._end else "ML"
        suffix = f"t{self._time}ms" if self._time else f"d{self._depth}"
        return f"{tag}({suffix})"

    def _run(self, session, feat: np.ndarray) -> float:
        return float(session.run(None, {"features": feat})[1][0, 0])

    def _eval(self, tensor: list) -> float:
        """Leaf evaluator — pure midgame model."""
        self._feat[0, :] = tensor
        return self._run(self._mid, self._feat)

    def _eval_end(self, tensor: list) -> float:
        """Leaf evaluator — pure endgame model."""
        self._feat[0, :] = tensor
        return self._run(self._end, self._feat)

    def _eval_blend(self, tensor: list) -> float:
        """Leaf evaluator — blended mid/end based on piece count."""
        self._feat[0, :] = tensor
        n_pieces = int(self._feat[0, :12 * 64].sum())
        if n_pieces <= _BLEND_LO:
            return self._run(self._end, self._feat)
        if n_pieces >= _BLEND_HI:
            return self._run(self._mid, self._feat)
        w = (n_pieces - _BLEND_LO) / (_BLEND_HI - _BLEND_LO)
        return w * self._run(self._mid, self._feat) + (1.0 - w) * self._run(self._end, self._feat)

    def choose_move(self, pos) -> str:
        from engine import set_leaf_eval, clear_leaf_eval
        cb = self._eval_blend if self._end else self._eval
        set_leaf_eval(cb)
        try:
            uci, _score, _depth, _nodes = pos.search(
                depth=self._depth, time_ms=self._time)
            return uci
        finally:
            clear_leaf_eval()
