"""
ml_search_player.py — Alpha-beta player with a PyTorch value network as leaf evaluator.

Loads a ValueNet checkpoint (.pt) directly — no ONNX.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_ROOT   = Path(__file__).resolve().parents[2]
_PYTHON = _ROOT / "python"
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_PYTHON))

from players.base import Player


class MLSearchPlayer(Player):
    def __init__(self, ckpt_path: str, depth: int = 4, time_ms: int = 0,
                 device: str = "cpu"):
        from training.value_features import compute_features, FEATURE_SIZE
        from training.value_net import ValueNet

        self._compute    = compute_features
        self._depth      = depth
        self._time_ms    = time_ms
        self._device     = device
        ckpt_stem        = Path(ckpt_path).stem if ckpt_path else "untrained"
        self._name       = f"ml(d{depth},{ckpt_stem})"

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net  = ValueNet(hidden=tuple(ckpt.get("hidden", (512, 256, 128))))
        net.load_state_dict(ckpt["model"])
        net.to(device).eval()
        self._net = net

        # Pre-allocated input tensor — avoids a new allocation every eval call
        self._x = torch.zeros(1, FEATURE_SIZE, device=device)

    @property
    def name(self) -> str:
        return self._name

    @torch.inference_mode()
    def _eval(self, tensor) -> float:
        feats = self._compute(tensor)
        self._x[0, :] = torch.from_numpy(feats)
        return float(self._net(self._x)[0, 0])

    def choose_move(self, pos) -> str:
        from engine import set_leaf_eval, clear_leaf_eval
        set_leaf_eval(self._eval)
        try:
            uci, _score, _depth, _nodes = pos.search(
                depth=self._depth, time_ms=self._time_ms)
            return uci
        finally:
            clear_leaf_eval()
