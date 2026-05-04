"""
worker.py — Self-play game generation using the C++ alpha-beta engine.

Each worker process runs complete games via pos.search(depth), recording every
position as a training sample.  No MCTS, no policy sampling — the alpha-beta
move choice is the policy target (one-hot) and the game outcome is the value
target.

Sample dict:
    features   float32[1152]  board tensor
    policy     float32[4672]  one-hot on the chosen move
    value      float32        game outcome from White's POV (1/-1/0)
    is_endgame bool           piece count < ENDGAME_THRESHOLD
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
_ENDGAME_THRESHOLD = 9


def _worker_init() -> None:
    """Initializer for ProcessPoolExecutor workers: set up import paths."""
    sys.path.insert(0, _PROJECT_ROOT)
    sys.path.insert(0, str(Path(_PROJECT_ROOT) / "python"))


def _play_one_game(depth: int, max_moves: int) -> list[dict]:
    """
    Play one self-play game at the given alpha-beta depth.
    Returns a list of sample dicts; called inside a worker process.
    """
    from engine import chess_engine                    # C++ module
    from training.move_encoding import move_to_index   # 8×8×73 encoding

    pos     = chess_engine.Position()
    history: list[tuple[np.ndarray, np.ndarray, bool]] = []

    for _ in range(max_moves):
        if pos.is_terminal():
            break

        tensor = np.array(pos.to_tensor(), dtype=np.float32)
        result = pos.search(depth=depth)
        uci    = result[0]

        policy    = np.zeros(4672, dtype=np.float32)
        move_idx  = move_to_index(uci)
        if move_idx is not None:
            policy[move_idx] = 1.0

        # piece count from planes 0-11 (White P-K, Black P-K)
        piece_count = int(tensor[:12 * 64].sum())
        history.append((tensor, policy, piece_count < _ENDGAME_THRESHOLD))

        pos.make_move(uci)

    outcome = pos.result() if pos.is_terminal() else 0.0
    if math.isnan(outcome):
        outcome = 0.0

    return [
        {
            "features":   t,
            "policy":     p,
            "value":      np.float32(outcome),
            "is_endgame": eg,
        }
        for t, p, eg in history
    ]
