"""
rollout.py — Random rollout for quick value estimation (utility only).
Not used in the main self-play loop; kept for experiments.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import chess_engine


def random_rollout(pos: chess_engine.Position, max_moves: int = 200) -> float:
    """
    Play random moves from pos and return the outcome
    (1.0 = White wins, -1.0 = Black wins, 0.0 = draw/incomplete).
    Position is restored after the rollout.
    """
    moves_made = 0
    while not pos.is_terminal() and moves_made < max_moves:
        legal = pos.legal_moves()
        pos.make_move(random.choice(legal))
        moves_made += 1

    outcome = pos.result() if pos.is_terminal() else 0.0
    if math.isnan(outcome):
        outcome = 0.0

    for _ in range(moves_made):
        pos.unmake_move()

    return outcome
