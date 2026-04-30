"""
rollout.py — Random rollout for quick value estimation during data collection.
"""
import random
from python.engine import Position


def random_rollout(pos: Position, max_moves: int = 200) -> float:
    """
    Play random moves from the given position and return the outcome
    (1.0 = white wins, -1.0 = black wins, 0.0 = draw).
    Position is restored after the rollout.
    """
    moves_made = 0
    while not pos.is_terminal() and moves_made < max_moves:
        legal = pos.legal_moves()
        pos.make_move(random.choice(legal))
        moves_made += 1

    import math
    outcome = pos.result() if pos.is_terminal() else 0.0
    if math.isnan(outcome):
        outcome = 0.0

    for _ in range(moves_made):
        pos.unmake_move()

    return outcome
