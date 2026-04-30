from .base import Player


class AlphaBetaPlayer(Player):
    def __init__(self, depth: int = 4):
        self._depth = depth

    @property
    def name(self) -> str:
        return f"AlphaBeta(d={self._depth})"

    def choose_move(self, pos) -> str:
        move, _score, _depth, _nodes = pos.search(self._depth)
        return move
