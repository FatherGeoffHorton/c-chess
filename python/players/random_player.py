import random
from .base import Player


class RandomPlayer(Player):
    @property
    def name(self) -> str:
        return "Random"

    def choose_move(self, pos) -> str:
        moves = pos.legal_moves()
        return random.choice(moves) if moves else ""
