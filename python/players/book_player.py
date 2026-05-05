"""
book_player.py — Wraps any Player with Polyglot opening book moves.

Uses the book for up to max_ply half-moves, then delegates to the inner
player.  Falls back to the inner player immediately if the position is
not in the book.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from players.base import Player


class BookPlayer(Player):
    def __init__(self, inner: Player, book_path: str, max_ply: int = 20):
        from core.opening_book import OpeningBook
        self._inner   = inner
        self._book    = OpeningBook(book_path)
        self._max_ply = max_ply
        self._ply     = 0

    @property
    def name(self) -> str:
        return self._inner.name

    def new_game(self) -> None:
        self._ply = 0
        self._inner.new_game()

    def choose_move(self, pos) -> str:
        if self._ply < self._max_ply:
            move = self._book.probe(pos.hash())
            self._ply += 1
            if move:
                return move
        else:
            self._ply += 1
        return self._inner.choose_move(pos)

    def close(self) -> None:
        self._inner.close()
