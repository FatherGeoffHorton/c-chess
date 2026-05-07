"""
ml_selfplay.py — ProcessPoolExecutor worker for self-play game collection.

Both sides use MLSearchPlayer loaded from the same checkpoint.
Interface mirrors core/ml_vs_sf.py so both can be used interchangeably.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_player_white = None
_player_black = None


def init_worker(project_root: str, ckpt_path: str, ab_depth: int,
                book_path: str, book_max_ply: int) -> None:
    global _player_white, _player_black
    sys.path.insert(0, project_root)
    sys.path.insert(0, str(Path(project_root) / "python"))
    from players.ml_search_player import MLSearchPlayer
    white = MLSearchPlayer(ckpt_path, depth=ab_depth, device="cpu")
    black = MLSearchPlayer(ckpt_path, depth=ab_depth, device="cpu")
    if book_path:
        from players.book_player import BookPlayer
        white = BookPlayer(white, book_path, max_ply=book_max_ply)
        black = BookPlayer(black, book_path, max_ply=book_max_ply)
    _player_white = white
    _player_black = black


def play_game(game_idx: int, max_moves: int) -> dict:
    """Play one self-play game; return tensors, outcome value (White POV), result string."""
    from engine import Position

    pos = Position()
    _player_white.new_game()
    _player_black.new_game()

    tensors: list = []
    ply = 0
    while not pos.is_terminal() and ply < max_moves:
        player = _player_white if ply % 2 == 0 else _player_black
        uci    = player.choose_move(pos)
        if not uci:
            break
        tensors.append(pos.to_tensor())
        pos.make_move(uci)
        ply += 1

    if pos.is_terminal():
        r     = pos.result()
        value = 0.0 if math.isnan(r) else float(r)
    else:
        value = 0.0

    result_str = "1-0" if value > 0.5 else "0-1" if value < -0.5 else "1/2-1/2"
    return {"tensors": tensors, "value": value,
            "result": result_str, "ml_is_white": (game_idx % 2 == 0)}
