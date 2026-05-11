"""
ml_vs_sf.py — ProcessPoolExecutor worker for ML-vs-Stockfish game collection.

Usage:
    from core.ml_vs_sf import init_worker, play_game

    pool = ProcessPoolExecutor(
        initializer=init_worker,
        initargs=(project_root, ckpt_path, ab_depth,
                  sf_elo, sf_time_ms, book_path, book_max_ply),
    )
    result = pool.submit(play_game, game_idx, max_moves).result()
    # result: {"tensors": list, "value": float, "result": str, "ml_is_white": bool}
    # tensors: one raw 1152-float tensor per ply (from the side-to-move's perspective)
"""
from __future__ import annotations

import atexit
import math
import sys
from pathlib import Path

_worker_agent = None
_worker_sf    = None


def _cleanup_sf() -> None:
    global _worker_sf
    if _worker_sf is not None:
        try:
            _worker_sf.close()
        except Exception:
            pass
        _worker_sf = None


def init_worker(project_root: str, ckpt_path: str, ab_depth: int,
                sf_elo: int, sf_time_ms: int,
                book_path: str, book_max_ply: int) -> None:
    global _worker_agent, _worker_sf
    sys.path.insert(0, project_root)
    sys.path.insert(0, str(Path(project_root) / "python"))
    from players.ml_search_player import MLSearchPlayer
    from players.stockfish_player import StockfishPlayer
    agent = MLSearchPlayer(ckpt_path, depth=ab_depth, device="cpu")
    if book_path:
        from players.book_player import BookPlayer
        agent = BookPlayer(agent, book_path, max_ply=book_max_ply)
    _worker_agent = agent
    _worker_sf    = StockfishPlayer(elo=sf_elo, time_ms=sf_time_ms)
    atexit.register(_cleanup_sf)


def play_game(game_idx: int, max_moves: int) -> dict:
    """Play one ML-vs-SF game; return tensors, outcome value, result string."""
    from engine import Position

    pos = Position()
    if game_idx % 2 == 0:
        white, black = _worker_agent, _worker_sf
    else:
        white, black = _worker_sf, _worker_agent

    white.new_game()
    black.new_game()

    tensors: list = []
    ply = 0
    while not pos.is_terminal() and ply < max_moves:
        player = white if ply % 2 == 0 else black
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

    result_str  = "1-0" if value > 0.5 else "0-1" if value < -0.5 else "1/2-1/2"
    ml_is_white = (game_idx % 2 == 0)
    return {"tensors": tensors, "value": value,
            "result": result_str, "ml_is_white": ml_is_white}
