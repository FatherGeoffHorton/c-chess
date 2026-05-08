"""
sf_eval_worker.py — Per-game Stockfish worker for SF-eval training.

Each play_game() call creates and owns its Stockfish subprocess, tearing it
down in a finally block.  No global state or initializer — avoids
BrokenProcessPool from shared initializer failures.
"""
from __future__ import annotations

import math
import re
import subprocess


def _sf_send(proc, cmd: str) -> None:
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()


def _sf_wait(proc, token: str) -> None:
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Stockfish process ended unexpectedly")
        if token in line:
            return


def _launch_sf(elo: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        ["stockfish"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, bufsize=1,
    )
    _sf_send(proc, "uci")
    _sf_wait(proc, "uciok")
    if elo > 0:
        _sf_send(proc, "setoption name UCI_LimitStrength value true")
        _sf_send(proc, f"setoption name UCI_Elo value {elo}")
    _sf_send(proc, "ucinewgame")
    _sf_send(proc, "isready")
    _sf_wait(proc, "readyok")
    return proc


def play_game(game_idx: int, max_moves: int,
              sf_elo: int, sf_time_ms: int, label_scale: int,
              book_path: str, book_max_ply: int) -> dict:
    """Play one SF-vs-SF game; return raw_samples: list of (tensor, label) pairs.

    label = tanh(score_cp / label_scale) from White's POV.
    """
    import sys
    from pathlib import Path
    # Ensure engine importable when called from a worker process
    _root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_root))
    sys.path.insert(0, str(_root / "python"))

    from engine import Position

    book = None
    if book_path:
        from core.opening_book import OpeningBook
        book = OpeningBook(book_path)

    proc = _launch_sf(sf_elo)
    try:
        pos    = Position()
        played: list[str] = []
        ply    = 0

        if book is not None:
            while ply < book_max_ply:
                mv = book.probe(pos.hash())
                if not mv:
                    break
                pos.make_move(mv)
                played.append(mv)
                ply += 1

        raw_samples: list[tuple] = []

        while not pos.is_terminal() and ply < max_moves:
            pos_cmd = ("position startpos moves " + " ".join(played)
                       if played else "position startpos")
            _sf_send(proc, pos_cmd)
            _sf_send(proc, f"go movetime {sf_time_ms}")

            score_cp = 0
            move     = None
            while True:
                line = proc.stdout.readline().strip()
                if not line:
                    continue
                if line.startswith("info"):
                    m = re.search(r"score cp (-?\d+)", line)
                    if m:
                        score_cp = int(m.group(1))
                    m2 = re.search(r"score mate (-?\d+)", line)
                    if m2:
                        score_cp = 30000 if int(m2.group(1)) > 0 else -30000
                elif line.startswith("bestmove"):
                    parts = line.split()
                    mv    = parts[1] if len(parts) > 1 else "(none)"
                    move  = None if mv == "(none)" else mv
                    break

            if move is None:
                break

            tensor   = pos.to_tensor()
            stm_sign = 1 if ply % 2 == 0 else -1
            label    = float(stm_sign * math.tanh(score_cp / label_scale))
            raw_samples.append((tensor, label))

            pos.make_move(move)
            played.append(move)
            ply += 1

    finally:
        try:
            _sf_send(proc, "quit")
            proc.wait(timeout=3)
        except Exception:
            proc.terminate()

    return {"raw_samples": raw_samples}
