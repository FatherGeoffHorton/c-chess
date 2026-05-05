#!/usr/bin/env python3
"""
run_match.py — Run a match between two agents and record the results.

Supported agents: random, alphabeta, stockfish
Colors alternate every game so each player gets equal time as White.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

# Allow `python python/scripts/run_match.py` from project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config_tui import run_config_tui
from core.utils import LOG_DIR, CONFIG_DIR, ensure_dirs

# ── Config ────────────────────────────────────────────────────────────────────

CONFIG_FILE = CONFIG_DIR / "run_match.json"

DEFAULTS: dict = {
    "player_a":   "ml",
    "player_b":   "stockfish",
    "n_games":    10,
    "ab_depth":   4,
    "sf_elo":     1500,
    "sf_time_ms": 100,
    "ckpt":          "models/checkpoints/value_latest.pt",
    "book":          "gm2001.bin",
    "book_max_ply":  20,
    "pgn_out":       "logs/match.pgn",
}

FIELDS = [
    ("player_a",      "Player A  (random / alphabeta / stockfish / ml)", "str"),
    ("player_b",      "Player B  (random / alphabeta / stockfish / ml)", "str"),
    ("n_games",       "Number of games",                                  "int"),
    ("ab_depth",      "Alpha-beta depth  (also used for ml)",             "int"),
    ("sf_elo",        "Stockfish ELO  (0 = unlimited)",                   "int"),
    ("sf_time_ms",    "Stockfish ms per move",                            "int"),
    ("ckpt",          "ML ValueNet checkpoint  (.pt)",                    "opt_path"),
    ("book",          "Opening book  (.bin, blank = none)",               "opt_path"),
    ("book_max_ply",  "Max plies to use book",                            "int"),
    ("pgn_out",       "PGN output path",                                  "str"),
]

# ── Player factory ────────────────────────────────────────────────────────────

def make_player(kind: str, cfg: dict):
    from players import AlphaBetaPlayer, RandomPlayer, StockfishPlayer

    kind = kind.strip().lower()
    if kind == "random":
        p = RandomPlayer()
    elif kind == "alphabeta":
        p = AlphaBetaPlayer(depth=cfg["ab_depth"])
    elif kind == "stockfish":
        return StockfishPlayer(elo=cfg["sf_elo"], time_ms=cfg["sf_time_ms"])
    elif kind == "ml":
        from players.ml_search_player import MLSearchPlayer
        p = MLSearchPlayer(cfg["ckpt"], depth=cfg["ab_depth"])
    else:
        raise ValueError(f"Unknown player kind: {kind!r}  (use: random / alphabeta / stockfish / ml)")

    if cfg.get("book"):
        from players.book_player import BookPlayer
        p = BookPlayer(p, cfg["book"], max_ply=int(cfg.get("book_max_ply", 20)))
    return p

# ── Game runner ───────────────────────────────────────────────────────────────

MAX_PLIES = 400   # ~200 full moves; claim draw if exceeded

def play_game(white, black, pos_cls) -> dict:
    """
    Play one game. Returns a dict with keys:
      white, black, result ("1-0" / "0-1" / "1/2-1/2"), moves_san, plies, duration_s
    """
    pos = pos_cls()
    white.new_game()
    black.new_game()

    moves_san: list[str] = []
    t0 = time.time()
    ply = 0

    while not pos.is_terminal() and ply < MAX_PLIES:
        player = white if ply % 2 == 0 else black
        uci = player.choose_move(pos)
        if not uci:
            break
        san = pos.move_to_san(uci)
        pos.make_move(uci)
        moves_san.append(san)
        ply += 1

    # Determine result
    if pos.is_terminal():
        r = pos.result()
        if math.isnan(r):
            result = "1/2-1/2"       # shouldn't happen, but be safe
        elif r > 0:
            result = "1-0"
        elif r < 0:
            result = "0-1"
        else:
            result = "1/2-1/2"
    else:
        result = "1/2-1/2"           # exceeded move limit

    return {
        "white":      white.name,
        "black":      black.name,
        "result":     result,
        "moves_san":  moves_san,
        "plies":      ply,
        "duration_s": time.time() - t0,
    }

# ── PGN formatter ─────────────────────────────────────────────────────────────

def game_to_pgn(game: dict, game_num: int) -> str:
    today = date.today().strftime("%Y.%m.%d")
    lines = [
        f'[Event "Match"]',
        f'[Site "Local"]',
        f'[Date "{today}"]',
        f'[Round "{game_num}"]',
        f'[White "{game["white"]}"]',
        f'[Black "{game["black"]}"]',
        f'[Result "{game["result"]}"]',
        "",
    ]
    tokens: list[str] = []
    for i, san in enumerate(game["moves_san"]):
        if i % 2 == 0:
            tokens.append(f"{i // 2 + 1}.")
        tokens.append(san)
    tokens.append(game["result"])

    # Wrap at ~80 chars
    line, pgn_lines = "", []
    for tok in tokens:
        if line and len(line) + 1 + len(tok) > 79:
            pgn_lines.append(line)
            line = tok
        else:
            line = (line + " " + tok).strip()
    if line:
        pgn_lines.append(line)

    lines += pgn_lines
    lines.append("")
    return "\n".join(lines) + "\n"

# ── Match runner ──────────────────────────────────────────────────────────────

def run_match(cfg: dict) -> None:
    from engine import Position

    player_a = make_player(cfg["player_a"], cfg)
    player_b = make_player(cfg["player_b"], cfg)

    pgn_path = Path(cfg["pgn_out"])
    pgn_path.parent.mkdir(parents=True, exist_ok=True)

    csv_path = LOG_DIR / f"match_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    n = cfg["n_games"]
    wins_a = draws = wins_b = 0

    print(f"\n{'─'*69}")
    print(f"  {player_a.name}  vs  {player_b.name}")
    print(f"  {n} games  ·  alternating colors")
    print(f"{'─'*69}")
    print(f"  {'Game':>4}  {'White':<28} {'Black':<28} {'Result':<8}  {'Plies':>5}  {'Time':>7}  {'Score A':>8}")
    print(f"{'─'*69}")

    csv_rows: list[dict] = []
    pgn_text = ""

    try:
        for g in range(n):
            # Alternate colors
            if g % 2 == 0:
                white, black = player_a, player_b
            else:
                white, black = player_b, player_a

            game = play_game(white, black, Position)
            result = game["result"]

            # Score from A's perspective
            if result == "1-0":
                score_a = 1.0 if white is player_a else 0.0
            elif result == "0-1":
                score_a = 0.0 if white is player_a else 1.0
            else:
                score_a = 0.5

            if score_a == 1.0:
                wins_a += 1
            elif score_a == 0.0:
                wins_b += 1
            else:
                draws += 1

            total = wins_a + draws + wins_b
            pts_a = wins_a + 0.5 * draws
            score_str = f"{pts_a:.1f}/{total}"

            elapsed = game["duration_s"]
            time_str = f"{elapsed:.1f}s" if elapsed < 60 else f"{int(elapsed)//60}m{int(elapsed)%60:02d}s"
            print(f"  {g+1:>4}  {white.name:<28} {black.name:<28} {result:<8}  "
                  f"{game['plies']:>5}  {time_str:>7}  {score_str:>8}")

            pgn_text += game_to_pgn(game, g + 1)

            csv_rows.append({
                "game":       g + 1,
                "white":      game["white"],
                "black":      game["black"],
                "result":     result,
                "score_a":    score_a,
                "plies":      game["plies"],
                "duration_s": f"{game['duration_s']:.2f}",
            })

    finally:
        player_a.close()
        player_b.close()

    # Write PGN
    pgn_path.write_text(pgn_text)

    # Write CSV
    if csv_rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    total = wins_a + draws + wins_b
    pts_a = wins_a + 0.5 * draws
    print(f"{'─'*69}")
    print(f"  Final:  {player_a.name} {pts_a:.1f} — {total - pts_a:.1f} {player_b.name}")
    print(f"  W/D/L for A:  {wins_a}/{draws}/{wins_b}")
    print(f"  PGN → {pgn_path}")
    print(f"  CSV → {csv_path}")
    print()

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ensure_dirs()

    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))

    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    run_match(cfg)


if __name__ == "__main__":
    main()
