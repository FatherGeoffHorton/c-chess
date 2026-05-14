#!/usr/bin/env python3
"""
run_match.py — Run a match between two agents and record the results.

Supported agents: random, alphabeta, stockfish, ml
Colors alternate every game so each player gets equal time as White.
Games run in parallel across multiple processes.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))

from core.config_tui import run_config_tui
from core.utils import LOG_DIR, CONFIG_DIR, ensure_dirs, kill_pool

# ── Config ────────────────────────────────────────────────────────────────────

CONFIG_FILE = CONFIG_DIR / "run_match.json"

DEFAULTS: dict = {
    "player_a":    "ml",
    "player_b":    "stockfish",
    "n_games":     10,
    "ab_depth_a":  4,
    "ab_depth_b":  4,
    "sf_elo":      1500,
    "sf_time_ms":  100,
    "ckpt_a":      "models/checkpoints/value_latest.pt",
    "ckpt_b":      "models/checkpoints/value_latest.pt",
    "book":        "gm2001.bin",
    "book_max_ply": 20,
    "pgn_out":     "logs/match.pgn",
    "n_workers":   0,
    "tb_path":     "",
}

FIELDS = [
    ("player_a",     "Player A  (random / alphabeta / stockfish / ml)", "str"),
    ("player_b",     "Player B  (random / alphabeta / stockfish / ml)", "str"),
    ("n_games",      "Number of games",                                  "int"),
    ("ab_depth_a",   "Player A depth  (alphabeta / ml)",                 "int"),
    ("ab_depth_b",   "Player B depth  (alphabeta / ml)",                 "int"),
    ("sf_elo",       "Stockfish ELO  (0 = unlimited)",                   "int"),
    ("sf_time_ms",   "Stockfish ms per move",                            "int"),
    ("ckpt_a",       "Player A checkpoint  (.pt, ml only)",              "opt_path"),
    ("ckpt_b",       "Player B checkpoint  (.pt, ml only)",              "opt_path"),
    ("book",         "Opening book  (.bin, blank = none)",               "opt_path"),
    ("book_max_ply", "Max plies to use book",                            "int"),
    ("pgn_out",      "PGN output path",                                  "str"),
    ("n_workers",    "Parallel workers  (0 = auto)",                     "int"),
    ("tb_path",      "Syzygy tablebase directory  (blank = off)",        "opt_path"),
]

MAX_PLIES = 200

# ── Worker ────────────────────────────────────────────────────────────────────

_g_player_a = None
_g_player_b = None


def _init_worker(project_root: str, cfg_json: str) -> None:
    global _g_player_a, _g_player_b
    sys.path.insert(0, project_root)
    sys.path.insert(0, str(Path(project_root) / "python"))
    cfg = json.loads(cfg_json)
    tb_path = cfg.get("tb_path", "")
    if tb_path:
        from engine import syzygy_init
        syzygy_init(tb_path)
    _g_player_a = make_player(cfg["player_a"], cfg, int(cfg["ab_depth_a"]), cfg.get("ckpt_a", ""))
    _g_player_b = make_player(cfg["player_b"], cfg, int(cfg["ab_depth_b"]), cfg.get("ckpt_b", ""))


def _play_game_worker(game_idx: int) -> dict:
    from engine import Position
    white, black = (_g_player_a, _g_player_b) if game_idx % 2 == 0 else (_g_player_b, _g_player_a)
    result = play_game(white, black, Position)
    result["game_idx"]   = game_idx
    result["a_is_white"] = (game_idx % 2 == 0)
    return result


# ── Player factory ────────────────────────────────────────────────────────────

def make_player(kind: str, cfg: dict, depth: int = 4, ckpt: str = ""):
    from players import AlphaBetaPlayer, RandomPlayer, StockfishPlayer

    kind = kind.strip().lower()
    if kind == "random":
        p = RandomPlayer()
    elif kind == "alphabeta":
        p = AlphaBetaPlayer(depth=depth)
    elif kind == "stockfish":
        return StockfishPlayer(elo=cfg["sf_elo"], time_ms=cfg["sf_time_ms"])
    elif kind == "ml":
        from players.ml_search_player import MLSearchPlayer
        p = MLSearchPlayer(ckpt, depth=depth)
    else:
        raise ValueError(f"Unknown player kind: {kind!r}  (use: random / alphabeta / stockfish / ml)")

    if cfg.get("book"):
        from players.book_player import BookPlayer
        p = BookPlayer(p, cfg["book"], max_ply=int(cfg.get("book_max_ply", 20)))
    return p

# ── Game runner ───────────────────────────────────────────────────────────────

def play_game(white, black, pos_cls) -> dict:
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

    if pos.is_terminal():
        r = pos.result()
        if math.isnan(r):
            result = "1/2-1/2"
        elif r > 0:
            result = "1-0"
        elif r < 0:
            result = "0-1"
        else:
            result = "1/2-1/2"
    else:
        result = "1/2-1/2"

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
    n         = int(cfg["n_games"])
    n_workers = int(cfg.get("n_workers", 0)) or min(4, os.cpu_count() or 2, n)
    n_workers = min(n_workers, n)

    pgn_path = Path(cfg["pgn_out"])
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = LOG_DIR / f"match_{time.strftime('%Y%m%d_%H%M%S')}.csv"

    # Resolve relative paths before passing to workers
    cfg_w = dict(cfg)
    for key in ("ckpt_a", "ckpt_b", "book", "tb_path"):
        val = cfg_w.get(key, "")
        if val and not Path(val).is_absolute():
            full = _PROJECT_ROOT / val
            cfg_w[key] = str(full) if full.exists() else ("" if key in ("book", "tb_path") else val)

    W = 72
    print(f"\n{'─'*W}")
    print(f"  {cfg['player_a']}  vs  {cfg['player_b']}  ·  {n} games  ·  {n_workers} workers")
    print(f"{'─'*W}")
    print(f"  {'#':>4}  {'White':<26} {'Black':<26} {'Result':<8}  {'Plies':>5}  {'Time':>6}")
    print(f"{'─'*W}")

    wins_a = draws = wins_b = 0
    results:  dict[int, dict] = {}
    csv_rows: list[dict]      = []
    name_a = name_b = ""

    try:
        ctx  = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx,
                                   initializer=_init_worker,
                                   initargs=(str(_PROJECT_ROOT), json.dumps(cfg_w)))
        futs = {pool.submit(_play_game_worker, i): i for i in range(n)}
        try:
            for fut in as_completed(futs):
                try:
                    game = fut.result()
                except Exception as e:
                    print(f"  [worker error: {e}]", flush=True)
                    continue

                game_idx   = game["game_idx"]
                a_is_white = game["a_is_white"]
                result     = game["result"]
                results[game_idx] = game

                if not name_a:
                    name_a = game["white"] if a_is_white else game["black"]
                    name_b = game["black"] if a_is_white else game["white"]

                if result == "1-0":
                    score_a = 1.0 if a_is_white else 0.0
                elif result == "0-1":
                    score_a = 0.0 if a_is_white else 1.0
                else:
                    score_a = 0.5

                if   score_a == 1.0: wins_a += 1
                elif score_a == 0.0: wins_b += 1
                else:                draws  += 1

                elapsed  = game["duration_s"]
                time_str = f"{elapsed:.1f}s" if elapsed < 60 else f"{int(elapsed)//60}m{int(elapsed)%60:02d}s"
                print(f"  {game_idx+1:>4}  {game['white']:<26} {game['black']:<26} {result:<8}  "
                      f"{game['plies']:>5}  {time_str:>6}", flush=True)

                csv_rows.append({
                    "game":       game_idx + 1,
                    "white":      game["white"],
                    "black":      game["black"],
                    "result":     result,
                    "score_a":    score_a,
                    "plies":      game["plies"],
                    "duration_s": f"{game['duration_s']:.2f}",
                })
        except KeyboardInterrupt:
            kill_pool(pool)
            raise
        finally:
            pool.shutdown(wait=False)

    except KeyboardInterrupt:
        print("\n  Interrupted.")

    # Write PGN in game order
    pgn_text = ""
    for i in sorted(results):
        pgn_text += game_to_pgn(results[i], i + 1)
    pgn_path.write_text(pgn_text)

    # Write CSV sorted by game number
    csv_rows.sort(key=lambda r: r["game"])
    if csv_rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    total = wins_a + draws + wins_b
    pts_a = wins_a + 0.5 * draws
    na = name_a or cfg["player_a"]
    nb = name_b or cfg["player_b"]
    print(f"{'─'*W}")
    print(f"  Final:  {na} {pts_a:.1f} — {total - pts_a:.1f} {nb}")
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
