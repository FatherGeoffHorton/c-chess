#!/usr/bin/env python3
"""
run_elo_estimate.py — Estimate an agent's ELO via a parallel Stockfish gauntlet.

Plays N games per Stockfish ELO level using multiple worker processes, then
interpolates where the agent's score crosses 50% to produce a performance rating.

Formula:  agent_elo ≈ sf_elo + 400 × log10(score / (1 − score))
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Resolve project root regardless of where the script is invoked from
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "python"))

from core.config_tui import run_config_tui
from core.utils import CONFIG_DIR, ensure_dirs

# ── Config ────────────────────────────────────────────────────────────────────

CONFIG_FILE = CONFIG_DIR / "run_elo_estimate.json"

DEFAULTS: dict = {
    "agent":           "alphabeta",
    "ab_depth":        4,
    "sf_time_ms":      100,
    "games_per_level": 20,
    "sf_elo_levels":   "1320,1400,1500,1600,1800",
    "n_workers":       0,   # 0 = auto (cpu_count)
}

FIELDS = [
    ("agent",           "Agent  (random / alphabeta)",              "str"),
    ("ab_depth",        "Alpha-beta depth",                         "int"),
    ("sf_time_ms",      "Stockfish ms per move",                    "int"),
    ("games_per_level", "Games per ELO level",                      "int"),
    ("sf_elo_levels",   "Stockfish ELO levels  (comma-separated)",  "str"),
    ("n_workers",       "Parallel workers  (0 = auto)",             "int"),
]

# ── ELO math ──────────────────────────────────────────────────────────────────

def _perf_rating(sf_elo: int, score: float) -> float | None:
    if score <= 0.0 or score >= 1.0:
        return None
    return sf_elo + 400.0 * math.log10(score / (1.0 - score))


def _interpolate_elo(levels: list[int], scores: list[float]) -> float | None:
    for i in range(len(levels) - 1):
        s_lo, s_hi = scores[i], scores[i + 1]
        if (s_lo >= 0.5) != (s_hi >= 0.5):
            t = (0.5 - s_lo) / (s_hi - s_lo)
            return levels[i] + t * (levels[i + 1] - levels[i])
    return None

# ── Worker (runs in a child process) ─────────────────────────────────────────

def _game_worker(project_root: str, agent_kind: str, ab_depth: int,
                 sf_elo: int, sf_time_ms: int, game_idx: int) -> float:
    """
    Plays one game and returns the agent's score (1.0 / 0.5 / 0.0).
    Runs in a subprocess; sets up its own sys.path and engine imports.
    """
    sys.path.insert(0, project_root)
    sys.path.insert(0, str(Path(project_root) / "python"))

    from engine import Position
    from players import AlphaBetaPlayer, RandomPlayer, StockfishPlayer
    from scripts.run_match import play_game

    if agent_kind == "random":
        agent = RandomPlayer()
    else:
        agent = AlphaBetaPlayer(depth=ab_depth)

    sf = StockfishPlayer(elo=sf_elo, time_ms=sf_time_ms)
    try:
        white, black = (agent, sf) if game_idx % 2 == 0 else (sf, agent)
        game = play_game(white, black, Position)
        result = game["result"]
        if result == "1-0":
            return 1.0 if white is agent else 0.0
        if result == "0-1":
            return 0.0 if white is agent else 1.0
        return 0.5
    finally:
        sf.close()

# ── HUD helpers ───────────────────────────────────────────────────────────────

_BAR = 20   # bar width in characters

def _hud(sf_elo: int, n: int, w: int, d: int, l: int, t0: float) -> None:
    played   = w + d + l
    score    = (w + 0.5 * d) / played if played else 0.0
    elapsed  = time.time() - t0
    t_str    = f"{int(elapsed)//60}m{int(elapsed)%60:02d}s" if elapsed >= 60 else f"{elapsed:.0f}s"
    filled   = round(played / n * _BAR) if n else 0
    bar      = "█" * filled + "░" * (_BAR - filled)
    print(f"\r  SF {sf_elo}  {played:>3}/{n}"
          f"  W:{w} D:{d} L:{l}  {score:.3f}"
          f"  [{bar}]  {t_str}   ",
          end="", flush=True)


def _summary_row(sf_elo: int, w: int, d: int, l: int,
                 t0: float, note: str = "") -> None:
    """Overwrite the live HUD line with a permanent summary row."""
    played  = w + d + l
    score   = (w + 0.5 * d) / played if played else 0.0
    perf    = _perf_rating(sf_elo, score)
    elapsed = time.time() - t0
    t_str   = f"{int(elapsed)//60}m{int(elapsed)%60:02d}s" if elapsed >= 60 else f"{elapsed:.0f}s"
    perf_s  = f"{perf:.0f}" if perf is not None else "N/A"
    tag     = f"  {note}" if note else ""
    print(f"\r  {sf_elo:>6}  {w:>4}  {d:>4}  {l:>4}  {score:.3f}  {perf_s:>8}  {t_str:>6}{tag}"
          + " " * 10)   # blank out any leftover HUD chars

# ── Level runner ──────────────────────────────────────────────────────────────

def _run_level(sf_elo: int, n: int, workers: int, cfg: dict) -> tuple[float, int, int, int, str]:
    """
    Play up to n games in parallel.  Returns (score, W, D, L, stop_reason).
    stop_reason: "done" | "early_pass" | "early_fail"
    """
    root = str(_PROJECT_ROOT)
    worker_args = [
        (root, cfg["agent"], cfg["ab_depth"], sf_elo, cfg["sf_time_ms"], g)
        for g in range(n)
    ]

    w = d = l = 0
    stop_reason = "done"
    t0 = time.time()
    _hud(sf_elo, n, w, d, l, t0)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_game_worker, *args): i for i, args in enumerate(worker_args)}
        try:
            for future in as_completed(futures):
                pts = future.result()
                if pts == 1.0:
                    w += 1
                elif pts == 0.0:
                    l += 1
                else:
                    d += 1

                _hud(sf_elo, n, w, d, l, t0)

                played    = w + d + l
                remaining = n - played
                pts_acc   = w + 0.5 * d

                # Early-termination checks
                if pts_acc + remaining < n / 2:
                    stop_reason = "early_fail"
                    for f in futures:
                        f.cancel()
                    break
                if pts_acc > n / 2:
                    stop_reason = "early_pass"
                    for f in futures:
                        f.cancel()
                    break
        except KeyboardInterrupt:
            for f in futures:
                f.cancel()
            raise

    played = w + d + l
    score  = (w + 0.5 * d) / played if played else 0.0
    _summary_row(sf_elo, w, d, l, t0,
                 note="(early pass)" if stop_reason == "early_pass"
                      else "(early fail)" if stop_reason == "early_fail"
                      else "")
    print()
    return score, w, d, l, stop_reason

# ── Main ──────────────────────────────────────────────────────────────────────

def run_elo_estimate(cfg: dict) -> None:
    levels = sorted({int(x.strip()) for x in cfg["sf_elo_levels"].split(",") if x.strip()})
    n      = cfg["games_per_level"]

    SF_MIN = 1320
    levels = sorted({max(lv, SF_MIN) for lv in levels})

    auto_workers = os.cpu_count() or 2
    workers = int(cfg["n_workers"]) or auto_workers
    workers = min(workers, n)   # never more workers than games

    print(f"\n{'─'*62}")
    print(f"  ELO gauntlet:  {cfg['agent']}  vs  Stockfish")
    print(f"  {n} games/level  ·  {len(levels)} levels  ·  {workers} workers")
    print(f"{'─'*62}")
    print(f"  {'SF ELO':>6}  {'W':>4}  {'D':>4}  {'L':>4}  {'Score':>5}  {'Perf ELO':>8}  {'Time':>6}")
    print(f"{'─'*62}")

    all_scores: list[float] = []

    for sf_elo in levels:
        score, w, d, l, _ = _run_level(sf_elo, n, workers, cfg)
        all_scores.append(score)

    print(f"{'─'*62}")

    crossing = _interpolate_elo(levels, all_scores)
    if crossing is not None:
        print(f"\n  Estimated ELO:  ~{crossing:.0f}  (50 % crossing interpolation)\n")
        return

    if all(s < 0.5 for s in all_scores):
        best_score = max(all_scores)
        best_level = levels[all_scores.index(best_score)]
        perf = _perf_rating(best_level, best_score)
        note = f"~{perf:.0f}" if perf else "< 1320"
        print(f"\n  Estimated ELO:  {note}  (below lowest level; upper bound ≤ {levels[0]})\n")
    else:
        best_score = max(all_scores)
        best_level = levels[all_scores.index(best_score)]
        perf = _perf_rating(best_level, best_score)
        note = f"~{perf:.0f}" if perf else f"> {levels[-1]}"
        print(f"\n  Estimated ELO:  {note}  (above highest level; lower bound ≥ {levels[-1]})\n")


def main():
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))

    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    run_elo_estimate(cfg)


if __name__ == "__main__":
    main()
