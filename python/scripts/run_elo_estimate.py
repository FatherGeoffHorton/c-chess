#!/usr/bin/env python3
"""
run_elo_estimate.py — Estimate an agent's ELO via a parallel Stockfish gauntlet.

Plays up to N games per Stockfish ELO level using multiple worker processes.
Each level terminates early once we have sufficient statistical confidence
(Wilson score CI) that the agent is clearly above or below 50% at that level.

Formula:  agent_elo ≈ sf_elo + 400 × log10(score / (1 − score))
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "python"))

from core.config_tui import run_config_tui
from core.utils import CONFIG_DIR, ensure_dirs, kill_pool

# ── Config ────────────────────────────────────────────────────────────────────

CONFIG_FILE = CONFIG_DIR / "run_elo_estimate.json"

DEFAULTS: dict = {
    "agent":           "ml",
    "ab_depth":        4,
    "sf_time_ms":      100,
    "games_per_level": 40,
    "sf_elo_levels":   "1320,1400,1500,1600,1800",
    "confidence":      90,
    "n_workers":       0,
    "ckpt":            "models/checkpoints/value_latest.pt",
    "book":            "gm2001.bin",
    "book_max_ply":    20,
}

FIELDS = [
    ("agent",           "Agent  (random / alphabeta / ml)",           "str"),
    ("ab_depth",        "Alpha-beta depth",                           "int"),
    ("sf_time_ms",      "Stockfish ms per move",                      "int"),
    ("games_per_level", "Max games per ELO level",                    "int"),
    ("sf_elo_levels",   "Stockfish ELO levels  (comma-separated)",    "str"),
    ("confidence",      "Confidence % for early stop  (80/90/95/99)", "int"),
    ("n_workers",       "Parallel workers  (0 = auto)",               "int"),
    ("ckpt",            "ML ValueNet checkpoint  (.pt)",               "opt_path"),
    ("book",            "Opening book  (.bin, blank = none)",          "opt_path"),
    ("book_max_ply",    "Max plies to use book",                       "int"),
]

# ── Statistical helpers ───────────────────────────────────────────────────────

# One-sided z-values: P(Z < z) = confidence
_Z = {80: 0.842, 85: 1.036, 90: 1.282, 95: 1.645, 99: 2.326}


def _z_for(confidence: int) -> float:
    return _Z.get(confidence, _Z[90])


def _wilson_lower(w: int, d: int, l: int, z: float) -> float:
    """Lower bound of one-sided Wilson score CI for the agent's true score."""
    n = w + d + l
    if n == 0:
        return 0.0
    s = (w + 0.5 * d) / n
    z2n = z * z / n
    center = (s + z2n / 2) / (1 + z2n)
    margin = (z / (1 + z2n)) * math.sqrt(s * (1 - s) / n + z2n / (4 * n))
    return center - margin


def _wilson_upper(w: int, d: int, l: int, z: float) -> float:
    """Upper bound of one-sided Wilson score CI for the agent's true score."""
    n = w + d + l
    if n == 0:
        return 1.0
    s = (w + 0.5 * d) / n
    z2n = z * z / n
    center = (s + z2n / 2) / (1 + z2n)
    margin = (z / (1 + z2n)) * math.sqrt(s * (1 - s) / n + z2n / (4 * n))
    return center + margin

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
                 sf_elo: int, sf_time_ms: int, game_idx: int,
                 ckpt: str = "", book: str = "", book_max_ply: int = 20) -> float:
    sys.path.insert(0, project_root)
    sys.path.insert(0, str(Path(project_root) / "python"))

    from engine import Position
    from players import AlphaBetaPlayer, RandomPlayer, StockfishPlayer
    from scripts.run_match import play_game

    if agent_kind == "random":
        agent = RandomPlayer()
    elif agent_kind == "ml":
        from players.ml_search_player import MLSearchPlayer
        agent = MLSearchPlayer(ckpt, depth=ab_depth)
    else:
        agent = AlphaBetaPlayer(depth=ab_depth)

    if book:
        from players.book_player import BookPlayer
        agent = BookPlayer(agent, book, max_ply=book_max_ply)
    sf    = StockfishPlayer(elo=sf_elo, time_ms=sf_time_ms)
    try:
        white, black = (agent, sf) if game_idx % 2 == 0 else (sf, agent)
        game   = play_game(white, black, Position)
        result = game["result"]
        if result == "1-0":
            return 1.0 if white is agent else 0.0
        if result == "0-1":
            return 0.0 if white is agent else 1.0
        return 0.5
    finally:
        sf.close()

# ── HUD helpers ───────────────────────────────────────────────────────────────

_BAR = 20

def _hud(sf_elo: int, n: int, w: int, d: int, l: int, t0: float) -> None:
    played  = w + d + l
    score   = (w + 0.5 * d) / played if played else 0.0
    elapsed = time.time() - t0
    t_str   = f"{int(elapsed)//60}m{int(elapsed)%60:02d}s" if elapsed >= 60 else f"{elapsed:.0f}s"
    filled  = round(played / n * _BAR) if n else 0
    bar     = "█" * filled + "░" * (_BAR - filled)
    print(f"\r  SF {sf_elo}  {played:>3}/{n}"
          f"  W:{w} D:{d} L:{l}  {score:.3f}"
          f"  [{bar}]  {t_str}   ",
          end="", flush=True)


def _summary_row(sf_elo: int, w: int, d: int, l: int,
                 t0: float, note: str = "") -> None:
    played  = w + d + l
    score   = (w + 0.5 * d) / played if played else 0.0
    perf    = _perf_rating(sf_elo, score)
    elapsed = time.time() - t0
    t_str   = f"{int(elapsed)//60}m{int(elapsed)%60:02d}s" if elapsed >= 60 else f"{elapsed:.0f}s"
    perf_s  = f"{perf:.0f}" if perf is not None else "N/A"
    tag     = f"  {note}" if note else ""
    print(f"\r  {sf_elo:>6}  {w:>4}  {d:>4}  {l:>4}  {score:.3f}  {perf_s:>8}  {t_str:>6}{tag}"
          + " " * 12)

# ── Level runner ──────────────────────────────────────────────────────────────

def _run_level(sf_elo: int, n: int, workers: int,
               cfg: dict) -> tuple[float, int, int, int, str]:
    """
    Play up to n games in parallel, stopping early when the Wilson CI
    at the configured confidence level clears 0.5 in either direction.
    Returns (score, W, D, L, stop_reason).
    """
    z    = _z_for(int(cfg["confidence"]))
    root = str(_PROJECT_ROOT)
    worker_args = [
        (root, cfg["agent"], cfg["ab_depth"], sf_elo, cfg["sf_time_ms"], g,
         cfg.get("ckpt", ""), cfg.get("book", ""), int(cfg.get("book_max_ply", 20)))
        for g in range(n)
    ]

    w = d = l = 0
    stop_reason = "done"
    t0 = time.time()
    _hud(sf_elo, n, w, d, l, t0)

    ctx  = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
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

            # Statistical early termination via Wilson score CI.
            # Require at least 10 games before checking to avoid noise.
            if w + d + l >= 10:
                if _wilson_lower(w, d, l, z) > 0.5:
                    stop_reason = "pass"
                    for f in futures:
                        f.cancel()
                    break
                if _wilson_upper(w, d, l, z) < 0.5:
                    stop_reason = "fail"
                    for f in futures:
                        f.cancel()
                    break

    except KeyboardInterrupt:
        kill_pool(pool)
        raise
    finally:
        pool.shutdown(wait=False)

    played = w + d + l
    score  = (w + 0.5 * d) / played if played else 0.0
    note   = f"(pass {cfg['confidence']}%)" if stop_reason == "pass" \
             else f"(fail {cfg['confidence']}%)" if stop_reason == "fail" \
             else ""
    _summary_row(sf_elo, w, d, l, t0, note=note)
    print()
    return score, w, d, l, stop_reason

# ── Main ──────────────────────────────────────────────────────────────────────

def run_elo_estimate(cfg: dict) -> None:
    levels = sorted({int(x.strip()) for x in cfg["sf_elo_levels"].split(",") if x.strip()})
    n      = cfg["games_per_level"]

    SF_MIN = 1320
    levels = sorted({max(lv, SF_MIN) for lv in levels})

    auto_workers = max(1, (os.cpu_count() or 2) // 2)
    workers      = int(cfg["n_workers"]) or auto_workers
    workers      = min(workers, n)

    conf = int(cfg["confidence"])
    print(f"\n{'─'*66}")
    print(f"  ELO gauntlet:  {cfg['agent']}  vs  Stockfish")
    print(f"  ≤{n} games/level  ·  {len(levels)} levels  ·  {workers} workers  ·  {conf}% confidence")
    print(f"{'─'*66}")
    print(f"  {'SF ELO':>6}  {'W':>4}  {'D':>4}  {'L':>4}  {'Score':>5}  {'Perf ELO':>8}  {'Time':>6}")
    print(f"{'─'*66}")

    all_scores: list[float] = []

    for sf_elo in levels:
        score, w, d, l, _ = _run_level(sf_elo, n, workers, cfg)
        all_scores.append(score)

    print(f"{'─'*66}")

    crossing = _interpolate_elo(levels, all_scores)
    if crossing is not None:
        print(f"\n  Estimated ELO:  ~{crossing:.0f}  (50% crossing interpolation)\n")
        return

    if all(s < 0.5 for s in all_scores):
        best_score = max(all_scores)
        best_level = levels[all_scores.index(best_score)]
        perf       = _perf_rating(best_level, best_score)
        note       = f"~{perf:.0f}" if perf else "< 1320"
        print(f"\n  Estimated ELO:  {note}  (below lowest level; upper bound ≤ {levels[0]})\n")
    else:
        best_score = max(all_scores)
        best_level = levels[all_scores.index(best_score)]
        perf       = _perf_rating(best_level, best_score)
        note       = f"~{perf:.0f}" if perf else f"> {levels[-1]}"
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
