#!/usr/bin/env python3
"""
run_auto_eval.py — Headless periodic eval: ML vs Stockfish, appends to logs/auto_eval.csv.

Reads config/run_auto_eval.json (created with defaults on first run).
Designed to be called by autoeval.sh --run (via launchd) on an hourly schedule.

Run manually: conda run -n AI python python/scripts/run_auto_eval.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))

from core.ml_vs_sf import init_worker as _init_worker, play_game as _play_game
from core.utils    import CONFIG_DIR, LOG_DIR, ensure_dirs

CONFIG_FILE = CONFIG_DIR / "run_auto_eval.json"
LOG_FILE    = LOG_DIR / "auto_eval.csv"
LOG_COLS    = ["timestamp", "ckpt", "cycle", "sf_elo", "W", "D", "L", "games", "win_pct", "elapsed_s"]

DEFAULTS: dict = {
    "ckpt":         "models/checkpoints/value_latest.pt",
    "sf_elo":       1320,
    "n_games":      20,
    "ab_depth":     3,
    "sf_time_ms":   100,
    "book":         "gm2001.bin",
    "book_max_ply": 20,
    "n_workers":    0,
    "max_moves":    200,
}

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ensure_dirs()

    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    else:
        CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    ckpt_rel  = cfg["ckpt"]
    ckpt_path = Path(ckpt_rel) if Path(ckpt_rel).is_absolute() else _PROJECT_ROOT / ckpt_rel
    if not ckpt_path.exists():
        print(f"[auto_eval] checkpoint not found: {ckpt_path}", flush=True)
        sys.exit(1)

    import torch
    ckpt  = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    cycle = ckpt.get("cycle", 0)

    n_games   = int(cfg["n_games"])
    n_workers = int(cfg["n_workers"]) or (os.cpu_count() or 2)
    max_moves = int(cfg["max_moves"])
    sf_elo    = int(cfg["sf_elo"])

    book_path = cfg.get("book", "")
    if book_path and not Path(book_path).is_absolute():
        full_book = _PROJECT_ROOT / book_path
        book_path = str(full_book) if full_book.exists() else ""

    init_args = (str(_PROJECT_ROOT), str(ckpt_path),
                 int(cfg["ab_depth"]), sf_elo, int(cfg["sf_time_ms"]),
                 book_path, int(cfg["book_max_ply"]))

    print(f"[auto_eval] cycle={cycle}  sf_elo={sf_elo}  games={n_games}", flush=True)
    t0 = time.time()
    wins = draws = losses = 0

    with ProcessPoolExecutor(max_workers=n_workers,
                             initializer=_init_worker,
                             initargs=init_args) as pool:
        futs = [pool.submit(_play_game, i, max_moves) for i in range(n_games)]
        for fut in as_completed(futs):
            try:
                game = fut.result()
            except Exception as e:
                print(f"[auto_eval] worker error: {e}", flush=True)
                continue
            r    = game["result"]
            ml_w = game["ml_is_white"]
            if   r == "1-0":  wins   += ml_w;   losses += not ml_w
            elif r == "0-1":  losses += ml_w;   wins   += not ml_w
            else:             draws  += 1

    elapsed  = time.time() - t0
    total    = wins + draws + losses
    win_pct  = wins / total * 100 if total else 0.0
    ts       = time.strftime("%Y-%m-%dT%H:%M:%S")

    write_header = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        if write_header:
            w.writeheader()
        w.writerow({"timestamp": ts, "ckpt": ckpt_path.name, "cycle": cycle,
                    "sf_elo": sf_elo, "W": wins, "D": draws, "L": losses,
                    "games": total, "win_pct": f"{win_pct:.1f}",
                    "elapsed_s": f"{elapsed:.1f}"})

    print(f"[auto_eval] W{wins}/D{draws}/L{losses}  {win_pct:.1f}%  {elapsed:.1f}s", flush=True)
    print(f"[auto_eval] → {LOG_FILE}", flush=True)


if __name__ == "__main__":
    main()
