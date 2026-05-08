#!/usr/bin/env python3
"""
run_sf_eval_training.py — Train ValueNet from Stockfish-vs-Stockfish games
using per-position Stockfish search scores as labels.

  label = tanh(score_cp / label_scale),  from White's POV

This gives dense, accurate per-position signal vs the noisy game-outcome
labels in run_sf_training.py.  No ML network is involved in data generation.

sf_elo controls both Stockfish sides:
  0 (unlimited): balanced, high-quality games; labels cluster near 0
  1320–2000:     messier games; wider label spread; good curriculum starting point

Use run_auto_eval.py (autoeval.sh --enable) to track ML strength separately.

Run with: conda run -n AI python python/scripts/run_sf_eval_training.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))

from core.config_tui         import run_config_tui
from core.sf_eval_worker     import play_game as _play_game
from core.utils              import CONFIG_DIR, LOG_DIR, ensure_dirs, resolve_device
from training.value_features import collect_sf_eval_samples
from training.value_net      import save_checkpoint, train_value_steps

CONFIG_FILE = CONFIG_DIR / "run_sf_eval_training.json"

DEFAULTS: dict = {
    "ckpt":            "models/checkpoints/value_latest.pt",
    "sf_elo":          1600,
    "sf_time_ms":      50,
    "games_per_cycle": 50,
    "train_steps":     200,
    "n_cycles":        -1,
    "max_moves":       200,
    "batch_size":      256,
    "lr":              0.0001,
    "n_workers":       0,
    "ckpt_every":      5,
    "device":          "",
    "book":            "gm2001.bin",
    "book_max_ply":    20,
    "buffer_cycles":   10,
    "label_scale":     400,
}

FIELDS = [
    ("ckpt",            "Checkpoint to resume  (.pt, blank=new)",        "opt_path"),
    ("sf_elo",          "Stockfish ELO for both sides  (0=unlimited)",   "int"),
    ("sf_time_ms",      "Stockfish ms per move",                         "int"),
    ("games_per_cycle", "Games per training cycle",                      "int"),
    ("train_steps",     "Gradient steps per cycle",                      "int"),
    ("n_cycles",        "Total cycles  (-1 = run until stopped)",        "int"),
    ("max_moves",       "Max plies per game",                            "int"),
    ("batch_size",      "Training batch size",                           "int"),
    ("lr",              "Learning rate",                                  "float"),
    ("n_workers",       "Parallel game workers  (0 = auto)",             "int"),
    ("ckpt_every",      "Save checkpoint every N cycles",                "int"),
    ("device",          "Device  (cpu / gpu / blank = auto)",            "str"),
    ("book",            "Opening book  (.bin, blank = none)",            "opt_path"),
    ("book_max_ply",    "Max plies to use book",                         "int"),
    ("buffer_cycles",   "Replay buffer depth  (cycles, 1 = off)",       "int"),
    ("label_scale",     "tanh scale in centipawns  (e.g. 400)",         "int"),
]

# ── HUD ───────────────────────────────────────────────────────────────────────

_history: list[dict] = []
_HUD_ROWS = 5
_HUD_W    = 72


def _clear() -> None:
    print("\033[2J\033[H", end="", flush=True)


def _hud(cfg: dict, device: str, n_workers: int,
         t_start: float, log_name: str, status: str,
         buf_fill: int = 0, buf_depth: int = 1) -> None:
    sep = "─" * _HUD_W
    elapsed_min = (time.time() - t_start) / 60
    buf_s = f"  ·  buf {buf_fill}/{buf_depth}" if buf_depth > 1 else ""
    elo_s = str(cfg["sf_elo"]) if cfg["sf_elo"] else "max"

    print(sep)
    print(f"  SF-eval training  ·  SF-{elo_s} vs SF-{elo_s}"
          f"  ·  {device}  ·  {n_workers} workers")
    print(f"  {cfg['games_per_cycle']} games  ·  {cfg['train_steps']} steps"
          f"  ·  lr {cfg['lr']}{buf_s}  ·  {elapsed_min:.1f} min elapsed")
    print(f"  {log_name}")
    print(sep)
    print(f"  {'Cycle':>5}  {'Games':>5}  {'Pos':>7}  {'|Lbl|':>6}  "
          f"{'Std':>5}  {'Loss':>8}  {'Time':>6}")
    print(f"  {'─'*5}  {'─'*5}  {'─'*7}  {'─'*6}  "
          f"{'─'*5}  {'─'*8}  {'─'*6}")

    for h in _history[-_HUD_ROWS:]:
        loss_s = f"{h['loss']:.4f}" if not math.isnan(h['loss']) else "      —"
        lbl_s  = f"{h['lbl_abs']:.3f}" if not math.isnan(h['lbl_abs']) else "  —"
        std_s  = f"{h['lbl_std']:.3f}" if not math.isnan(h['lbl_std']) else " —"
        print(f"  {h['cycle']:>5}  {h['games']:>5}  {h['positions']:>7}  "
              f"{lbl_s:>6}  {std_s:>5}  {loss_s:>8}  {h['elapsed']:>5.1f}s")
    for _ in range(_HUD_ROWS - len(_history[-_HUD_ROWS:])):
        print()

    print(sep)
    print(f"  {status}", end="", flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    import numpy as np
    import torch

    from training.value_net import ValueNet

    device        = resolve_device(cfg["device"] or None)
    n_workers     = int(cfg["n_workers"]) or (os.cpu_count() or 2)
    n_cycles      = int(cfg["n_cycles"])
    ckpt_every    = int(cfg["ckpt_every"])
    steps         = int(cfg["train_steps"])
    batch_size    = int(cfg["batch_size"])
    n_games       = int(cfg["games_per_cycle"])
    buffer_cycles = max(1, int(cfg.get("buffer_cycles", 10)))
    label_scale   = max(1, int(cfg.get("label_scale", 400)))
    max_moves     = int(cfg["max_moves"])
    _replay: deque[list] = deque(maxlen=buffer_cycles)

    ckpt_path = cfg["ckpt"]
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net  = ValueNet(hidden=tuple(ckpt.get("hidden", (512, 256, 128))))
        net.load_state_dict(ckpt["model"])
        start_cycle = ckpt.get("cycle", 0)
    else:
        net = ValueNet()
        start_cycle = 0

    net.to(device).eval()
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["lr"]))

    log_path = LOG_DIR / f"sf_eval_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_cols = ["cycle", "games", "positions", "label_abs_mean",
                "label_std", "loss", "elapsed_s"]

    book_path = cfg.get("book", "")
    if book_path and not Path(book_path).is_absolute():
        full = _PROJECT_ROOT / book_path
        book_path = str(full) if full.exists() else ""

    game_args = (max_moves, int(cfg["sf_elo"]), int(cfg["sf_time_ms"]),
                 label_scale, book_path, int(cfg.get("book_max_ply", 20)))

    cycle   = start_cycle
    t_total = time.time()

    _clear()
    _hud(cfg, device, n_workers, t_total, log_path.name,
         f"Starting from cycle {start_cycle} …")

    try:
        while n_cycles < 0 or cycle < start_cycle + n_cycles:
            t0 = time.time()
            cycle += 1

            samples: list[tuple] = []

            _clear()
            _hud(cfg, device, n_workers, t_total, log_path.name,
                 f"● Cycle {cycle}  playing …  0/{n_games}",
                 len(_replay), buffer_cycles)

            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futs       = {pool.submit(_play_game, i, *game_args): i
                              for i in range(n_games)}
                done_count = 0
                for fut in as_completed(futs):
                    done_count += 1
                    try:
                        game = fut.result()
                    except Exception:
                        import traceback
                        print(f"\n[game {futs[fut]} failed]", file=sys.stderr, flush=True)
                        traceback.print_exc(file=sys.stderr)
                        for f in futs:
                            f.cancel()
                        raise

                    samples.extend(collect_sf_eval_samples(game))

                    filled = done_count * 20 // n_games
                    bar    = "█" * filled + "░" * (20 - filled)
                    print(f"\r  ● Cycle {cycle}  [{bar}] {done_count}/{n_games}\033[K",
                          end="", flush=True)

            # ── Compute label stats ───────────────────────────────────────────
            _replay.append(samples)
            all_samples = [s for cyc in _replay for s in cyc]

            if all_samples:
                lbls          = np.array([s[1] for s in all_samples], dtype=np.float32)
                lbl_abs_mean  = float(np.mean(np.abs(lbls)))
                lbl_std       = float(np.std(lbls))
            else:
                lbl_abs_mean = lbl_std = float("nan")

            # ── Train ─────────────────────────────────────────────────────────
            _clear()
            _hud(cfg, device, n_workers, t_total, log_path.name,
                 f"● Cycle {cycle}  training {steps} steps  ({len(all_samples)} samples) …",
                 len(_replay), buffer_cycles)

            loss_avg = train_value_steps(net, opt, all_samples, steps, batch_size, device)

            elapsed = time.time() - t0

            # ── Checkpoint ────────────────────────────────────────────────────
            saved_name = ""
            if cycle % ckpt_every == 0:
                saved_name = save_checkpoint(net, cycle).name

            # ── Log ───────────────────────────────────────────────────────────
            with log_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=log_cols)
                if cycle == start_cycle + 1:
                    w.writeheader()
                w.writerow({"cycle": cycle, "games": n_games,
                            "positions": len(samples),
                            "label_abs_mean": f"{lbl_abs_mean:.4f}",
                            "label_std":      f"{lbl_std:.4f}",
                            "loss":           f"{loss_avg:.6f}",
                            "elapsed_s":      f"{elapsed:.1f}"})

            _history.append({"cycle": cycle, "games": n_games,
                             "positions": len(samples),
                             "lbl_abs": lbl_abs_mean, "lbl_std": lbl_std,
                             "loss": loss_avg, "elapsed": elapsed})

            status = f"● Cycle {cycle} done"
            if saved_name:
                status += f"  → {saved_name}"

            _clear()
            _hud(cfg, device, n_workers, t_total, log_path.name, status,
                 len(_replay), buffer_cycles)

    except KeyboardInterrupt:
        pass

    save_checkpoint(net, cycle)
    print(f"\n\n  Done — {cycle} cycles in {(time.time()-t_total)/60:.1f} min")
    print(f"  Log: {log_path}")




if __name__ == "__main__":
    main()
