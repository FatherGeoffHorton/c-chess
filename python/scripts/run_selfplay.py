#!/usr/bin/env python3
"""
run_selfplay.py — Self-play fine-tuning using the C++ alpha-beta engine.

Each cycle:
  1. Play games_per_cycle games in parallel (workers use pos.search(ab_depth)).
  2. Split positions into midgame / endgame replay buffers.
  3. Train each network for train_steps gradient steps from its buffer.
  4. Save checkpoints every ckpt_every cycles.

Policy target: one-hot on the alpha-beta best move.
Value target:  game outcome (1.0 White wins / -1.0 Black wins / 0.0 draw).

Run with:  conda run -n AI python python/scripts/run_selfplay.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "python"))

from core.config_tui import run_config_tui
from core.utils      import CONFIG_DIR, LOG_DIR, CKPT_DIR, ensure_dirs, resolve_device

CONFIG_FILE = CONFIG_DIR / "run_selfplay.json"

DEFAULTS: dict = {
    "mid_ckpt":        "",      # path to midgame .pt checkpoint
    "end_ckpt":        "",      # path to endgame .pt checkpoint
    "ab_depth":        4,       # alpha-beta search depth for game generation
    "games_per_cycle": 20,      # games played before each training update
    "train_steps":     100,     # gradient steps per cycle per network
    "n_cycles":        50,      # total cycles (-1 = run until interrupted)
    "max_moves":       300,     # max moves per game before adjudication (draw)
    "buffer_size":     200_000, # max positions per replay buffer
    "batch_size":      256,
    "lr":              0.0001,  # lower than imitation lr for fine-tuning
    "value_weight":    1.0,
    "n_workers":       0,       # 0 = auto
    "ckpt_every":      5,       # save checkpoints every N cycles
    "device":          "",      # cpu | gpu | blank = auto
}

FIELDS = [
    ("mid_ckpt",        "Midgame checkpoint  (.pt)",          "opt_path"),
    ("end_ckpt",        "Endgame checkpoint  (.pt)",          "opt_path"),
    ("ab_depth",        "Alpha-beta depth",                   "int"),
    ("games_per_cycle", "Games per cycle",                    "int"),
    ("train_steps",     "Gradient steps per cycle",           "int"),
    ("n_cycles",        "Cycles  (-1 = endless)",             "int"),
    ("max_moves",       "Max moves per game  (draw cutoff)",  "int"),
    ("buffer_size",     "Replay buffer capacity",             "int"),
    ("batch_size",      "Batch size",                         "int"),
    ("lr",              "Learning rate",                      "float"),
    ("value_weight",    "Value loss weight",                  "float"),
    ("n_workers",       "Parallel workers  (0 = auto)",       "int"),
    ("ckpt_every",      "Save checkpoint every N cycles",     "int"),
    ("device",          "Device  (cpu|gpu|blank=auto)",       "str"),
]

_ENDGAME_THRESHOLD = 9


def _setup_log(tag: str) -> Path:
    ensure_dirs()
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / f"selfplay_{tag}_{ts}.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["cycle", "games", "mid_positions", "end_positions",
             "white_wins", "draws", "black_wins",
             "mid_total_loss", "mid_policy_loss", "mid_value_loss",
             "end_total_loss", "end_policy_loss", "end_value_loss",
             "cycle_time_s"]
        )
    return path


def _log_row(path: Path, row: dict) -> None:
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row.values())


def main():
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    from training.model   import ChessNet
    from training.trainer import Trainer
    from training.dataset import ReplayBuffer
    from selfplay.worker  import _worker_init, _play_one_game

    device     = resolve_device(cfg["device"] or None)
    n_workers  = int(cfg["n_workers"]) or (os.cpu_count() or 2)
    ab_depth   = int(cfg["ab_depth"])
    max_moves  = int(cfg["max_moves"])
    gpc        = int(cfg["games_per_cycle"])
    steps      = int(cfg["train_steps"])
    n_cycles   = int(cfg["n_cycles"])
    buf_size   = int(cfg["buffer_size"])
    batch_size = int(cfg["batch_size"])
    ckpt_every = int(cfg["ckpt_every"])

    # ── Load models ──────────────────────────────────────────────────────────
    def _load(tag: str, ckpt_path: str) -> Trainer:
        model   = ChessNet()
        trainer = Trainer(
            model        = model,
            network_tag  = f"selfplay_{tag}",
            device       = device,
            lr           = float(cfg["lr"]),
            batch_size   = batch_size,
            value_weight = float(cfg["value_weight"]),
            val_split    = 0.0,   # no val split in self-play loop
            patience     = 999,
        )
        if ckpt_path:
            trainer.load(ckpt_path)
            print(f"  Loaded {tag} from {ckpt_path}  (step {trainer.step})")
        else:
            print(f"  {tag}: starting from scratch")
        return trainer

    mid_trainer = _load("midgame", cfg["mid_ckpt"])
    end_trainer = _load("endgame", cfg["end_ckpt"])

    mid_buf = ReplayBuffer(max_size=buf_size)
    end_buf = ReplayBuffer(max_size=buf_size)

    log_path = _setup_log(datetime.now().strftime("%Y%m%d_%H%M%S"))

    print(f"\n  device={device}  workers={n_workers}  depth={ab_depth}"
          f"  games/cycle={gpc}  steps/cycle={steps}\n")

    t_total  = time.time()
    cycle    = 0
    infinite = (n_cycles < 0)

    try:
        while infinite or cycle < n_cycles:
            cycle += 1
            t0 = time.time()

            # ── Game generation ───────────────────────────────────────────────
            print(f"  Cycle {cycle:>4}  playing {gpc} games …", end="", flush=True)

            with ProcessPoolExecutor(
                    max_workers=n_workers,
                    initializer=_worker_init) as pool:
                futures = [pool.submit(_play_one_game, ab_depth, max_moves)
                           for _ in range(gpc)]

                ww = dd = bw = 0
                mid_pos = end_pos = 0

                for fut in as_completed(futures):
                    samples = fut.result()
                    if not samples:
                        continue
                    v = samples[0]["value"]
                    if   v > 0.1:  ww += 1
                    elif v < -0.1: bw += 1
                    else:          dd += 1

                    for s in samples:
                        t  = s["features"]
                        p  = s["policy"]
                        vl = s["value"]
                        import torch
                        feat_t = torch.from_numpy(t)
                        pol_t  = torch.from_numpy(p)
                        val_t  = torch.tensor(vl)
                        if s["is_endgame"]:
                            end_buf.push(feat_t, pol_t, val_t)
                            end_pos += 1
                        else:
                            mid_buf.push(feat_t, pol_t, val_t)
                            mid_pos += 1

            print(f"  W{ww}/D{dd}/L{bw}  "
                  f"mid={mid_pos} end={end_pos} positions")

            # ── Training ──────────────────────────────────────────────────────
            mid_m = end_m = {"total_loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}

            if len(mid_buf) >= batch_size:
                mid_m = mid_trainer.train_from_buffer(mid_buf, steps, batch_size)
                print(f"          mid  loss={mid_m['total_loss']:.4f}"
                      f"  pol={mid_m['policy_loss']:.4f}"
                      f"  val={mid_m['value_loss']:.4f}")
            else:
                print(f"          mid  (buffer {len(mid_buf)}/{batch_size} — skipping)")

            if len(end_buf) >= batch_size:
                end_m = end_trainer.train_from_buffer(end_buf, steps, batch_size)
                print(f"          end  loss={end_m['total_loss']:.4f}"
                      f"  pol={end_m['policy_loss']:.4f}"
                      f"  val={end_m['value_loss']:.4f}")
            else:
                print(f"          end  (buffer {len(end_buf)}/{batch_size} — skipping)")

            # ── Checkpoint ────────────────────────────────────────────��───────
            if cycle % ckpt_every == 0:
                mp = mid_trainer.save()
                ep = end_trainer.save()
                print(f"          → checkpoints: {mp.name}  {ep.name}")

            elapsed = time.time() - t0
            print(f"          cycle time {elapsed:.1f}s  "
                  f"total {(time.time()-t_total)/60:.1f} min")

            _log_row(log_path, {
                "cycle":           cycle,
                "games":           gpc,
                "mid_positions":   mid_pos,
                "end_positions":   end_pos,
                "white_wins":      ww,
                "draws":           dd,
                "black_wins":      bw,
                "mid_total_loss":  mid_m["total_loss"],
                "mid_policy_loss": mid_m["policy_loss"],
                "mid_value_loss":  mid_m["value_loss"],
                "end_total_loss":  end_m["total_loss"],
                "end_policy_loss": end_m["policy_loss"],
                "end_value_loss":  end_m["value_loss"],
                "cycle_time_s":    round(elapsed, 1),
            })

    except KeyboardInterrupt:
        print("\n  Interrupted — saving final checkpoints …")

    mid_trainer.save()
    end_trainer.save()
    print(f"\n  Done — {cycle} cycles in {(time.time()-t_total)/60:.1f} min")
    print(f"  Log: {log_path}")


if __name__ == "__main__":
    main()
