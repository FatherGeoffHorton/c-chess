#!/usr/bin/env python3
"""
run_sf_training.py — Train a ValueNet by playing against Stockfish.

Each cycle:
  1. Save current model to a temp .pt file for workers.
  2. Play games_per_cycle games in parallel (ML vs Stockfish, alternating colours).
  3. Collect all positions from both sides of every game.
  4. Fit on game outcomes (MSE, value head only).
  5. Save checkpoint every ckpt_every cycles.

Run with:  conda run -n AI python python/scripts/run_sf_training.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))

from core.config_tui import run_config_tui
from core.utils      import CONFIG_DIR, LOG_DIR, CKPT_DIR, ensure_dirs, resolve_device

CONFIG_FILE = CONFIG_DIR / "run_sf_training.json"

DEFAULTS: dict = {
    "ckpt":            "models/checkpoints/value_latest.pt",
    "ab_depth":        3,
    "sf_elo":          1320,
    "sf_time_ms":      100,
    "games_per_cycle": 20,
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
}

FIELDS = [
    ("ckpt",            "Checkpoint to resume  (.pt, blank=new)",     "opt_path"),
    ("ab_depth",        "ML alpha-beta depth",                        "int"),
    ("sf_elo",          "Stockfish ELO  (0 = unlimited)",             "int"),
    ("sf_time_ms",      "Stockfish ms per move",                      "int"),
    ("games_per_cycle", "Games per training cycle",                   "int"),
    ("train_steps",     "Gradient steps per cycle",                   "int"),
    ("n_cycles",        "Total cycles  (-1 = run until stopped)",     "int"),
    ("max_moves",       "Max plies per game  (draw cutoff)",          "int"),
    ("batch_size",      "Training batch size",                        "int"),
    ("lr",              "Learning rate",                              "float"),
    ("n_workers",       "Parallel game workers  (0 = auto)",          "int"),
    ("ckpt_every",      "Save checkpoint every N cycles",             "int"),
    ("device",          "Device  (cpu / gpu / blank = auto)",         "str"),
    ("book",            "Opening book  (.bin, blank = none)",         "opt_path"),
    ("book_max_ply",    "Max plies to use book",                      "int"),
]

# ── Worker ────────────────────────────────────────────────────────────────────

_worker_agent = None
_worker_sf    = None


def _init_worker(project_root: str, ckpt_path: str, ab_depth: int,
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


def _play_game(game_idx: int, max_moves: int) -> dict:
    """Play one game; return raw tensors + outcome."""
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

    result_str = "1-0" if value > 0.5 else "0-1" if value < -0.5 else "1/2-1/2"
    ml_is_white = (game_idx % 2 == 0)
    return {"tensors": tensors, "value": value,
            "result": result_str, "ml_is_white": ml_is_white}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    import numpy as np
    import torch
    import torch.nn.functional as F

    from training.value_features import compute_features
    from training.value_net import ValueNet

    device    = resolve_device(cfg["device"] or None)
    n_workers = int(cfg["n_workers"]) or (os.cpu_count() or 2)
    n_cycles  = int(cfg["n_cycles"])
    ckpt_every = int(cfg["ckpt_every"])
    steps      = int(cfg["train_steps"])
    batch_size = int(cfg["batch_size"])

    # Load or create model
    ckpt_path = cfg["ckpt"]
    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net  = ValueNet(hidden=tuple(ckpt.get("hidden", (512, 256, 128))))
        net.load_state_dict(ckpt["model"])
        start_cycle = ckpt.get("cycle", 0)
        print(f"  Loaded {ckpt_path}  (cycle {start_cycle})")
    else:
        net = ValueNet()
        start_cycle = 0
        print("  Starting from scratch")

    net.to(device).eval()
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["lr"]))

    # CSV log
    log_path = LOG_DIR / f"sf_training_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_cols  = ["cycle", "games", "positions", "W", "D", "L", "loss", "elapsed_s"]

    tmp_dir = _PROJECT_ROOT / "models" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = str(tmp_dir / "value_current.pt")

    print(f"\n{'─'*65}")
    print(f"  Stockfish training:  ML(d{cfg['ab_depth']}) vs SF-{cfg['sf_elo']}")
    print(f"  {cfg['games_per_cycle']} games/cycle · {steps} steps · {n_workers} workers")
    print(f"{'─'*65}\n")

    cycle = start_cycle
    t_total = time.time()

    try:
        while n_cycles < 0 or cycle < start_cycle + n_cycles:
            t0 = time.time()
            cycle += 1

            # Save current model for workers
            torch.save({"model": net.state_dict(),
                        "hidden": list(net.hidden),
                        "cycle": cycle}, tmp_ckpt)

            # Play games
            n_games = int(cfg["games_per_cycle"])
            init_args = (str(_PROJECT_ROOT), tmp_ckpt,
                         int(cfg["ab_depth"]), int(cfg["sf_elo"]),
                         int(cfg["sf_time_ms"]),
                         cfg.get("book", ""), int(cfg.get("book_max_ply", 20)))

            samples: list[tuple] = []
            wins = draws = losses = 0

            print(f"  Cycle {cycle:4d}  playing {n_games} games … ",
                  end="", flush=True)
            try:
                with ProcessPoolExecutor(max_workers=n_workers,
                                         initializer=_init_worker,
                                         initargs=init_args) as pool:
                    futures = {pool.submit(_play_game, g,
                                           int(cfg["max_moves"])): g
                               for g in range(n_games)}
                    for fut in as_completed(futures):
                        try:
                            game = fut.result()
                        except Exception as e:
                            print(f"\n  [worker error] {e}")
                            continue
                        r = game["result"]
                        ml_w = game["ml_is_white"]
                        if   r == "1-0":  wins   += ml_w;  losses += not ml_w
                        elif r == "0-1":  losses += ml_w;  wins   += not ml_w
                        else:             draws  += 1
                        for t_raw in game["tensors"]:
                            feat = compute_features(t_raw).copy()
                            samples.append((feat, np.float32(game["value"])))
            except KeyboardInterrupt:
                print("\n  Interrupted.")
                break

            print(f"done  W/D/L={wins}/{draws}/{losses}  pos={len(samples)}")

            # Train
            loss_avg = float("nan")
            if len(samples) >= batch_size:
                net.train()
                total_loss = 0.0
                feats_np = np.stack([s[0] for s in samples])
                vals_np  = np.array([s[1] for s in samples], dtype=np.float32)
                n        = len(samples)
                for _ in range(steps):
                    idx     = np.random.randint(0, n, batch_size)
                    feats_t = torch.from_numpy(feats_np[idx]).to(device)
                    vals_t  = torch.from_numpy(vals_np[idx]).to(device)
                    pred    = net(feats_t).squeeze(-1)
                    loss    = F.mse_loss(pred, vals_t)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total_loss += loss.item()
                net.eval()
                loss_avg = total_loss / steps
                print(f"          loss={loss_avg:.4f}")
            else:
                print(f"          (only {len(samples)} samples, need {batch_size} — skipping)")

            elapsed = time.time() - t0
            print(f"          cycle time {elapsed:.1f}s  "
                  f"total {(time.time()-t_total)/60:.1f} min")

            # Checkpoint
            if cycle % ckpt_every == 0:
                _save(net, cycle, ckpt_every)

            # Log
            with log_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=log_cols)
                if cycle == start_cycle + 1:
                    w.writeheader()
                w.writerow({"cycle": cycle, "games": n_games,
                            "positions": len(samples),
                            "W": wins, "D": draws, "L": losses,
                            "loss": f"{loss_avg:.6f}",
                            "elapsed_s": f"{elapsed:.1f}"})

    except KeyboardInterrupt:
        pass

    _save(net, cycle, 0)
    print(f"\n  Done — {cycle} cycles in {(time.time()-t_total)/60:.1f} min")
    print(f"  Log: {log_path}")


def _save(net, cycle: int, ckpt_every: int) -> Path:
    import shutil
    import torch
    path = CKPT_DIR / f"value_cycle{cycle:04d}.pt"
    torch.save({"model": net.state_dict(),
                "hidden": list(net.hidden),
                "cycle": cycle}, path)
    shutil.copy2(path, CKPT_DIR / "value_latest.pt")
    print(f"          → {path.name}")
    return path


if __name__ == "__main__":
    main()
