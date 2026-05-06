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
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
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
    "buffer_cycles":   10,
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
    ("buffer_cycles",   "Replay buffer depth  (cycles, 1 = off)",    "int"),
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


# ── HUD ───────────────────────────────────────────────────────────────────────

_history: list[dict] = []   # cycle results, newest last
_HUD_ROWS = 5
_HUD_W    = 70


def _clear() -> None:
    print("\033[2J\033[H", end="", flush=True)


def _hud(cfg: dict, device: str, n_workers: int,
         t_start: float, log_name: str, status: str,
         buf_fill: int = 0, buf_depth: int = 1) -> None:
    sep = "─" * _HUD_W
    elapsed_min = (time.time() - t_start) / 60
    buf_s = f"  ·  buf {buf_fill}/{buf_depth}" if buf_depth > 1 else ""

    print(sep)
    print(f"  ML(d{cfg['ab_depth']}) vs SF-{cfg['sf_elo']}"
          f"  ·  {device}  ·  {n_workers} workers")
    print(f"  {cfg['games_per_cycle']} games  ·  {cfg['train_steps']} steps"
          f"  ·  lr {cfg['lr']}{buf_s}  ·  {elapsed_min:.1f} min elapsed")
    print(f"  {log_name}")
    print(sep)
    print(f"  {'Cycle':>5}  {'W':>4} {'D':>4} {'L':>4}  "
          f"{'Pos':>6}  {'Loss':>8}  {'Time':>6}")
    print(f"  {'─'*5}  {'─'*4} {'─'*4} {'─'*4}  "
          f"{'─'*6}  {'─'*8}  {'─'*6}")

    rows = _history[-_HUD_ROWS:]
    for h in rows:
        loss_s = f"{h['loss']:.4f}" if not math.isnan(h['loss']) else "      —"
        print(f"  {h['cycle']:>5}  {h['W']:>4} {h['D']:>4} {h['L']:>4}  "
              f"{h['positions']:>6}  {loss_s:>8}  {h['elapsed']:>5.1f}s")
    for _ in range(_HUD_ROWS - len(rows)):
        print()

    print(sep)
    print(f"  {status}", end="", flush=True)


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

    from training.value_features import compute_features, augment_lr, augment_color
    from training.value_net import ValueNet

    device        = resolve_device(cfg["device"] or None)
    n_workers     = int(cfg["n_workers"]) or (os.cpu_count() or 2)
    n_cycles      = int(cfg["n_cycles"])
    ckpt_every    = int(cfg["ckpt_every"])
    steps         = int(cfg["train_steps"])
    batch_size    = int(cfg["batch_size"])
    n_games       = int(cfg["games_per_cycle"])
    buffer_cycles = max(1, int(cfg.get("buffer_cycles", 10)))
    _replay: deque[list] = deque(maxlen=buffer_cycles)

    # Load or create model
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

    log_path = LOG_DIR / f"sf_training_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_cols = ["cycle", "games", "positions", "W", "D", "L", "loss", "elapsed_s"]

    tmp_dir  = _PROJECT_ROOT / "models" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = str(tmp_dir / "value_current.pt")

    cycle   = start_cycle
    t_total = time.time()

    init_args = (str(_PROJECT_ROOT), tmp_ckpt,
                 int(cfg["ab_depth"]), int(cfg["sf_elo"]),
                 int(cfg["sf_time_ms"]),
                 cfg.get("book", ""), int(cfg.get("book_max_ply", 20)))

    _clear()
    _hud(cfg, device, n_workers, t_total, log_path.name,
         f"Starting from cycle {start_cycle} …")

    try:
        while n_cycles < 0 or cycle < start_cycle + n_cycles:
            t0 = time.time()
            cycle += 1

            torch.save({"model": net.state_dict(),
                        "hidden": list(net.hidden),
                        "cycle": cycle}, tmp_ckpt)

            # ── Play games ────────────────────────────────────────────────────
            samples: list[tuple] = []
            wins = draws = losses = 0
            errors: list[str] = []
            decisive = 0

            _clear()
            _hud(cfg, device, n_workers, t_total, log_path.name,
                 f"● Cycle {cycle}  playing …  0/{n_games}",
                 len(_replay), buffer_cycles)

            with ProcessPoolExecutor(max_workers=n_workers,
                                     initializer=_init_worker,
                                     initargs=init_args) as pool:
                pending: set = set()
                game_idx = 0
                max_moves = int(cfg["max_moves"])

                for _ in range(min(n_workers, n_games)):
                    pending.add(pool.submit(_play_game, game_idx, max_moves))
                    game_idx += 1

                while decisive < n_games:
                    done_futs, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        try:
                            game = fut.result()
                        except Exception as e:
                            errors.append(str(e)[:60])
                            game = None

                        if game is not None:
                            r    = game["result"]
                            ml_w = game["ml_is_white"]
                            if   r == "1-0":  wins   += ml_w;  losses += not ml_w
                            elif r == "0-1":  losses += ml_w;  wins   += not ml_w
                            else:             draws  += 1
                            if r != "1/2-1/2":
                                decisive += 1
                                for t_raw in game["tensors"]:
                                    v       = np.float32(game["value"])
                                    t_lr    = augment_lr(t_raw)
                                    t_col   = augment_color(t_raw)
                                    t_lrcol = augment_lr(t_col)
                                    samples.append((compute_features(t_raw).copy(),    v))
                                    samples.append((compute_features(t_lr).copy(),     v))
                                    samples.append((compute_features(t_col).copy(),   -v))
                                    samples.append((compute_features(t_lrcol).copy(), -v))

                        if decisive + len(pending) < n_games:
                            pending.add(pool.submit(_play_game, game_idx, max_moves))
                            game_idx += 1

                        filled = decisive * 20 // n_games
                        bar    = "█" * filled + "░" * (20 - filled)
                        print(f"\r  ● Cycle {cycle}  [{bar}] {decisive}/{n_games}"
                              f"  W{wins}/D{draws}/L{losses}", end="", flush=True)

            # ── Train ─────────────────────────────────────────────────────────
            _replay.append(samples)
            all_samples = [s for cyc in _replay for s in cyc]

            _clear()
            _hud(cfg, device, n_workers, t_total, log_path.name,
                 f"● Cycle {cycle}  training {steps} steps  ({len(all_samples)} samples) …",
                 len(_replay), buffer_cycles)

            loss_avg = float("nan")
            if len(all_samples) >= batch_size:
                net.train()
                total_loss = 0.0
                feats_np   = np.stack([s[0] for s in all_samples])
                vals_np    = np.array([s[1] for s in all_samples], dtype=np.float32)
                n          = len(all_samples)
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

            elapsed = time.time() - t0

            # ── Checkpoint ────────────────────────────────────────────────────
            saved_name = ""
            if cycle % ckpt_every == 0:
                saved_name = _save(net, cycle).name

            # ── Log ───────────────────────────────────────────────────────────
            with log_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=log_cols)
                if cycle == start_cycle + 1:
                    w.writeheader()
                w.writerow({"cycle": cycle, "games": wins + draws + losses,
                            "positions": len(samples),
                            "W": wins, "D": draws, "L": losses,
                            "loss": f"{loss_avg:.6f}",
                            "elapsed_s": f"{elapsed:.1f}"})

            _history.append({"cycle": cycle, "W": wins, "D": draws, "L": losses,
                              "positions": len(samples), "loss": loss_avg,
                              "elapsed": elapsed})

            status = f"● Cycle {cycle} done"
            if saved_name:
                status += f"  → {saved_name}"
            if errors:
                status += f"  [{len(errors)} worker error(s)]"

            _clear()
            _hud(cfg, device, n_workers, t_total, log_path.name, status,
                 len(_replay), buffer_cycles)

    except KeyboardInterrupt:
        pass

    _save(net, cycle)
    print(f"\n\n  Done — {cycle} cycles in {(time.time()-t_total)/60:.1f} min")
    print(f"  Log: {log_path}")


def _save(net, cycle: int) -> Path:
    import shutil
    import torch
    path = CKPT_DIR / f"value_cycle{cycle:04d}.pt"
    torch.save({"model": net.state_dict(),
                "hidden": list(net.hidden),
                "cycle": cycle}, path)
    shutil.copy2(path, CKPT_DIR / "value_latest.pt")
    return path


if __name__ == "__main__":
    main()
