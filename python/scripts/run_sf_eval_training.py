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
import re
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))

from core.config_tui import run_config_tui
from core.utils import CONFIG_DIR, LOG_DIR, CKPT_DIR, ensure_dirs, resolve_device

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

# ── Worker ────────────────────────────────────────────────────────────────────

_sf_proc        = None
_sf_time_ms_w   = None
_label_scale_w  = None
_book_w         = None
_book_max_ply_w = None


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


def _init_worker(project_root: str, sf_elo: int, sf_time_ms: int,
                 label_scale: int, book_path: str, book_max_ply: int) -> None:
    global _sf_proc, _sf_time_ms_w, _label_scale_w, _book_w, _book_max_ply_w
    sys.path.insert(0, project_root)
    sys.path.insert(0, str(Path(project_root) / "python"))
    _sf_time_ms_w   = sf_time_ms
    _label_scale_w  = label_scale
    _book_max_ply_w = book_max_ply
    _sf_proc        = _launch_sf(sf_elo)
    if book_path:
        from core.opening_book import OpeningBook
        _book_w = OpeningBook(book_path)


def _play_game(game_idx: int, max_moves: int) -> dict:
    import math as _math
    from engine import Position

    pos    = Position()
    played: list[str] = []
    ply    = 0

    if _book_w is not None:
        while ply < _book_max_ply_w:
            mv = _book_w.get_move(pos.hash())
            if not mv:
                break
            pos.make_move(mv)
            played.append(mv)
            ply += 1

    _sf_send(_sf_proc, "ucinewgame")
    _sf_send(_sf_proc, "isready")
    _sf_wait(_sf_proc, "readyok")

    raw_samples: list[tuple] = []

    while not pos.is_terminal() and ply < max_moves:
        pos_cmd = ("position startpos moves " + " ".join(played)
                   if played else "position startpos")
        _sf_send(_sf_proc, pos_cmd)
        _sf_send(_sf_proc, f"go movetime {_sf_time_ms_w}")

        score_cp = 0
        move     = None
        while True:
            line = _sf_proc.stdout.readline().strip()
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
        label    = float(stm_sign * _math.tanh(score_cp / _label_scale_w))
        raw_samples.append((tensor, label))

        pos.make_move(move)
        played.append(move)
        ply += 1

    return {"raw_samples": raw_samples}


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

    init_args = (str(_PROJECT_ROOT), int(cfg["sf_elo"]), int(cfg["sf_time_ms"]),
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
            errors:  list[str]   = []

            _clear()
            _hud(cfg, device, n_workers, t_total, log_path.name,
                 f"● Cycle {cycle}  playing …  0/{n_games}",
                 len(_replay), buffer_cycles)

            with ProcessPoolExecutor(max_workers=n_workers,
                                     initializer=_init_worker,
                                     initargs=init_args) as pool:
                futs       = {pool.submit(_play_game, i, max_moves): i
                              for i in range(n_games)}
                done_count = 0
                for fut in as_completed(futs):
                    done_count += 1
                    try:
                        game = fut.result()
                    except Exception as e:
                        errors.append(str(e)[:60])
                        game = None

                    if game is not None:
                        for t_raw, lbl in game["raw_samples"]:
                            lv      = np.float32(lbl)
                            t_lr    = augment_lr(t_raw)
                            t_col   = augment_color(t_raw)
                            t_lrcol = augment_lr(t_col)
                            samples.append((compute_features(t_raw).copy(),    lv))
                            samples.append((compute_features(t_lr).copy(),     lv))
                            samples.append((compute_features(t_col).copy(),   -lv))
                            samples.append((compute_features(t_lrcol).copy(), -lv))

                    filled = done_count * 20 // n_games
                    bar    = "█" * filled + "░" * (20 - filled)
                    print(f"\r  ● Cycle {cycle}  [{bar}] {done_count}/{n_games}",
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
