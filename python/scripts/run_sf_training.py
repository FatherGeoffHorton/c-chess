#!/usr/bin/env python3
"""
run_sf_training.py — Train the value head by playing the ML network against
Stockfish and fitting on game outcomes.

Every position from both sides of every game becomes a training sample.
The value label is the game outcome from White's perspective (+1/-1/0),
applied uniformly to all positions in that game.  The policy head is not
updated; only the value head (and shared body via its gradient path) trains.

Loop per cycle:
  1. Export current PyTorch model to ONNX.
  2. Workers play games: MLSearchPlayer (current ONNX) vs Stockfish.
  3. Split positions into midgame (≥9 pieces) and endgame (<9 pieces).
  4. Train each network for train_steps gradient steps (value MSE only).
  5. Save checkpoint; go to 1.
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
from core.utils      import CONFIG_DIR, LOG_DIR, ensure_dirs

CONFIG_FILE = CONFIG_DIR / "run_sf_training.json"

DEFAULTS: dict = {
    "mid_ckpt":        "models/checkpoints/midgame_latest.pt",
    "end_ckpt":        "models/checkpoints/endgame_latest.pt",
    "ab_depth":        3,
    "sf_elo":          1500,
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
}

FIELDS = [
    ("mid_ckpt",        "Midgame checkpoint  (.pt)",              "opt_path"),
    ("end_ckpt",        "Endgame checkpoint  (.pt, optional)",    "opt_path"),
    ("ab_depth",        "ML alpha-beta depth",                    "int"),
    ("sf_elo",          "Stockfish ELO  (0 = unlimited)",         "int"),
    ("sf_time_ms",      "Stockfish ms per move",                  "int"),
    ("games_per_cycle", "Games per training cycle",               "int"),
    ("train_steps",     "Gradient steps per cycle per network",   "int"),
    ("n_cycles",        "Total cycles  (-1 = run until stopped)", "int"),
    ("max_moves",       "Max plies per game  (draw cutoff)",      "int"),
    ("batch_size",      "Training batch size",                    "int"),
    ("lr",              "Learning rate",                          "float"),
    ("n_workers",       "Parallel game workers  (0 = auto)",      "int"),
    ("ckpt_every",      "Save checkpoint every N cycles",         "int"),
    ("device",          "Device  (cpu / gpu / blank = auto)",     "str"),
]

# ── Worker ────────────────────────────────────────────────────────────────────

_worker_agent = None
_worker_sf    = None


def _init_worker(project_root: str, mid_onnx: str, end_onnx: str,
                 ab_depth: int, sf_elo: int, sf_time_ms: int) -> None:
    global _worker_agent, _worker_sf
    sys.path.insert(0, project_root)
    sys.path.insert(0, str(Path(project_root) / "python"))
    from players import MLSearchPlayer, StockfishPlayer
    _worker_agent = MLSearchPlayer(
        mid_onnx, end_onnx or None, depth=ab_depth)
    _worker_sf = StockfishPlayer(elo=sf_elo, time_ms=sf_time_ms)


def _play_game(game_idx: int, max_moves: int) -> dict:
    """
    Play one game.  Returns a dict with:
      samples   list of (features_1152, value_label) — all positions both sides
      result    "1-0" / "0-1" / "1/2-1/2"
      white     name of White player
    """
    import numpy as np
    from engine import Position

    pos = Position()
    if game_idx % 2 == 0:
        white, black = _worker_agent, _worker_sf
    else:
        white, black = _worker_sf, _worker_agent

    white.new_game()
    black.new_game()

    feature_list: list[np.ndarray] = []
    ply = 0

    while not pos.is_terminal() and ply < max_moves:
        player = white if ply % 2 == 0 else black
        uci    = player.choose_move(pos)
        if not uci:
            break
        feature_list.append(np.array(pos.to_tensor(), dtype=np.float32))
        pos.make_move(uci)
        ply += 1

    # Game outcome from White's perspective
    if pos.is_terminal():
        r     = pos.result()
        value = 0.0 if math.isnan(r) else float(r)
    else:
        value = 0.0  # draw by move limit

    result_str = "1-0" if value > 0.5 else "0-1" if value < -0.5 else "1/2-1/2"
    samples = [(f, np.float32(value)) for f in feature_list]

    return {"samples": samples, "result": result_str, "white": white.name}


# ── Value-only training step ──────────────────────────────────────────────────

def _train_value(model, samples: list, steps: int, batch_size: int,
                 opt, device) -> float:
    import torch
    import torch.nn.functional as F
    import numpy as np

    feats = torch.tensor(np.stack([s[0] for s in samples]),
                         dtype=torch.float32).to(device)
    vals  = torch.tensor([s[1] for s in samples],
                         dtype=torch.float32).to(device)
    n = len(samples)
    total = 0.0

    model.train()
    for _ in range(steps):
        idx    = torch.randint(0, n, (min(batch_size, n),), device=device)
        _, v   = model(feats[idx])
        loss   = F.mse_loss(v.squeeze(-1), vals[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    model.eval()
    return total / steps


# ── Main training loop ────────────────────────────────────────────────────────

_ENDGAME_THRESHOLD = 9


def _piece_count(feat: "np.ndarray") -> int:
    return int(feat[:12 * 64].sum())


def run_sf_training(cfg: dict) -> None:
    import torch
    import numpy as np
    sys.path.insert(0, str(_PYTHON_ROOT))
    from training.model import ChessNet
    from core.utils import resolve_device

    device = resolve_device(cfg["device"])
    n_workers = int(cfg["n_workers"]) or (os.cpu_count() or 2)

    ckpt_dir = _PROJECT_ROOT / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_onnx_dir = _PROJECT_ROOT / "models" / "tmp"
    tmp_onnx_dir.mkdir(parents=True, exist_ok=True)

    # Load models from checkpoints
    def load_model(ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        m = ChessNet(n_filters=ckpt.get("n_filters", 128),
                     n_blocks =ckpt.get("n_blocks",  6))
        m.load_state_dict(ckpt["model"])
        m.to(device).eval()
        return m, ckpt

    mid_model, mid_ckpt_data = load_model(cfg["mid_ckpt"])
    end_model = end_ckpt_data = None
    if cfg.get("end_ckpt"):
        end_model, end_ckpt_data = load_model(cfg["end_ckpt"])

    mid_opt = torch.optim.Adam(mid_model.parameters(), lr=float(cfg["lr"]))
    end_opt = torch.optim.Adam(end_model.parameters(), lr=float(cfg["lr"])) \
              if end_model else None

    # CSV log
    log_path = LOG_DIR / f"sf_training_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    csv_cols = ["cycle", "games", "positions", "W", "D", "L",
                "mid_loss", "end_loss", "elapsed_s"]

    def save_ckpt(model, base_ckpt_data, name: str, cycle: int):
        import shutil
        path = ckpt_dir / f"sftrain_{name}_cycle{cycle:04d}.pt"
        data = dict(base_ckpt_data)
        data["model"] = model.state_dict()
        torch.save(data, path)
        shutil.copy2(path, ckpt_dir / f"sftrain_{name}_latest.pt")
        return str(path)

    n_cycles   = int(cfg["n_cycles"])
    cycle      = 0
    total_start = time.time()

    print(f"\n{'─'*65}")
    print(f"  Stockfish training:  ML(d{cfg['ab_depth']}) vs SF-{cfg['sf_elo']}")
    print(f"  {cfg['games_per_cycle']} games/cycle · {cfg['train_steps']} steps · "
          f"{n_workers} workers")
    print(f"{'─'*65}\n")

    while n_cycles < 0 or cycle < n_cycles:
        t_cycle = time.time()
        cycle  += 1

        # ── Export current models to ONNX for workers ──────────────────────
        mid_onnx_path = str(tmp_onnx_dir / "mid_current.onnx")
        end_onnx_path = str(tmp_onnx_dir / "end_current.onnx") \
                        if end_model else ""

        mid_model.eval()
        dummy = torch.zeros(1, 1152, device=device)
        torch.onnx.export(mid_model, dummy, mid_onnx_path,
            input_names=["features"], output_names=["policy","value"],
            dynamic_axes={"features":{0:"b"},"policy":{0:"b"},"value":{0:"b"}},
            opset_version=17, dynamo=False)
        if end_model:
            end_model.eval()
            torch.onnx.export(end_model, dummy, end_onnx_path,
                input_names=["features"], output_names=["policy","value"],
                dynamic_axes={"features":{0:"b"},"policy":{0:"b"},"value":{0:"b"}},
                opset_version=17, dynamo=False)

        # ── Play games in parallel ─────────────────────────────────────────
        n_games = int(cfg["games_per_cycle"])
        init_args = (str(_PROJECT_ROOT), mid_onnx_path, end_onnx_path,
                     int(cfg["ab_depth"]), int(cfg["sf_elo"]),
                     int(cfg["sf_time_ms"]))

        mid_samples: list = []
        end_samples: list = []
        wins = draws = losses = 0

        print(f"  Cycle {cycle:4d}  playing {n_games} games … ", end="", flush=True)
        t_play = time.time()

        try:
            with ProcessPoolExecutor(max_workers=n_workers,
                                     initializer=_init_worker,
                                     initargs=init_args) as pool:
                futures = {pool.submit(_play_game, g, int(cfg["max_moves"])): g
                           for g in range(n_games)}
                for fut in as_completed(futures):
                    try:
                        game = fut.result()
                    except Exception as e:
                        print(f"\n  [worker error] {e}")
                        continue

                    r = game["result"]
                    ml_is_white = (futures[fut] % 2 == 0)
                    if r == "1-0":
                        wins   += 1 if ml_is_white else 0
                        losses += 0 if ml_is_white else 1
                    elif r == "0-1":
                        losses += 1 if ml_is_white else 0
                        wins   += 0 if ml_is_white else 1
                    else:
                        draws += 1

                    for feat, val in game["samples"]:
                        n_pc = _piece_count(feat)
                        if n_pc < _ENDGAME_THRESHOLD:
                            end_samples.append((feat, val))
                        else:
                            mid_samples.append((feat, val))

        except KeyboardInterrupt:
            print("\n  Interrupted.")
            break

        play_time = time.time() - t_play
        total_pos = len(mid_samples) + len(end_samples)
        print(f"done ({play_time:.0f}s)  W/D/L={wins}/{draws}/{losses}  "
              f"pos={total_pos}")

        # ── Train ──────────────────────────────────────────────────────────
        mid_model.train()
        mid_loss = end_loss = float("nan")
        steps = int(cfg["train_steps"])

        if mid_samples:
            mid_loss = _train_value(mid_model, mid_samples, steps,
                                    int(cfg["batch_size"]), mid_opt, device)
        if end_model and end_samples:
            end_loss = _train_value(end_model, end_samples, steps,
                                    int(cfg["batch_size"]), end_opt, device)

        elapsed = time.time() - t_cycle
        loss_str = f"mid={mid_loss:.4f}"
        if end_model:
            loss_str += f"  end={end_loss:.4f}"
        print(f"          trained  {loss_str}  ({elapsed:.0f}s)")

        # CSV
        with log_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=csv_cols)
            if cycle == 1:
                w.writeheader()
            w.writerow({
                "cycle": cycle, "games": n_games, "positions": total_pos,
                "W": wins, "D": draws, "L": losses,
                "mid_loss": f"{mid_loss:.6f}",
                "end_loss": f"{end_loss:.6f}" if end_model else "",
                "elapsed_s": f"{elapsed:.1f}",
            })

        # Checkpoint
        if cycle % int(cfg["ckpt_every"]) == 0:
            p = save_ckpt(mid_model, mid_ckpt_data, "mid", cycle)
            print(f"          saved  {p}")
            if end_model:
                p = save_ckpt(end_model, end_ckpt_data, "end", cycle)
                print(f"          saved  {p}")

    # Final checkpoint
    p = save_ckpt(mid_model, mid_ckpt_data, "mid", cycle)
    print(f"\n  Final checkpoint → {p}")
    if end_model:
        p = save_ckpt(end_model, end_ckpt_data, "end", cycle)
        print(f"  Final checkpoint → {p}")

    total_elapsed = time.time() - total_start
    print(f"  Total time: {total_elapsed/60:.1f} min\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))
    run_sf_training(cfg)


if __name__ == "__main__":
    main()
