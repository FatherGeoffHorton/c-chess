#!/usr/bin/env python3
"""
run_auto_curriculum.py — Automated SF-eval curriculum training.

Each round:
  1. Train for cycles_per_round sf_eval cycles at Stockfish ELO T.
  2. Play a match_games match of ML vs SF at ELO T.
     Early-exit the match when the outcome is statistically certain.
  3. If ML scores >= win_threshold * match_games points → T += elo_step.
  4. Repeat until interrupted.

Run with: conda run -n AI python python/scripts/run_auto_curriculum.py
"""
from __future__ import annotations

import csv
import json
import math
import multiprocessing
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
from core.sf_eval_worker     import play_game as _sf_play_game
from core.utils              import CONFIG_DIR, LOG_DIR, ensure_dirs, kill_pool, resolve_device
from training.value_features import collect_sf_eval_samples
from training.value_net      import save_checkpoint, train_value_steps

CONFIG_FILE = CONFIG_DIR / "run_auto_curriculum.json"

DEFAULTS: dict = {
    "ckpt":             "models/checkpoints/value_latest.pt",
    "starting_elo":     1320,
    "max_elo":          0,
    "elo_step":         100,
    "win_threshold":    0.40,
    "cycles_per_round": 100,
    "match_games":      50,
    "sf_time_ms":       50,
    "match_time_ms":    100,
    "ab_depth":         4,
    "games_per_cycle":  50,
    "train_steps":      200,
    "batch_size":       256,
    "lr":               0.0001,
    "n_workers":        0,
    "buffer_cycles":    10,
    "label_scale":      400,
    "book":             "gm2001.bin",
    "book_max_ply":     20,
    "max_moves":        200,
    "device":           "",
    "ckpt_every":       5,
}

FIELDS = [
    ("ckpt",             "Checkpoint to resume  (.pt, blank=new)",           "opt_path"),
    ("starting_elo",     "Starting Stockfish ELO  (T₀)",                     "int"),
    ("max_elo",          "Maximum ELO to reach  (0 = no limit)",             "int"),
    ("elo_step",         "ELO increase on advance",                          "int"),
    ("win_threshold",    "Points fraction needed to advance  (e.g. 0.40)",   "float"),
    ("cycles_per_round", "SF-eval cycles per training round",                "int"),
    ("match_games",      "Games in the eval match",                          "int"),
    ("sf_time_ms",       "Stockfish ms/move for training",                   "int"),
    ("match_time_ms",    "Stockfish ms/move for match",                      "int"),
    ("ab_depth",         "ML search depth for eval match",                   "int"),
    ("games_per_cycle",  "SF-eval games per cycle",                          "int"),
    ("train_steps",      "Gradient steps per cycle",                         "int"),
    ("batch_size",       "Training batch size",                              "int"),
    ("lr",               "Learning rate",                                    "float"),
    ("n_workers",        "Parallel game workers  (0 = auto)",                "int"),
    ("buffer_cycles",    "Replay buffer depth  (cycles, 1 = off)",          "int"),
    ("label_scale",      "tanh label scale in centipawns  (e.g. 400)",      "int"),
    ("book",             "Opening book  (.bin, blank = none)",               "opt_path"),
    ("book_max_ply",     "Max plies to use book",                            "int"),
    ("max_moves",        "Max plies per game",                               "int"),
    ("device",           "Device  (cpu / gpu / blank = auto)",               "str"),
    ("ckpt_every",       "Save checkpoint every N cycles within a round",    "int"),
]

# ── HUD ───────────────────────────────────────────────────────────────────────

_banner:  str       = ""   # last completed round's result line
_history: list[dict] = []
_HUD_ROWS = 6
_HUD_W    = 76


def _clear() -> None:
    print("\033[2J\033[H", end="", flush=True)


def _bar(n: int, total: int, width: int = 20) -> str:
    filled = n * width // max(total, 1)
    return "█" * filled + "░" * (width - filled)


def _hud(cfg: dict, device: str, n_workers: int,
         t_start: float, log_name: str, current_elo: int) -> None:
    """Draw the static HUD through the final separator.
    Caller must print two progress lines immediately after."""
    sep = "─" * _HUD_W
    elapsed_min = (time.time() - t_start) / 60
    thresh_pct  = cfg["win_threshold"] * 100

    print(sep)
    print(f"  {_banner}" if _banner else "")
    print(sep)
    print(f"  Auto-curriculum  ·  SF-eval training → ML vs SF"
          f"  ·  {device}  ·  {n_workers} workers")
    print(f"  {cfg['cycles_per_round']} train cycles  ·  {cfg['match_games']} match games"
          f"  ·  lr {cfg['lr']}  ·  threshold {thresh_pct:.0f}%"
          f"  ·  {elapsed_min:.1f} min elapsed")
    print(f"  Current T={current_elo}"
          + (f"  (max {cfg['max_elo']})" if cfg["max_elo"] else "")
          + f"  ·  {log_name}")
    print(sep)
    print(f"  {'Rnd':>4}  {'T':>5}  {'AvgLoss':>8}  {'W':>4}  {'D':>4}  "
          f"{'L':>4}  {'Pts':>6}  {'Pct%':>6}  Action")
    print(f"  {'─'*4}  {'─'*5}  {'─'*8}  {'─'*4}  {'─'*4}  "
          f"{'─'*4}  {'─'*6}  {'─'*6}  {'─'*8}")
    for h in _history[-_HUD_ROWS:]:
        loss_s = f"{h['avg_loss']:.4f}" if not math.isnan(h['avg_loss']) else "       —"
        print(f"  {h['round']:>4}  {h['elo']:>5}  {loss_s:>8}  "
              f"{h['wins']:>4}  {h['draws']:>4}  {h['losses']:>4}  "
              f"{h['pts']:>6.1f}  {h['pct']*100:>5.1f}%  {h['action']}")
    for _ in range(_HUD_ROWS - len(_history[-_HUD_ROWS:])):
        print()
    print(sep)
    # Caller prints two progress lines here


def _init_progress(line1: str, line2: str) -> None:
    """Print initial two progress lines after _hud(). Cursor ends on line2 (no newline)."""
    print(f"  {line1}\n  {line2}", end="", flush=True)


def _set_progress(line1: str | None = None, line2: str | None = None) -> None:
    """Update one or both progress lines in place. Cursor must be at end of line2."""
    if line1 is not None and line2 is not None:
        print(f"\033[A\r  {line1}\033[K\n\r  {line2}\033[K", end="", flush=True)
    elif line1 is not None:
        print(f"\033[A\r  {line1}\033[K\n", end="", flush=True)
    elif line2 is not None:
        print(f"\r  {line2}\033[K", end="", flush=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _resolve_book(book_cfg: str) -> str:
    if not book_cfg:
        return ""
    p = Path(book_cfg)
    if p.is_absolute():
        return str(p) if p.exists() else ""
    full = _PROJECT_ROOT / book_cfg
    return str(full) if full.exists() else ""


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    global _banner
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    import numpy as np
    import torch
    from core.ml_vs_sf import init_worker as _ml_init, play_game as _ml_play_game
    from training.value_net import ValueNet

    device        = resolve_device(cfg["device"] or None)
    n_workers     = int(cfg["n_workers"]) or max(1, (os.cpu_count() or 2) // 2)
    _ctx          = multiprocessing.get_context("spawn")
    steps         = int(cfg["train_steps"])
    batch_size    = int(cfg["batch_size"])
    n_games       = int(cfg["games_per_cycle"])
    buffer_cycles = max(1, int(cfg["buffer_cycles"]))
    label_scale   = max(1, int(cfg["label_scale"]))
    max_moves     = int(cfg["max_moves"])
    ckpt_every    = int(cfg["ckpt_every"])
    cycles_pr     = int(cfg["cycles_per_round"])
    match_games   = int(cfg["match_games"])
    win_threshold = float(cfg["win_threshold"])
    elo_step      = int(cfg["elo_step"])
    max_elo       = int(cfg["max_elo"])
    ab_depth      = int(cfg["ab_depth"])
    match_time_ms = int(cfg["match_time_ms"])
    current_elo   = int(cfg["starting_elo"])
    book_path     = _resolve_book(cfg.get("book", ""))
    book_max_ply  = int(cfg.get("book_max_ply", 20))

    ckpt_rel  = cfg["ckpt"]
    ckpt_path = (Path(ckpt_rel) if Path(ckpt_rel).is_absolute()
                 else _PROJECT_ROOT / ckpt_rel) if ckpt_rel else None

    if ckpt_path and ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        net  = ValueNet(hidden=tuple(ckpt.get("hidden", (512, 256, 128))))
        net.load_state_dict(ckpt["model"])
        global_cycle = ckpt.get("cycle", 0)
    else:
        net = ValueNet()
        global_cycle = 0

    net.to(device).eval()
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["lr"]))

    log_path = LOG_DIR / f"curriculum_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_cols = ["round", "elo", "avg_loss", "wins", "draws", "losses",
                "points", "pct", "action"]

    t_total = time.time()
    rnd     = 0

    try:
        while True:
            rnd += 1
            sf_time_ms = int(cfg["sf_time_ms"])
            game_args  = (max_moves, current_elo, sf_time_ms,
                          label_scale, book_path, book_max_ply)

            # ── Training phase ────────────────────────────────────────────────
            _replay: deque[list] = deque(maxlen=buffer_cycles)
            total_loss     = 0.0
            trained_cycles = 0

            _clear()
            _hud(cfg, device, n_workers, t_total, log_path.name, current_elo)
            _init_progress(
                f"[{_bar(0, cycles_pr)}] 0/{cycles_pr} cycles",
                f"[{_bar(0, n_games)}] 0/{n_games} games",
            )

            for local_cycle in range(1, cycles_pr + 1):
                global_cycle += 1
                _set_progress(
                    f"[{_bar(local_cycle - 1, cycles_pr)}] {local_cycle}/{cycles_pr} cycles",
                    f"[{_bar(0, n_games)}] 0/{n_games} games",
                )

                samples: list = []
                pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=_ctx)
                futs = {pool.submit(_sf_play_game, i, *game_args): i
                        for i in range(n_games)}
                try:
                    done_count = 0
                    for fut in as_completed(futs):
                        done_count += 1
                        try:
                            game = fut.result()
                        except Exception:
                            import traceback
                            traceback.print_exc(file=sys.stderr)
                            for f in futs:
                                f.cancel()
                            kill_pool(pool)
                            raise
                        samples.extend(collect_sf_eval_samples(game))
                        _set_progress(
                            line2=f"[{_bar(done_count, n_games)}] {done_count}/{n_games} games",
                        )
                except KeyboardInterrupt:
                    kill_pool(pool)
                    raise
                finally:
                    pool.shutdown(wait=False)

                _replay.append(samples)
                all_samples = [s for cyc in _replay for s in cyc]
                loss = train_value_steps(net, opt, all_samples, steps, batch_size, device)
                if not math.isnan(loss):
                    total_loss     += loss
                    trained_cycles += 1

                if global_cycle % ckpt_every == 0:
                    save_checkpoint(net, global_cycle)

            saved    = save_checkpoint(net, global_cycle)
            avg_loss = total_loss / trained_cycles if trained_cycles else float("nan")

            # ── Match phase ───────────────────────────────────────────────────
            ml_init_args = (str(_PROJECT_ROOT), str(saved), ab_depth,
                            current_elo, match_time_ms, book_path, book_max_ply)

            _clear()
            _hud(cfg, device, n_workers, t_total, log_path.name, current_elo)
            _init_progress(
                f"── match vs SF-{current_elo} ──",
                f"[{_bar(0, match_games)}] 0/{match_games}  W0/D0/L0",
            )

            wins = draws = losses = 0
            pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=_ctx,
                                       initializer=_ml_init,
                                       initargs=ml_init_args)
            futs = [pool.submit(_ml_play_game, i, max_moves)
                    for i in range(match_games)]
            try:
                for fut in as_completed(futs):
                    try:
                        game = fut.result()
                    except Exception:
                        import traceback
                        traceback.print_exc(file=sys.stderr)
                        losses += 1
                        continue
                    r, ml_w = game["result"], game["ml_is_white"]
                    if   r == "1-0":  wins   += ml_w;   losses += (not ml_w)
                    elif r == "0-1":  losses += ml_w;   wins   += (not ml_w)
                    else:             draws  += 1

                    done = wins + draws + losses
                    pts  = wins + draws * 0.5
                    rem  = match_games - done
                    _set_progress(
                        line2=(f"[{_bar(done, match_games)}] {done}/{match_games}"
                               f"  W{wins}/D{draws}/L{losses}"),
                    )

                    # Early exit when outcome is certain
                    if pts / match_games >= win_threshold:          # can't fall below
                        for f in futs: f.cancel()
                        break
                    if (pts + rem) / match_games < win_threshold:   # can't reach threshold
                        for f in futs: f.cancel()
                        break
            except KeyboardInterrupt:
                kill_pool(pool)
                raise
            finally:
                pool.shutdown(wait=False)

            total_pts = wins + draws * 0.5
            total_gms = wins + draws + losses
            pct       = total_pts / total_gms if total_gms else 0.0

            # ── Advancement logic ─────────────────────────────────────────────
            if pct >= win_threshold:
                if max_elo and current_elo >= max_elo:
                    action = "cap"
                else:
                    current_elo += elo_step
                    action = f"T→{current_elo}"
            else:
                action = "hold"

            # ── Log ───────────────────────────────────────────────────────────
            elo_logged = current_elo - elo_step if action.startswith("T→") else current_elo
            write_header = not log_path.exists()
            with log_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=log_cols)
                if write_header:
                    w.writeheader()
                w.writerow({"round": rnd, "elo": elo_logged,
                            "avg_loss": f"{avg_loss:.6f}",
                            "wins": wins, "draws": draws, "losses": losses,
                            "points": f"{total_pts:.1f}",
                            "pct":    f"{pct:.4f}",
                            "action": action})

            _history.append({"round": rnd, "elo": elo_logged,
                             "avg_loss": avg_loss,
                             "wins": wins, "draws": draws, "losses": losses,
                             "pts": total_pts, "pct": pct, "action": action})

            _banner = (f"● Round {rnd} done"
                       f"  W{wins}/D{draws}/L{losses}"
                       f"  {pct*100:.1f}%  → {action}")

    except KeyboardInterrupt:
        pass

    save_checkpoint(net, global_cycle)
    print(f"\n\n  Done — {rnd} rounds, {global_cycle} total cycles, "
          f"T={current_elo}  ({(time.time()-t_total)/60:.1f} min)")
    print(f"  Log: {log_path}")


if __name__ == "__main__":
    main()
