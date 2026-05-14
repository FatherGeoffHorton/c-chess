#!/usr/bin/env python3
"""
run_retrograde.py — Train ValueNet via retrograde self-play.

Each iteration:
  1. Play n_games of self-play at depth D (two-pass batch GPU eval).
     Draws and games reaching MAX_PLIES are discarded.
  2. Label every position with outcome_stm × γ^(plies_from_terminal).
     γ < 1 down-weights positions far from the end where imprecise play
     may have influenced the result.
  3. Train ValueNet for one epoch on those labels.
  4. Save checkpoint every ckpt_every iterations; always update
     retrograde_latest.pt so workers use fresh weights each iteration.

Run with:  conda run -n AI python python/scripts/run_retrograde.py
"""
from __future__ import annotations

import csv
import itertools
import json
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait as cf_wait
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))

from core.config_tui import run_config_tui
from core.utils import LOG_DIR, CKPT_DIR, CONFIG_DIR, kill_pool, resolve_device, ensure_dirs

CONFIG_FILE = CONFIG_DIR / "run_retrograde.json"
MAX_PLIES   = 200

DEFAULTS: dict = {
    "depth":        4,
    "n_games":      100,
    "n_iters":      50,
    "ckpt_every":   10,
    "batch_size":   512,
    "lr":           1e-3,
    "gamma":        0.98,
    "min_samples":       2000,
    "buffer_size":       20000,
    "resign_threshold":  1500,
    "resign_consec":     8,
    "n_workers":         0,
    "device":       "",
    "ckpt":         "models/checkpoints/value_latest.pt",
    "book":         "gm2001.bin",
    "book_max_ply": 20,
    "temperature":  0.5,
    "tb_path":      "",
}

FIELDS = [
    ("depth",        "AB search depth",                                     "int"),
    ("n_games",      "Decisive games per iter (target)",                    "int"),
    ("n_iters",      "Training iterations  (0 = run until interrupted)",    "int"),
    ("ckpt_every",   "Save checkpoint every N iters",                       "int"),
    ("batch_size",   "Mini-batch size",                                     "int"),
    ("lr",           "Learning rate",                                       "float"),
    ("gamma",        "Retrograde decay per ply  (recommended: 0.97–0.99)", "float"),
    ("min_samples",      "Min buffer positions before training starts",      "int"),
    ("buffer_size",      "Rolling buffer size  (0 = unlimited)",             "int"),
    ("resign_threshold", "Resign when |eval| >= N cp  (0 = off)",            "int"),
    ("resign_consec",    "Consecutive plies above threshold to resign",      "int"),
    ("n_workers",        "Parallel workers  (0 = auto)",                     "int"),
    ("device",       "Device  (blank=auto, cpu, gpu)",                      "str"),
    ("ckpt",         "Checkpoint to resume  (blank=new)",                   "opt_path"),
    ("book",         "Opening book  (.bin, blank = none)",                  "opt_path"),
    ("book_max_ply", "Max plies to use book",                               "int"),
    ("temperature",  "Move sampling temperature  (0 = greedy)",             "float"),
    ("tb_path",      "Syzygy tablebase directory  (blank = off)",            "opt_path"),
]

# ── Worker ────────────────────────────────────────────────────────────────────

# Per-process checkpoint cache: avoids reloading weights on every future call
# within an iteration.  Keyed on (path, mtime) so a new file is detected.
_worker_cache: dict = {}


def _retrograde_worker(args: tuple) -> tuple[list[tuple], int]:
    """Play n_games of self-play; return (data, n_decisive).

    data: (feature_array, label) pairs from decisive games only.
    label = outcome_stm × gamma^(plies_from_terminal).

    Uses two-pass batch GPU eval for move quality:
      Pass 1  — C++ heuristic search; collect depth-0 leaf tensors.
      GPU eval — batch forward pass over all leaves.
      Pass 2  — re-search with cached values; use result as the played move.
    Move diversity via heuristic temperature sampling (same as imitation).
    """
    (n_games, depth, project_root, ckpt_path,
     book_path, book_max_ply, temperature, device, gamma,
     resign_threshold, resign_consec, tb_path) = args

    import math as _math
    import numpy as _np
    import os as _os
    from pathlib import Path as _Path
    # Limit BLAS threads so parallel workers don't saturate the CPU
    _os.environ.setdefault("OMP_NUM_THREADS", "2")
    _os.environ.setdefault("MKL_NUM_THREADS", "2")
    sys.path.insert(0, project_root)
    sys.path.insert(0, str(_Path(project_root) / "python"))

    from engine import (Position,
                        set_collect_mode, get_and_clear_leaf_batch,
                        set_eval_cache, clear_eval_cache, clear_tt,
                        syzygy_init, syzygy_probe_wdl)
    from training.value_features import compute_features

    book = None
    if book_path:
        from core.opening_book import OpeningBook
        book = OpeningBook(book_path)

    tb_ok = bool(tb_path and syzygy_init(tb_path) > 0)

    net = None
    if ckpt_path:
        import torch
        from training.value_net import load_checkpoint
        cache_key = (ckpt_path, os.path.getmtime(ckpt_path))
        if cache_key not in _worker_cache:
            _worker_cache.clear()   # discard stale entry
            loaded, _ = load_checkpoint(ckpt_path, device)
            loaded.eval()
            _worker_cache[cache_key] = loaded
        net = _worker_cache[cache_key]

    def _sample_move(pos, legal, white_to_move):
        scores = []
        for mv in legal:
            pos.make_move(mv)
            if pos.is_terminal():
                r = pos.result()
                s = 0.0 if _math.isnan(r) else float(r)
            else:
                s = _math.tanh(pos.evaluate() / 600.0)
            pos.unmake_move()
            scores.append(s if white_to_move else -s)
        arr = _np.array(scores, dtype=_np.float64) / temperature
        arr -= arr.max()
        probs = _np.exp(arr)
        probs /= probs.sum()
        return legal[_np.random.choice(len(legal), p=probs)]

    # games[i] = [pos, ply, [(features, white_to_move), ...]]
    games: list = []
    for _ in range(n_games):
        pos = Position()
        ply = 0
        if book is not None:
            while ply < book_max_ply:
                mv = book.probe(pos.hash())
                if not mv:
                    break
                pos.make_move(mv)
                ply += 1
        games.append([pos, ply, []])

    active          = [not g[0].is_terminal() and g[1] < MAX_PLIES for g in games]
    consec_resign   = [0]    * len(games)
    resign_outcomes = [None] * len(games)

    try:
        while any(active):
            # ── Pass 1: C++ heuristic search; collect depth-0 leaf tensors ───
            all_hashes: list[int] = []
            all_raw:    list      = []
            batch: list[tuple]    = []

            set_collect_mode(True)
            for i, (is_active, (pos, _ply, _rec)) in enumerate(zip(active, games)):
                if not is_active:
                    continue
                root_tensor   = pos.to_tensor()
                white_to_move = pos.fen().split()[1] == 'w'
                move_h, _, _, _ = pos.search(depth, 0)
                leaves = get_and_clear_leaf_batch()
                all_hashes.extend(h for h, _ in leaves)
                all_raw.extend(t   for _, t in leaves)
                batch.append((i, white_to_move, root_tensor, move_h))
            set_collect_mode(False)

            # ── GPU batch eval ────────────────────────────────────────────────
            if net is not None and all_raw:
                import torch
                feats = _np.stack(
                    [compute_features(t) for t in all_raw]
                ).astype(_np.float32)
                with torch.no_grad():
                    vals = net(
                        torch.from_numpy(feats).to(device)
                    ).squeeze(1).tolist()
                cache: dict[int, float] = {h: v for h, v in zip(all_hashes, vals)}
                clear_tt()
                set_eval_cache(cache)

            # ── Pass 2: re-search with cache; record position; advance ────────
            for (i, white_to_move, root_tensor, move_h) in batch:
                pos = games[i][0]

                move = (pos.search(depth, 0)[0]
                        if net is not None and all_raw else move_h)

                if not move:
                    active[i] = False
                    continue

                games[i][2].append((compute_features(root_tensor).copy(),
                                    white_to_move))

                if temperature > 0.0:
                    legal = pos.legal_moves()
                    if len(legal) > 1:
                        move = _sample_move(pos, legal, white_to_move)

                pos.make_move(move)
                games[i][1] += 1
                if pos.is_terminal() or games[i][1] >= MAX_PLIES:
                    active[i] = False
                elif tb_ok:
                    wdl = syzygy_probe_wdl(pos)
                    if wdl is not None:
                        if wdl != 0:
                            resign_outcomes[i] = float(wdl)
                        active[i] = False
                elif resign_threshold > 0:
                    ev = pos.evaluate()
                    if abs(ev) >= resign_threshold:
                        consec_resign[i] += 1
                        if consec_resign[i] >= resign_consec:
                            resign_outcomes[i] = 1.0 if ev > 0 else -1.0
                            active[i] = False
                    else:
                        consec_resign[i] = 0

            if net is not None and all_raw:
                clear_eval_cache()

    finally:
        set_collect_mode(False)
        clear_eval_cache()
        clear_tt()

    # ── Retrograde labeling ───────────────────────────────────────────────────
    data:      list[tuple] = []
    n_decisive = 0
    for idx, (pos, _ply, recorded) in enumerate(games):
        ro = resign_outcomes[idx]
        if ro is not None:
            outcome_white = ro
        elif pos.is_terminal():
            r = pos.result()
            if _math.isnan(r) or r == 0.0:
                continue                # drawn game — discard
            outcome_white = float(r)
        else:
            continue                    # hit MAX_PLIES — treat as draw
        n_decisive += 1
        T = len(recorded)
        for t, (feats, wtm) in enumerate(recorded):
            outcome_stm = outcome_white if wtm else -outcome_white
            label = float(outcome_stm * gamma ** (T - t))
            data.append((feats, label))

    return data, n_decisive


# ── Data collection ───────────────────────────────────────────────────────────

def collect_data(n_decisive_target: int, depth: int, n_workers: int, ckpt_path: str,
                 book_path: str, book_max_ply: int, temperature: float,
                 device: str, gamma: float,
                 resign_threshold: int, resign_consec: int,
                 tb_path: str) -> tuple[list[tuple], int, int]:
    """Play games until n_decisive_target decisive results are collected.

    Returns (data, n_decisive, n_total).
    """
    chunk_size = max(5, n_decisive_target // 3)   # games per submitted batch
    n_inflight = n_workers                        # keep exactly n_workers futures running
    root_str   = str(_PROJECT_ROOT)
    all_data:  list[tuple] = []
    n_decisive = 0
    n_total    = 0
    t0         = time.time()

    def _hud() -> None:
        elapsed = time.time() - t0
        clock   = time.strftime("%H:%M:%S")
        t_str   = (f"{int(elapsed)//60}m{int(elapsed)%60:02d}s"
                   if elapsed >= 60 else f"{elapsed:.0f}s")
        filled  = n_decisive * 20 // n_decisive_target if n_decisive_target else 0
        bar     = "█" * filled + "░" * (20 - filled)
        dec_pct = f"{100 * n_decisive // n_total}%" if n_total else "—%"
        print(f"\r  [{bar}]  {n_decisive}/{n_decisive_target} dec"
              f"  ({n_total} total, {dec_pct})"
              f"  {len(all_data)} pos"
              f"  {clock}  {t_str}   ",
              end="", flush=True)

    def _submit(pool):
        return pool.submit(_retrograde_worker,
                           (chunk_size, depth, root_str, ckpt_path,
                            book_path, book_max_ply, temperature, "cpu", gamma,
                            resign_threshold, resign_consec, tb_path))

    ctx  = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx)
    pending = {_submit(pool) for _ in range(n_inflight)}
    _hud()
    try:
        while pending:
            done, pending = cf_wait(pending, timeout=5.0)
            for fut in done:
                batch_data, batch_dec = fut.result()
                all_data.extend(batch_data)
                n_decisive += batch_dec
                n_total    += chunk_size
            # Keep dispatching until target is met
            while n_decisive < n_decisive_target and len(pending) < n_inflight:
                pending.add(_submit(pool))
            _hud()
    except KeyboardInterrupt:
        kill_pool(pool)
        raise
    finally:
        pool.shutdown(wait=False)

    elapsed = time.time() - t0
    t_str   = (f"{int(elapsed)//60}m{int(elapsed)%60:02d}s"
               if elapsed >= 60 else f"{elapsed:.0f}s")
    dec_pct = f"{100 * n_decisive // n_total}%" if n_total else "—%"
    print(f"\r  {n_decisive} decisive  ·  {n_total} total ({dec_pct})"
          f"  ·  {len(all_data)} positions  ·  {t_str}{' ' * 10}")
    return all_data, n_decisive, n_total


# ── Training ──────────────────────────────────────────────────────────────────

def train_epoch(net, optimizer, data: list[tuple],
                batch_size: int, device: str) -> float:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader

    feats_np = np.stack([d[0] for d in data]).astype(np.float32)
    vals_np  = np.array([d[1]  for d in data], dtype=np.float32)
    feats_t  = torch.from_numpy(feats_np).to(device)
    vals_t   = torch.from_numpy(vals_np).to(device).unsqueeze(1)

    loader = DataLoader(TensorDataset(feats_t, vals_t),
                        batch_size=batch_size, shuffle=True)
    net.train()
    total_loss = 0.0
    for x, y in loader:
        optimizer.zero_grad()
        loss = F.mse_loss(net(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    net.eval()
    return total_loss / len(loader)


def _save_net(net, step: int, path: Path) -> None:
    import torch as _torch
    _torch.save({"model": net.state_dict(),
                 "hidden": list(net.hidden),
                 "cycle":  step}, path)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_training(cfg: dict) -> None:
    depth              = int(cfg["depth"])
    n_decisive_target  = int(cfg["n_games"])
    n_iters            = int(cfg["n_iters"])
    ckpt_every   = int(cfg.get("ckpt_every", 10))
    batch_size   = int(cfg["batch_size"])
    lr           = float(cfg["lr"])
    gamma        = float(cfg["gamma"])
    min_samples       = int(cfg.get("min_samples", 2000))
    buffer_size       = int(cfg.get("buffer_size", 20000))
    resign_threshold  = int(cfg.get("resign_threshold", 1500))
    resign_consec     = int(cfg.get("resign_consec", 8))
    tb_path           = cfg.get("tb_path", "").strip()
    n_workers         = int(cfg.get("n_workers", 0)) or min(4, os.cpu_count() or 2)
    device       = resolve_device(cfg.get("device") or None)
    ckpt_path    = cfg.get("ckpt", "").strip()
    book_path    = cfg.get("book", "").strip()
    book_max_ply = int(cfg.get("book_max_ply", 20))
    temperature  = float(cfg.get("temperature", 0.5))

    ckpt_dir = _PROJECT_ROOT / CKPT_DIR
    if ckpt_path and not Path(ckpt_path).is_absolute():
        candidate = _PROJECT_ROOT / ckpt_path
        ckpt_path = str(candidate) if candidate.exists() else ckpt_path
    if book_path and not Path(book_path).is_absolute():
        candidate = _PROJECT_ROOT / book_path
        book_path = str(candidate) if candidate.exists() else ""

    W = 80
    print(f"\n{'─' * W}")
    iters_str = "∞" if n_iters == 0 else str(n_iters)
    print(f"  Retrograde  d={depth}  γ={gamma}  "
          f"{n_decisive_target} decisive/iter  {iters_str} iters  device={device}")
    tb_str = Path(tb_path).name if tb_path else "off"
    print(f"  buffer {buffer_size or '∞'}  min_samples {min_samples}"
          f"  resign ≥{resign_threshold}cp × {resign_consec}  TB {tb_str}")
    print(f"{'─' * W}")
    print(f"  {'Iter':>4}  {'Dec/Ttl':>9}  {'Buf':>6}  {'Loss':>10}"
          f"  {'Elapsed':>8}  {'Clock':>8}  Checkpoint")
    print(f"{'─' * W}", flush=True)

    import torch
    from training.value_net import ValueNet, load_checkpoint

    if ckpt_path and Path(ckpt_path).exists():
        net, start_step = load_checkpoint(ckpt_path, device)
        print(f"  Resumed from {Path(ckpt_path).name}  (step {start_step})",
              flush=True)
    else:
        net        = ValueNet().to(device)
        start_step = 0

    optimizer   = torch.optim.Adam(net.parameters(), lr=lr)
    csv_path    = LOG_DIR / f"retrograde_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    csv_rows:   list[dict] = []
    step        = start_step
    worker_ckpt = ckpt_path   # updated to retrograde_latest.pt after each iter
    buffer:     list[tuple] = []

    iter_seq = itertools.count() if n_iters == 0 else range(n_iters)
    try:
        for it in iter_seq:
            t0 = time.time()
            data, n_decisive, n_total = collect_data(
                n_decisive_target, depth, n_workers, worker_ckpt,
                book_path, book_max_ply, temperature, device, gamma,
                resign_threshold, resign_consec, tb_path)

            elapsed = time.time() - t0
            t_str   = (f"{elapsed:.1f}s" if elapsed < 60
                       else f"{int(elapsed) // 60}m{int(elapsed) % 60:02d}s")
            clock   = time.strftime("%H:%M:%S")

            # Accumulate into rolling buffer
            buffer.extend(data)
            if buffer_size > 0 and len(buffer) > buffer_size:
                buffer = buffer[-buffer_size:]

            if len(buffer) < min_samples:
                print(f"  {it + 1:>4}  {n_decisive:>3}/{n_total:<5}  "
                      f"{len(buffer):>6}  {'(filling)':>10}  {t_str:>8}  {clock}",
                      flush=True)
                continue

            loss = train_epoch(net, optimizer, buffer, batch_size, device)
            step    += 1
            is_last  = (n_iters > 0 and it + 1 == n_iters)

            # Always update retrograde_latest.pt so next iter's workers are current
            latest_path = ckpt_dir / "retrograde_latest.pt"
            _save_net(net, step, latest_path)
            worker_ckpt = str(latest_path)

            if step % ckpt_every == 0 or is_last:
                ckpt_out  = ckpt_dir / f"retrograde_{step:06d}.pt"
                shutil.copy2(latest_path, ckpt_out)
                ckpt_name = ckpt_out.name
            else:
                ckpt_name = ""

            print(f"  {step:>4}  {n_decisive:>3}/{n_total:<5}  "
                  f"{len(buffer):>6}  {loss:>10.6f}  {t_str:>8}  {clock}  {ckpt_name}",
                  flush=True)
            csv_rows.append({
                "iter":             step,
                "n_decisive_target": n_decisive_target,
                "n_decisive":       n_decisive,
                "n_total":          n_total,
                "buf_size":         len(buffer),
                "train_loss":       f"{loss:.6f}",
                "elapsed_s":        f"{elapsed:.1f}",
                "ckpt":             ckpt_name,
            })

    except KeyboardInterrupt:
        print(f"\n  Interrupted at step {step}.")

    print(f"{'─' * W}")
    if csv_rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"  CSV → {csv_path}")
    print(f"  Latest → {ckpt_dir / 'retrograde_latest.pt'}")
    print()


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))
    run_training(cfg)


if __name__ == "__main__":
    main()
