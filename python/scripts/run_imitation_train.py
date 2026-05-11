#!/usr/bin/env python3
"""
run_imitation_train.py — Imitation-train ValueNet on ML-guided alpha-beta self-play.

Each iteration:
  1. Collect n_games of self-play: at every position, run depth-N search
     (leaf eval = teacher net, or raw C++ heuristic if no teacher) and record
     (features, tanh(score_stm / 600)) as the training target.
  2. Train ValueNet for one epoch on all collected (feature, target) pairs.
  3. Save checkpoint every ckpt_every iterations and always after the last.

Run with:  conda run -n AI python python/scripts/run_imitation_train.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))

from core.config_tui import run_config_tui
from core.utils import LOG_DIR, CKPT_DIR, CONFIG_DIR, resolve_device, ensure_dirs

CONFIG_FILE = CONFIG_DIR / "run_imitation_train.json"
MAX_PLIES   = 200

DEFAULTS: dict = {
    "depth":         4,
    "n_games":       100,
    "n_iters":       20,
    "ckpt_every":    10,
    "batch_size":    512,
    "lr":            1e-3,
    "n_workers":     0,
    "device":        "",
    "ckpt":          "",
    "teacher_ckpt":  "",
    "book":          "gm2001.bin",
    "book_max_ply":  20,
    "temperature":   0.5,
}

FIELDS = [
    ("depth",        "AB search depth for data generation",         "int"),
    ("n_games",      "Games per iteration",                         "int"),
    ("n_iters",      "Training iterations",                         "int"),
    ("ckpt_every",   "Save checkpoint every N iters",               "int"),
    ("batch_size",   "Mini-batch size",                             "int"),
    ("lr",           "Learning rate",                               "float"),
    ("n_workers",    "Parallel workers  (0 = auto)",                "int"),
    ("device",       "Device  (blank=auto, cpu, gpu)",              "str"),
    ("ckpt",         "Student checkpoint to resume  (blank=new)",   "opt_path"),
    ("teacher_ckpt", "Teacher checkpoint  (blank = raw heuristic)", "opt_path"),
    ("book",         "Opening book  (.bin, blank = none)",          "opt_path"),
    ("book_max_ply", "Max plies to use book",                       "int"),
    ("temperature",  "Move sampling temperature  (0 = greedy)",     "float"),
]

# ── Worker ────────────────────────────────────────────────────────────────────

def _collect_worker(args: tuple) -> list[tuple]:
    """Play n_games of depth-N search self-play; return (feature_871, target) pairs.

    When a teacher checkpoint is provided all games advance one ply at a time:
      Pass 1  – C++ heuristic search collects depth-0 leaf tensors for every
                active game position in a single sweep.
      GPU eval – all leaves are batch-evaluated by the teacher net in one call.
      Pass 2  – each game's search re-runs with cached GPU values; the result
                becomes the training label.
    Without a teacher the two-pass protocol is skipped and the C++ heuristic
    score is used directly as the label (round 1 / baseline behaviour).
    """
    n_games, depth, project_root, teacher_ckpt, book_path, book_max_ply, temperature, device = args
    # MPS cannot be used in forked worker processes; fall back to CPU.
    eval_device = "cpu" if device == "mps" else device
    import math as _math
    import numpy as _np
    from pathlib import Path as _Path
    sys.path.insert(0, project_root)
    sys.path.insert(0, str(_Path(project_root) / "python"))

    from engine import (Position,
                        set_collect_mode, get_and_clear_leaf_batch,
                        set_eval_cache, clear_eval_cache, clear_tt)
    from training.value_features import compute_features, FEATURE_SIZE

    book = None
    if book_path:
        from core.opening_book import OpeningBook
        book = OpeningBook(book_path)

    teacher = None
    _eval_fn = None
    if teacher_ckpt:
        import torch
        from training.value_net import load_checkpoint
        teacher, _ = load_checkpoint(teacher_ckpt, eval_device)
        teacher.eval()

        @torch.inference_mode()
        def _eval_fn(tensor_raw) -> float:
            """Direct 1-ply teacher eval used only by _sample_move (pure Python)."""
            feats = compute_features(tensor_raw)
            x = torch.from_numpy(feats.astype(_np.float32)).unsqueeze(0).to(eval_device)
            return float(teacher(x)[0, 0])

    def _sample_move(pos, legal, white_to_move):
        """Softmax over 1-ply evaluations; returns a move from legal."""
        scores = []
        for mv in legal:
            pos.make_move(mv)
            if pos.is_terminal():
                r = pos.result()
                s = 0.0 if _math.isnan(r) else float(r)
            elif _eval_fn is not None:
                s = _eval_fn(pos.to_tensor())
            else:
                s = _math.tanh(pos.evaluate() / 600.0)
            pos.unmake_move()
            scores.append(s if white_to_move else -s)
        arr = _np.array(scores, dtype=_np.float64) / temperature
        arr -= arr.max()
        probs = _np.exp(arr)
        probs /= probs.sum()
        return legal[_np.random.choice(len(legal), p=probs)]

    # ── Initialise all games (apply book once up front) ───────────────────────
    # Each game is a mutable list [Position, ply] so we can update ply in place.
    games: list[list] = []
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
        games.append([pos, ply])

    active = [not g[0].is_terminal() and g[1] < MAX_PLIES for g in games]

    data: list[tuple] = []
    try:
        while any(active):
            # ── Pass 1: C++ heuristic search; collect depth-0 leaf tensors ───
            all_hashes: list[int] = []
            all_raw:    list      = []   # raw 1152-float tensors
            # Per active game: (game_idx, white_to_move, root_tensor,
            #                   move_from_pass1, score_from_pass1)
            batch: list[tuple] = []

            set_collect_mode(True)
            for i, (is_active, (pos, ply)) in enumerate(zip(active, games)):
                if not is_active:
                    continue
                root_tensor   = pos.to_tensor()
                white_to_move = pos.fen().split()[1] == 'w'
                move_h, score_h, _, _ = pos.search(depth, 0)
                leaves = get_and_clear_leaf_batch()
                all_hashes.extend(h for h, _ in leaves)
                all_raw.extend(t   for _, t in leaves)
                batch.append((i, white_to_move, root_tensor, move_h, score_h))
            set_collect_mode(False)

            # ── GPU batch eval ────────────────────────────────────────────────
            # Build hash→value cache from a single teacher forward pass.
            if teacher is not None and all_raw:
                import torch
                feats = _np.stack(
                    [compute_features(t) for t in all_raw]
                ).astype(_np.float32)
                with torch.no_grad():
                    vals = teacher(torch.from_numpy(feats).to(eval_device)).squeeze(1).tolist()
                cache: dict[int, float] = {}
                for h, v in zip(all_hashes, vals):
                    cache[h] = v          # deduplicates transpositions automatically
                # Clear TT so heuristic scores from pass 1 don't cause wrong
                # cut-offs when pass 2 propagates the neural-net cache values.
                clear_tt()
                set_eval_cache(cache)

            # ── Pass 2: cache-backed re-search → training label + advance ────
            for (i, white_to_move, root_tensor, move_h, score_h) in batch:
                pos = games[i][0]

                if teacher is not None and all_raw:
                    move, score_white, _, _ = pos.search(depth, 0)
                else:
                    move, score_white = move_h, score_h

                if not move:
                    active[i] = False
                    continue

                score_stm = score_white if white_to_move else -score_white
                target    = float(_math.tanh(score_stm / 600.0))
                data.append((compute_features(root_tensor).copy(), target))

                if temperature > 0.0:
                    legal = pos.legal_moves()
                    if len(legal) > 1:
                        move = _sample_move(pos, legal, white_to_move)

                pos.make_move(move)
                games[i][1] += 1
                active[i] = not pos.is_terminal() and games[i][1] < MAX_PLIES

            if teacher is not None and all_raw:
                clear_eval_cache()

    finally:
        set_collect_mode(False)
        clear_eval_cache()
        clear_tt()

    return data


def _split(n: int, k: int) -> list[int]:
    base, rem = divmod(n, k)
    return [base + (1 if i < rem else 0) for i in range(k)]


def collect_data(n_games: int, depth: int, n_workers: int,
                 teacher_ckpt: str, book_path: str, book_max_ply: int,
                 temperature: float, device: str = "cpu") -> list[tuple]:
    batches  = _split(n_games, n_workers)
    root_str = str(_PROJECT_ROOT)
    all_data: list[tuple] = []
    n_done   = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_collect_worker,
                            (b, depth, root_str, teacher_ckpt,
                             book_path, book_max_ply, temperature, device))
                for b in batches]
        for fut in as_completed(futs):
            all_data.extend(fut.result())
            n_done += 1
            filled = n_done * 20 // len(batches)
            bar    = "█" * filled + "░" * (20 - filled)
            print(f"\r  [{bar}] {n_done}/{len(batches)} batches  "
                  f"({len(all_data)} pos)\033[K", end="", flush=True)
    print(f"\r  {len(all_data)} positions from {n_games} games{' ' * 30}")
    return all_data


# ── Training ──────────────────────────────────────────────────────────────────

def train_epoch(net, optimizer, data: list[tuple],
                batch_size: int, device: str) -> float:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader

    feats_np = np.stack([d[0] for d in data]).astype(np.float32)
    vals_np  = np.array([d[1] for d in data], dtype=np.float32)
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


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_training(cfg: dict, save_ckpts: bool = True) -> tuple:
    depth        = int(cfg["depth"])
    n_games      = int(cfg["n_games"])
    n_iters      = int(cfg["n_iters"])
    ckpt_every   = int(cfg.get("ckpt_every", 10))
    batch_size   = int(cfg["batch_size"])
    lr           = float(cfg["lr"])
    n_workers    = int(cfg.get("n_workers", 0)) or (os.cpu_count() or 2)
    device       = resolve_device(cfg.get("device") or None)
    ckpt_path    = cfg.get("ckpt", "").strip()
    teacher_ckpt = cfg.get("teacher_ckpt", "").strip()
    book_path    = cfg.get("book", "").strip()
    book_max_ply = int(cfg.get("book_max_ply", 20))
    temperature  = float(cfg.get("temperature", 0.0))
    if book_path and not Path(book_path).is_absolute():
        candidate = _PROJECT_ROOT / book_path
        if candidate.exists():
            book_path = str(candidate)
        else:
            book_path = ""

    teacher_label = Path(teacher_ckpt).name if teacher_ckpt else "heuristic"
    W = 70
    print(f"\n{'─' * W}")
    print(f"  Imitation  d={depth}  teacher={teacher_label}  "
          f"{n_games} games/iter  {n_iters} iters  device={device}")
    print(f"{'─' * W}")
    print(f"  {'Iter':>4}  {'Samples':>8}  {'Loss':>10}  {'Elapsed':>8}  Checkpoint")
    print(f"{'─' * W}", flush=True)

    import torch
    from training.value_net import ValueNet, load_checkpoint

    if ckpt_path:
        net, start_step = load_checkpoint(ckpt_path, device)
        print(f"  Resumed from {Path(ckpt_path).name}  (step {start_step})", flush=True)
    else:
        net        = ValueNet().to(device)
        start_step = 0

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    csv_path  = LOG_DIR / f"imitation_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    csv_rows: list[dict] = []
    step = start_step

    try:
        for it in range(n_iters):
            t0   = time.time()
            data = collect_data(n_games, depth, n_workers, teacher_ckpt,
                               book_path, book_max_ply, temperature, device)
            loss = train_epoch(net, optimizer, data, batch_size, device)

            step    += 1
            elapsed  = time.time() - t0
            t_str    = (f"{elapsed:.1f}s" if elapsed < 60
                        else f"{int(elapsed) // 60}m{int(elapsed) % 60:02d}s")
            is_last  = (it + 1 == n_iters)

            if save_ckpts and (step % ckpt_every == 0 or is_last):
                ckpt_out = CKPT_DIR / f"imitation_{step:06d}.pt"
                import torch as _torch
                _torch.save({"model": net.state_dict(),
                             "hidden": list(net.hidden),
                             "cycle": step}, ckpt_out)
                _latest = CKPT_DIR / "imitation_latest.pt"
                _latest.unlink(missing_ok=True)
                shutil.copy2(ckpt_out, _latest)
                ckpt_name = ckpt_out.name
            else:
                ckpt_name = ""

            print(f"  {step:>4}  {len(data):>8}  {loss:>10.6f}  {t_str:>8}  {ckpt_name}",
                  flush=True)
            csv_rows.append({
                "iter":       step,
                "n_samples":  len(data),
                "train_loss": f"{loss:.6f}",
                "elapsed_s":  f"{elapsed:.1f}",
                "ckpt":       ckpt_name,
            })
    except KeyboardInterrupt:
        print(f"\n  Interrupted at step {step}.")

    print(f"{'─' * W}")
    if save_ckpts:
        print(f"  CSV → {csv_path}")
        if (CKPT_DIR / "imitation_latest.pt").exists():
            print(f"  Latest → {CKPT_DIR / 'imitation_latest.pt'}")
    print()

    if save_ckpts and csv_rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    return net, step, csv_rows


def save_net(net, step: int, path: Path) -> None:
    import torch as _torch
    _torch.save({"model": net.state_dict(),
                 "hidden": list(net.hidden),
                 "cycle": step}, path)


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
