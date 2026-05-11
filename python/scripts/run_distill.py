#!/usr/bin/env python3
"""
run_distill.py — Automated iterative distillation.

Each round trains a student net to imitate the previous round's output:
  Round 1: teacher = raw C++ heuristic  (teacher_ckpt blank)
  Round 2: teacher = distill_r01.pt     (student from round 1)
  Round N: teacher = distill_r{N-1:02d}.pt

The student warm-starts from the teacher checkpoint each round (same
weights, fresh optimizer), so convergence is typically fast.

After each round the checkpoint is copied to:
    models/checkpoints/distill_rNN.pt
and the overall latest is symlinked (or copied) as:
    models/checkpoints/distill_latest.pt

Run with:  conda run -n AI python python/scripts/run_distill.py
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # sibling import

from core.config_tui import run_config_tui
from core.utils import LOG_DIR, CKPT_DIR, CONFIG_DIR, ensure_dirs
from run_imitation_train import run_training

# ── Config ────────────────────────────────────────────────────────────────────

CONFIG_FILE      = CONFIG_DIR / "run_distill.json"
IMIT_CONFIG_FILE = CONFIG_DIR / "run_imitation_train.json"

DEFAULTS: dict = {
    "n_rounds":    5,
    "depth":       4,
    "n_games":     100,
    "n_iters":     20,
    "ckpt_every":  10,
    "batch_size":  512,
    "lr":          1e-3,
    "n_workers":   0,
    "device":      "",
    "seed_ckpt":   "",
    "book":         "gm2001.bin",
    "book_max_ply":  20,
    "temperature":   0.5,
}

FIELDS = [
    ("n_rounds",   "Distillation rounds",                           "int"),
    ("depth",      "Search depth per round",                        "int"),
    ("n_games",    "Games per iteration",                           "int"),
    ("n_iters",    "Iterations per round",                          "int"),
    ("ckpt_every", "Save checkpoint every N iters",                 "int"),
    ("batch_size", "Mini-batch size",                               "int"),
    ("lr",         "Learning rate",                                 "float"),
    ("n_workers",  "Parallel workers  (0 = auto)",                  "int"),
    ("device",     "Device  (blank=auto, cpu, gpu)",                "str"),
    ("seed_ckpt",  "Student starting weights  (blank=fresh)",        "opt_path"),
    ("book",        "Opening book  (.bin, blank = none)",            "opt_path"),
    ("book_max_ply","Max plies to use book",                        "int"),
    ("temperature", "Move sampling temperature  (0 = greedy)",      "float"),
]

# ── Distillation loop ─────────────────────────────────────────────────────────

def run_distillation(cfg: dict) -> None:
    n_rounds  = int(cfg["n_rounds"])
    seed_ckpt = cfg.get("seed_ckpt", "").strip()

    base = {
        "depth":        cfg["depth"],
        "n_games":      cfg["n_games"],
        "n_iters":      cfg["n_iters"],
        "ckpt_every":   cfg.get("ckpt_every", 10),
        "batch_size":   cfg["batch_size"],
        "lr":           cfg["lr"],
        "n_workers":    cfg["n_workers"],
        "device":       cfg["device"],
        "book":         cfg.get("book", ""),
        "book_max_ply": cfg.get("book_max_ply", 20),
        "temperature":  cfg.get("temperature", 0.0),
    }

    csv_path     = LOG_DIR / f"distill_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    csv_rows: list[dict] = []   # one row per iteration across all rounds
    current_ckpt = seed_ckpt

    W = 70
    print(f"\n{'═' * W}")
    print(f"  Iterative distillation  ·  {n_rounds} rounds  ·  depth={cfg['depth']}"
          f"  ·  {cfg['n_iters']} iters/round")
    print(f"{'═' * W}")

    for r in range(n_rounds):
        # Round 1 always uses the C++ heuristic as teacher so that seed_ckpt
        # only controls the student's starting weights, not the teacher signal.
        # Subsequent rounds use the previous round's output as teacher.
        teacher       = current_ckpt if r > 0 else ""
        teacher_label = Path(teacher).name if teacher else "heuristic"
        student_label = Path(current_ckpt).name if current_ckpt else "fresh"

        print(f"\n  ── Round {r+1}/{n_rounds}  teacher={teacher_label}  "
              f"student={student_label} ──")

        round_cfg = dict(base)
        round_cfg["ckpt"]         = current_ckpt
        round_cfg["teacher_ckpt"] = teacher

        t0 = time.time()
        iter_rows = run_training(round_cfg)
        elapsed = time.time() - t0

        latest_link = CKPT_DIR / "imitation_latest.pt"
        if not latest_link.exists():
            print(f"  Warning: imitation_latest.pt missing after round {r+1} — aborting.")
            break

        actual    = latest_link.resolve()
        round_out = CKPT_DIR / f"distill_r{r+1:02d}.pt"
        shutil.copy2(actual, round_out)

        _dl = CKPT_DIR / "distill_latest.pt"
        _dl.unlink(missing_ok=True)
        shutil.copy2(round_out, _dl)

        t_str = (f"{elapsed:.0f}s" if elapsed < 60
                 else f"{int(elapsed) // 60}m{int(elapsed) % 60:02d}s")
        print(f"\n  Round {r+1} done  →  {round_out.name}  ({t_str})")

        for row in iter_rows:
            csv_rows.append({"round": r + 1, "teacher": teacher_label, **row})

        current_ckpt = str(round_out)

    print(f"\n{'═' * W}")
    print(f"  Distillation complete.  Final: {current_ckpt or '(none)'}")
    print(f"  CSV → {csv_path}")
    print(f"{'═' * W}\n")

    if csv_rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    ensure_dirs()

    cfg = dict(DEFAULTS)
    if IMIT_CONFIG_FILE.exists():
        imit = json.loads(IMIT_CONFIG_FILE.read_text())
        for k in ("depth", "n_games", "n_iters", "ckpt_every",
                  "batch_size", "lr", "n_workers", "device",
                  "book", "book_max_ply", "temperature"):
            if k in imit:
                cfg[k] = imit[k]
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))

    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    run_distillation(cfg)


if __name__ == "__main__":
    main()
