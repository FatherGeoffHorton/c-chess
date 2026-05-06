#!/usr/bin/env python3
"""
run_plot_log.py — Plot a training CSV log produced by run_sf_training.py.

Columns used: cycle, W, D, L, loss, elapsed_s

Two-panel figure:
  Top:    MSE loss over cycles (raw + rolling average)
  Bottom: ML win-rate over cycles (raw + rolling average)

Run with:  conda run -n AI python python/scripts/run_plot_log.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))

from core.config_tui import run_config_tui
from core.utils      import LOG_DIR, CONFIG_DIR

CONFIG_FILE = CONFIG_DIR / "run_plot_log.json"


def _latest_log() -> str:
    logs = sorted(LOG_DIR.glob("sf_training_*.csv"), key=lambda p: p.stat().st_mtime)
    return str(logs[-1]) if logs else ""


DEFAULTS: dict = {
    "log_file": "",   # filled at runtime if blank
    "smooth":   10,   # rolling-average window (1 = raw only)
}

FIELDS = [
    ("log_file", "Log file  (blank = latest sf_training_*.csv)", "opt_path"),
    ("smooth",   "Rolling-average window  (1 = none)",           "int"),
]


def _rolling(values: list[float], w: int) -> list[float]:
    out = []
    for i in range(len(values)):
        lo = max(0, i - w + 1)
        out.append(sum(values[lo:i + 1]) / (i - lo + 1))
    return out


def main() -> None:
    import csv
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    from core.utils import ensure_dirs
    ensure_dirs()

    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    if not cfg["log_file"]:
        cfg["log_file"] = _latest_log()

    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    log_path = Path(cfg["log_file"])
    if not log_path.exists():
        print(f"  File not found: {log_path}")
        return

    # ── Load CSV ──────────────────────────────────────────────────────────────
    cycles: list[int]   = []
    losses: list[float] = []
    winpct: list[float] = []

    with log_path.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                c = int(row["cycle"])
                l = float(row["loss"])
                w = int(row["W"]); d = int(row["D"]); lo = int(row["L"])
                total = w + d + lo
                wp = w / total if total else float("nan")
                cycles.append(c)
                losses.append(l)
                winpct.append(wp * 100)
            except (KeyError, ValueError):
                continue

    if not cycles:
        print(f"  No usable rows in {log_path.name}")
        return

    smooth = max(1, int(cfg["smooth"]))
    losses_sm = _rolling(losses, smooth)
    winpct_sm = _rolling(winpct, smooth)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, (ax_loss, ax_win) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle(log_path.name, fontsize=10, color="#888888")

    # Loss panel
    ax_loss.plot(cycles, losses, color="#aaaaaa", linewidth=0.8,
                 alpha=0.6, label="raw")
    ax_loss.plot(cycles, losses_sm, color="#e05a2b", linewidth=1.8,
                 label=f"avg({smooth})")
    ax_loss.set_ylabel("MSE Loss")
    ax_loss.legend(loc="upper right", fontsize=8)
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    # Win-rate panel
    ax_win.plot(cycles, winpct, color="#aaaaaa", linewidth=0.8, alpha=0.6)
    ax_win.plot(cycles, winpct_sm, color="#3a8fd1", linewidth=1.8,
                label=f"avg({smooth})")
    ax_win.axhline(50, color="#888888", linewidth=0.8, linestyle=":")
    ax_win.set_ylabel("ML Win %")
    ax_win.set_xlabel("Cycle")
    ax_win.set_ylim(0, 100)
    ax_win.legend(loc="lower right", fontsize=8)
    ax_win.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
