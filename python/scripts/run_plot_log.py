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
    "log_file": "",   # always overridden with latest at runtime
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
        cfg["smooth"] = json.loads(CONFIG_FILE.read_text()).get("smooth", DEFAULTS["smooth"])
    cfg["log_file"] = _latest_log()

    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps({"smooth": cfg["smooth"]}, indent=2))

    log_path = Path(cfg["log_file"]) if cfg["log_file"] else Path(_latest_log())
    if not log_path.exists():
        print("  No sf_training_*.csv found in logs/")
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
    fig, ax_loss = plt.subplots(figsize=(10, 5))
    fig.suptitle(log_path.name, fontsize=10, color="#888888")

    ax_win = ax_loss.twinx()

    # Loss — left axis (orange)
    ax_loss.plot(cycles, losses, color="#e05a2b", linewidth=1.0, alpha=0.7, linestyle=":")
    ax_loss.plot(cycles, losses_sm, color="#e05a2b", linewidth=2.0,
                 label=f"Loss avg({smooth})")
    ax_loss.set_ylabel("MSE Loss", color="#e05a2b")
    ax_loss.tick_params(axis="y", labelcolor="#e05a2b")
    ax_loss.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    # Win % — right axis (blue)
    ax_win.plot(cycles, winpct, color="#3a8fd1", linewidth=1.0, alpha=0.7, linestyle=":")
    ax_win.plot(cycles, winpct_sm, color="#3a8fd1", linewidth=2.0,
                label=f"Win % avg({smooth})")
    ax_win.axhline(50, color="#3a8fd1", linewidth=0.8, linestyle=":")
    ax_win.set_ylabel("ML Win %", color="#3a8fd1")
    ax_win.tick_params(axis="y", labelcolor="#3a8fd1")
    ax_win.set_ylim(0, 100)

    ax_loss.set_xlabel("Cycle")
    ax_loss.grid(True, linestyle="--", alpha=0.3)

    # Combined legend
    lines  = ax_loss.get_lines()[1:2] + ax_win.get_lines()[1:2]
    labels = [l.get_label() for l in lines]
    ax_loss.legend(lines, labels, loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
