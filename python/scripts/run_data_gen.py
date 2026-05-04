#!/usr/bin/env python3
"""
run_data_gen.py — Generate Stockfish-labelled training data from a PGN file.

Reads shuffled.pgn, samples one position per game, queries Stockfish
(MultiPV N, depth D), and writes .npz chunks to a data directory.
Run with:  conda run -n AI python python/scripts/run_data_gen.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "python"))

from core.config_tui import run_config_tui
from core.utils      import CONFIG_DIR, ensure_dirs

CONFIG_FILE = CONFIG_DIR / "run_data_gen.json"

DEFAULTS: dict = {
    "pgn_path":    "shuffled.pgn",
    "out_dir":     "data/imitation",
    "n_positions": 500_000,
    "target":      "all",    # "all" or "endgame"
    "eg_stride":   3,        # sample every Nth endgame position (endgame mode only)
    "sf_depth":    10,
    "n_pv":        5,
    "temperature": 50.0,   # cp — controls peakedness of policy soft labels
    "n_workers":   0,       # 0 = auto
    "chunk_size":  10_000,
}

FIELDS = [
    ("pgn_path",    "PGN file",                              "opt_path"),
    ("out_dir",     "Output directory",                      "str"),
    ("n_positions", "Positions to generate",                 "int"),
    ("target",      "Position target  (all | endgame)",      "str"),
    ("eg_stride",   "Endgame stride  (1=all, 3=every 3rd)",  "int"),
    ("sf_depth",    "Stockfish depth",                       "int"),
    ("n_pv",        "Top-N moves (MultiPV)",                 "int"),
    ("temperature", "Policy temperature (cp)",               "float"),
    ("n_workers",   "Parallel workers  (0 = auto)",          "int"),
    ("chunk_size",  "Positions per .npz chunk",              "int"),
]


def main():
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    from training.data_gen import generate
    generate(
        pgn_path    = cfg["pgn_path"],
        out_dir     = cfg["out_dir"],
        n_positions = int(cfg["n_positions"]),
        sf_depth    = int(cfg["sf_depth"]),
        n_pv        = int(cfg["n_pv"]),
        temperature = float(cfg["temperature"]),
        n_workers   = int(cfg["n_workers"]) or (os.cpu_count() or 2),
        chunk_size  = int(cfg["chunk_size"]),
        target      = cfg["target"],
        eg_stride   = int(cfg["eg_stride"]),
    )


if __name__ == "__main__":
    main()
