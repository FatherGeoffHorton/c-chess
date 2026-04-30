"""
benchmark_engine.py — C++ engine performance benchmark.

Measures positions/sec for move generation from a random game tree.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from python.core.config_tui import run_config_tui
from python.core.utils import ensure_dirs, CONFIG_DIR

CONFIG_PATH = CONFIG_DIR / "benchmark_config.json"

DEFAULT_CONFIG = {
    "positions": 100_000,
    "depth":     4,
}

FIELDS = [
    ("positions", "Positions to Search", "int"),
    ("depth",     "Random Playout Depth", "int"),
]


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    return cfg


def save_config(cfg: dict):
    ensure_dirs()
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def _count_positions(depth: int) -> int:
    from python.engine import Position
    import random

    pos   = Position()
    count = 0

    def recurse(d: int):
        nonlocal count
        if d == 0 or pos.is_terminal():
            return
        moves = pos.legal_moves()
        count += 1
        mv = random.choice(moves)
        pos.make_move(mv)
        recurse(d - 1)
        pos.unmake_move()

    recurse(depth)
    return count


def main():
    cfg = load_config()
    cfg = run_config_tui(cfg, FIELDS)
    save_config(cfg)

    from python.engine import Position

    # Smoke test
    pos   = Position()
    moves = pos.legal_moves()
    assert len(moves) == 20, f"Expected 20 moves from start, got {len(moves)}"
    assert len(pos.to_tensor()) == 1152
    print("Smoke test passed.")

    target = cfg["positions"]
    depth  = cfg["depth"]
    count  = 0
    t0     = time.perf_counter()

    while count < target:
        count += _count_positions(depth)

    elapsed = time.perf_counter() - t0
    rate    = count / elapsed
    print(f"{count:,} positions in {elapsed:.2f}s  →  {rate:,.0f} positions/sec")


if __name__ == "__main__":
    main()
