"""
run_training.py — Imitation + self-play training entry point.

Phase 1: Imitation from Stockfish-annotated positions (PGN → tensor dataset).
Phase 2: Self-play refinement.
Endgame network trains first and is frozen before midgame training begins.
"""
import json
import sys
from pathlib import Path

# Allow running as  python python/scripts/run_training.py  from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from python.core.config_tui import run_config_tui
from python.core.utils import ensure_dirs, resolve_device, CONFIG_DIR

CONFIG_PATH = CONFIG_DIR / "training_config.json"

DEFAULT_CONFIG = {
    "network":          "midgame",   # "midgame" | "endgame"
    "phase":            "imitation", # "imitation" | "selfplay"
    "pgn_path":         "shuffled.pgn",
    "stockfish_depth":  8,
    "batch_size":       256,
    "lr":               0.001,
    "n_filters":        128,
    "n_blocks":         6,
    "max_iters":        -1,
    "checkpoint_freq":  100,
    "resume":           None,
    "device":           None,
}

FIELDS = [
    ("network",         "Network (midgame|endgame)", "str"),
    ("phase",           "Phase (imitation|selfplay)", "str"),
    ("pgn_path",        "PGN Path",                  "opt_path"),
    ("stockfish_depth", "Stockfish Depth",            "int"),
    ("batch_size",      "Batch Size",                "int"),
    ("lr",              "Learning Rate",             "float"),
    ("n_filters",       "Conv Filters",              "int"),
    ("n_blocks",        "Residual Blocks",           "int"),
    ("max_iters",       "Max Iters (-1=endless)",    "int"),
    ("checkpoint_freq", "Checkpoint Freq",           "int"),
    ("resume",          "Resume Checkpoint",         "ckpt_path"),
    ("device",          "Device (cpu|gpu)",          "opt_str"),
]


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    return cfg


def save_config(cfg: dict):
    ensure_dirs()
    portable = {k: v.replace("\\", "/") if isinstance(v, str) else v
                for k, v in cfg.items()}
    CONFIG_PATH.write_text(json.dumps(portable, indent=2))


def main():
    cfg = load_config()
    cfg = run_config_tui(cfg, FIELDS)
    save_config(cfg)

    device = resolve_device(cfg["device"])
    print(f"Training {cfg['network']} | phase={cfg['phase']} | device={device}")

    # TODO: wire up imitation data loader and Trainer


if __name__ == "__main__":
    main()
