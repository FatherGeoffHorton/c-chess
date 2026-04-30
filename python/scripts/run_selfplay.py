"""
run_selfplay.py — Self-play data generation entry point.

Plays games between the midgame and endgame networks, writes training
samples to the replay buffer, and optionally triggers a training step.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from python.core.config_tui import run_config_tui
from python.core.utils import ensure_dirs, resolve_device, CONFIG_DIR

CONFIG_PATH = CONFIG_DIR / "selfplay_config.json"

DEFAULT_CONFIG = {
    "mid_ckpt":   None,
    "end_ckpt":   None,
    "num_games":  100,
    "temperature": 1.0,
    "max_moves":  500,
    "device":     None,
}

FIELDS = [
    ("mid_ckpt",    "Midgame Checkpoint",  "ckpt_path"),
    ("end_ckpt",    "Endgame Checkpoint",  "ckpt_path"),
    ("num_games",   "Games to Play",       "int"),
    ("temperature", "Move Temperature",    "float"),
    ("max_moves",   "Max Moves / Game",    "int"),
    ("device",      "Device (cpu|gpu)",    "opt_str"),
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
    print(f"Self-play: {cfg['num_games']} games | device={device}")

    # TODO: load models, run play_game(), collect samples


if __name__ == "__main__":
    main()
