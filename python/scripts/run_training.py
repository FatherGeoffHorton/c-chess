#!/usr/bin/env python3
"""
run_training.py — Train midgame or endgame ChessNet on imitation data.

Phase 1 (imitation): reads .npz chunks produced by run_data_gen.py.
Phase 2 (self-play):  TODO — wired once self-play infrastructure is ready.

Training order per project spec:
  1. Endgame network — imitation from Stockfish, then frozen.
  2. Midgame network — imitation from Stockfish.
  Both later fine-tuned via self-play.

Run with:  conda run -n AI python python/scripts/run_training.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "python"))

from core.config_tui import run_config_tui
from core.utils      import CONFIG_DIR, ensure_dirs, resolve_device

CONFIG_FILE = CONFIG_DIR / "run_training.json"

DEFAULTS: dict = {
    "network":        "endgame",       # "midgame" | "endgame"
    "data_dir":       "data/imitation",
    "n_filters":      128,
    "n_blocks":       6,
    "batch_size":     256,
    "lr":             0.001,
    "value_weight":   1.0,
    "epochs":         20,
    "ckpt_every":     5,               # save checkpoint every N epochs
    "val_split":      0.1,             # fraction held out for validation
    "patience":       5,               # early-stop after N non-improving epochs
    "resume":         "",              # path to .pt checkpoint, or empty
    "device":         "",              # cpu | gpu | "" = auto
}

FIELDS = [
    ("network",      "Network  (midgame|endgame)",     "str"),
    ("data_dir",     "Data directory  (.npz chunks)",  "opt_path"),
    ("n_filters",    "Conv filters",                   "int"),
    ("n_blocks",     "Residual blocks",                "int"),
    ("batch_size",   "Batch size",                     "int"),
    ("lr",           "Learning rate",                  "float"),
    ("value_weight", "Value loss weight",              "float"),
    ("epochs",       "Epochs",                         "int"),
    ("ckpt_every",   "Checkpoint every N epochs",      "int"),
    ("val_split",    "Validation split  (0–1)",        "float"),
    ("patience",     "Early-stop patience  (epochs)",  "int"),
    ("resume",       "Resume checkpoint  (opt)",       "str"),
    ("device",       "Device  (cpu|gpu|blank=auto)",   "str"),
]


def _fmt(metrics: dict) -> str:
    return (f"  epoch {metrics['epoch']:>3}"
            f"  loss={metrics['total_loss']:.4f}"
            f"  val={metrics['val_total_loss']:.4f}"
            f"  (pol={metrics['policy_loss']:.4f}"
            f"  val_pol={metrics['val_policy_loss']:.4f})"
            f"  {metrics['epoch_time_s']:.1f}s")


def main():
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        cfg.update(json.loads(CONFIG_FILE.read_text()))
    cfg = run_config_tui(cfg, FIELDS)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

    from training.model   import ChessNet
    from training.dataset import NPZDataset
    from training.trainer import Trainer
    from training.export_onnx import export as export_onnx

    device  = resolve_device(cfg["device"] or None)
    network = cfg["network"]

    print(f"\n  Training {network} | device={device}")
    print(f"  Loading data from {cfg['data_dir']} …")
    dataset = NPZDataset(cfg["data_dir"], network=network)
    print(f"  {len(dataset):,} positions loaded\n")

    model   = ChessNet(n_filters=cfg["n_filters"], n_blocks=cfg["n_blocks"])
    trainer = Trainer(
        model        = model,
        network_tag  = network,
        device       = device,
        lr           = float(cfg["lr"]),
        batch_size   = int(cfg["batch_size"]),
        value_weight = float(cfg["value_weight"]),
        val_split    = float(cfg["val_split"]),
        patience     = int(cfg["patience"]),
    )

    if cfg["resume"]:
        trainer.load(cfg["resume"])
        print(f"  Resumed from {cfg['resume']} (step {trainer.step})")

    epochs    = int(cfg["epochs"])
    ckpt_every = int(cfg["ckpt_every"])
    t_start   = time.time()

    for epoch in range(1, epochs + 1):
        metrics = trainer.train_epoch(dataset, epoch=epoch)
        print(_fmt(metrics))

        if epoch % ckpt_every == 0 or epoch == epochs:
            path = trainer.save()
            print(f"  → checkpoint {path}")

        if trainer.early_stop:
            print(f"  Early stop: val loss did not improve for "
                  f"{int(cfg['patience'])} epochs.")
            break

    elapsed = time.time() - t_start
    print(f"\n  Done — {epochs} epochs in {elapsed/60:.1f} min")

    # Auto-export ONNX at end of training
    from core.utils import EXPORT_DIR
    onnx_path = EXPORT_DIR / f"{network}.onnx"
    last_ckpt = trainer.save()
    export_onnx(str(last_ckpt), str(onnx_path), tag=network)


if __name__ == "__main__":
    main()
