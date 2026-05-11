"""
utils.py — Shared utilities: device resolution, directory setup, logging.
"""
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

LOG_DIR    = Path("logs")
CKPT_DIR   = Path("models/checkpoints")
EXPORT_DIR = Path("models/exported")
CONFIG_DIR = Path("config")


def auto_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def resolve_device(cfg_device: str | None) -> str:
    """
    Return a torch device string.
      None / blank / "gpu" → best available (mps > cuda > cpu)
      "cpu"                → cpu
    Legacy values "mps", "cuda", "auto" are still accepted.
    """
    if cfg_device is None:
        return auto_device()
    d = cfg_device.strip().lower()
    if d in ("", "gpu", "auto"):
        return auto_device()
    if d == "cpu":
        return "cpu"
    is_mac = platform.system() == "Darwin"
    if d == "mps" and not torch.backends.mps.is_available():
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d == "cuda" and is_mac and torch.backends.mps.is_available():
        return "mps"
    return d


def ensure_dirs():
    for d in (LOG_DIR, CKPT_DIR, EXPORT_DIR, CONFIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def kill_pool(pool: ProcessPoolExecutor) -> None:
    """Cancel pending futures, terminate worker processes, return immediately."""
    pool.shutdown(wait=False, cancel_futures=True)
    for proc in getattr(pool, '_processes', {}).values():
        proc.terminate()
