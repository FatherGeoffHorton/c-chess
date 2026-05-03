"""
trainer.py — Training loop for midgame/endgame networks.

Manages: checkpoint save/load, CSV logging, one training epoch.
"""
from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model     import ChessNet
from .loss      import chess_loss
from .optimizer import make_optimizer

# Imported lazily via core to avoid circular-import issues when used as a library.
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.utils import LOG_DIR, CKPT_DIR, ensure_dirs


class Trainer:
    def __init__(
        self,
        model:        ChessNet,
        network_tag:  str,          # "midgame" or "endgame"
        device:       str  = "cpu",
        lr:           float = 1e-3,
        batch_size:   int   = 256,
        value_weight: float = 1.0,
    ):
        ensure_dirs()
        self.model        = model.to(device)
        self.device       = device
        self.network_tag  = network_tag
        self.batch_size   = batch_size
        self.value_weight = value_weight
        self.step         = 0

        self.optimizer = make_optimizer(model, lr=lr)

        ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log = LOG_DIR / f"{network_tag}_{ts}.csv"
        with open(self._log, "w", newline="") as f:
            csv.writer(f).writerow(
                ["step", "epoch", "epoch_time_s",
                 "policy_loss", "value_loss", "total_loss"]
            )

    def train_epoch(self, dataset, epoch: int = 0) -> dict:
        self.model.train()
        loader = DataLoader(dataset, batch_size=self.batch_size,
                            shuffle=True, drop_last=True, num_workers=0)
        total_loss = policy_loss = value_loss = 0.0
        n  = 0
        t0 = time.time()

        for features, policies, values in loader:
            features = features.to(self.device)
            policies = policies.to(self.device)
            values   = values.unsqueeze(-1).to(self.device)

            pol_logits, val_pred = self.model(features)
            loss, p_loss, v_loss = chess_loss(
                pol_logits, val_pred, policies, values, self.value_weight
            )

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss  += loss.item()
            policy_loss += p_loss.item()
            value_loss  += v_loss.item()
            n           += 1
            self.step   += 1

        elapsed = time.time() - t0
        metrics = {
            "step":         self.step,
            "epoch":        epoch,
            "epoch_time_s": round(elapsed, 2),
            "policy_loss":  round(policy_loss / max(n, 1), 4),
            "value_loss":   round(value_loss  / max(n, 1), 4),
            "total_loss":   round(total_loss  / max(n, 1), 4),
        }
        with open(self._log, "a", newline="") as f:
            csv.writer(f).writerow(metrics.values())
        return metrics

    def save(self, path: str | Path | None = None) -> Path:
        if path is None:
            path = CKPT_DIR / f"{self.network_tag}_step{self.step}.pt"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "step":      self.step,
            "model":     self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, path)
        return path

    def load(self, path: str | Path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.step = ckpt.get("step", 0)
