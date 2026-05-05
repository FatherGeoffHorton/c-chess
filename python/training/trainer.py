"""
trainer.py — Training loop for midgame/endgame networks.

Manages: train/val split, colour-swap augmentation, checkpoint save/load,
CSV logging, one training epoch, and early stopping.
"""
from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .model   import ChessNet
from .loss    import chess_loss
from .optimizer import make_optimizer

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.utils import LOG_DIR, CKPT_DIR, ensure_dirs


class Trainer:
    def __init__(
        self,
        model:        ChessNet,
        network_tag:  str,          # "midgame" or "endgame"
        device:       str   = "cpu",
        lr:           float = 1e-3,
        batch_size:   int   = 256,
        value_weight: float = 1.0,
        val_split:    float = 0.1,  # fraction of data held out for validation
        patience:     int   = 5,    # early-stop after this many non-improving epochs
    ):
        ensure_dirs()
        self.model        = model.to(device)
        self.device       = device
        self.network_tag  = network_tag
        self.batch_size   = batch_size
        self.value_weight = value_weight
        self.step         = 0

        self._val_split  = val_split
        self._patience   = patience
        self._best_val   = float('inf')
        self._no_improve = 0
        self.early_stop  = False

        self._split_done = False
        self._train_sub  = None
        self._val_sub    = None

        self.optimizer = make_optimizer(model, lr=lr)

        ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._log = LOG_DIR / f"{network_tag}_{ts}.csv"
        with open(self._log, "w", newline="") as f:
            csv.writer(f).writerow([
                "step", "epoch", "epoch_time_s",
                "policy_loss", "value_loss", "total_loss",
                "val_policy_loss", "val_value_loss", "val_total_loss",
            ])

    # ── Dataset split (called once on first train_epoch) ─────────────────────

    def _split(self, dataset) -> None:
        if self._split_done:
            return
        from .dataset import AugmentedSubset
        n     = len(dataset)
        n_val = int(n * self._val_split) if self._val_split > 0 else 0
        idx   = np.random.default_rng(42).permutation(n).tolist()
        self._val_sub   = Subset(dataset, idx[:n_val]) if n_val > 0 else None
        self._train_sub = AugmentedSubset(dataset, idx[n_val:])
        self._split_done = True

    # ── Training / validation ─────────────────────────────────────────────────

    def train_epoch(self, dataset, epoch: int = 0) -> dict:
        self._split(dataset)

        # ── Training pass ────────────────────────────────────────────────────
        self.model.train()
        loader = DataLoader(self._train_sub, batch_size=self.batch_size,
                            shuffle=True, drop_last=True, num_workers=0)
        tr_total = tr_policy = tr_value = 0.0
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

            tr_total  += loss.item()
            tr_policy += p_loss.item()
            tr_value  += v_loss.item()
            n         += 1
            self.step += 1

        # ── Validation pass ──────────────────────────────────────────────────
        vl_total = vl_policy = vl_value = 0.0
        nv = 0
        if self._val_sub is not None:
            self.model.eval()
            val_loader = DataLoader(self._val_sub, batch_size=self.batch_size,
                                    shuffle=False, num_workers=0)
            with torch.no_grad():
                for features, policies, values in val_loader:
                    features = features.to(self.device)
                    policies = policies.to(self.device)
                    values   = values.unsqueeze(-1).to(self.device)
                    pol_logits, val_pred = self.model(features)
                    loss, p_loss, v_loss = chess_loss(
                        pol_logits, val_pred, policies, values, self.value_weight
                    )
                    vl_total  += loss.item()
                    vl_policy += p_loss.item()
                    vl_value  += v_loss.item()
                    nv        += 1

        elapsed = time.time() - t0

        # ── Early stopping (only when val split is active) ───────────────────
        avg_val = vl_total / max(nv, 1)
        if nv > 0:
            if avg_val < self._best_val:
                self._best_val   = avg_val
                self._no_improve = 0
            else:
                self._no_improve += 1
                if self._no_improve >= self._patience:
                    self.early_stop = True

        metrics = {
            "step":            self.step,
            "epoch":           epoch,
            "epoch_time_s":    round(elapsed, 2),
            "policy_loss":     round(tr_policy / max(n,  1), 4),
            "value_loss":      round(tr_value  / max(n,  1), 4),
            "total_loss":      round(tr_total  / max(n,  1), 4),
            "val_policy_loss": round(vl_policy / max(nv, 1), 4),
            "val_value_loss":  round(vl_value  / max(nv, 1), 4),
            "val_total_loss":  round(avg_val,                 4),
        }
        with open(self._log, "a", newline="") as f:
            csv.writer(f).writerow(metrics.values())
        return metrics

    # ── Replay-buffer training (self-play phase) ──────────────────────────────

    def train_from_buffer(self, buffer, n_steps: int,
                          batch_size: int | None = None) -> dict:
        """
        Run n_steps gradient updates sampling random batches from a ReplayBuffer.
        Returns averaged metrics.  Does not touch the train/val split.
        """
        bs = batch_size or self.batch_size
        self.model.train()
        tot = pol_tot = val_tot = 0.0

        for _ in range(n_steps):
            samples  = buffer.sample(bs)
            features = torch.stack([s[0] for s in samples]).to(self.device)
            policies = torch.stack([s[1] for s in samples]).to(self.device)
            values   = torch.stack([s[2] for s in samples]).unsqueeze(-1).to(self.device)

            pol_logits, val_pred = self.model(features)
            loss, p_loss, v_loss = chess_loss(
                pol_logits, val_pred, policies, values, self.value_weight
            )
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            tot     += loss.item()
            pol_tot += p_loss.item()
            val_tot += v_loss.item()
            self.step += 1

        n = max(n_steps, 1)
        return {
            "total_loss":  round(tot     / n, 4),
            "policy_loss": round(pol_tot / n, 4),
            "value_loss":  round(val_tot / n, 4),
        }

    # ── Checkpoint ────────────────────────────────────────────────────────────

    def save(self, path: str | Path | None = None) -> Path:
        if path is None:
            path = CKPT_DIR / f"{self.network_tag}_step{self.step}.pt"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "step":      self.step,
            "n_filters": self.model.n_filters,
            "n_blocks":  self.model.n_blocks,
            "model":     self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(data, path)
        import shutil
        shutil.copy2(path, path.parent / f"{self.network_tag}_latest.pt")
        return path

    def load(self, path: str | Path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.step = ckpt.get("step", 0)
