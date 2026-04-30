"""
worker.py — Self-play worker.

Runs complete games using the C++ engine for move generation and a neural
network (or Stockfish) for move selection.  Returns a list of training samples.

Each sample: (tensor: np.ndarray[1152], policy: np.ndarray[4096], value: float)
"""
from __future__ import annotations

import math
import numpy as np
import torch

from python.engine import Position
from python.training.model import ChessNet, POLICY_SIZE


def _pos_to_np(pos: Position) -> np.ndarray:
    return np.array(pos.to_tensor(), dtype=np.float32)


def _net_eval(model: ChessNet, tensor: np.ndarray, device: str) -> tuple[np.ndarray, float]:
    """Returns (policy_probs [4096], value scalar)."""
    x = torch.from_numpy(tensor).unsqueeze(0).to(device)
    with torch.no_grad():
        policy_logits, value = model(x)
    policy = torch.softmax(policy_logits, dim=-1).squeeze(0).cpu().numpy()
    return policy, float(value.item())


def _move_to_index(uci: str) -> int:
    """Encode a UCI move as from_sq*64 + to_sq.  Promotions collapse to queen."""
    files = "abcdefgh"
    from_sq = (int(uci[1]) - 1) * 8 + files.index(uci[0])
    to_sq   = (int(uci[3]) - 1) * 8 + files.index(uci[2])
    return from_sq * 64 + to_sq


def play_game(
    mid_model: ChessNet,
    end_model: ChessNet,
    device: str,
    temperature: float = 1.0,
    max_moves: int = 500,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """
    Play one self-play game.  Returns list of (tensor, policy, value) samples
    with game outcome filled in from white's perspective.
    """
    pos      = Position()
    history: list[tuple[np.ndarray, np.ndarray]] = []  # (tensor, policy)

    for _ in range(max_moves):
        if pos.is_terminal():
            break

        model  = end_model if pos.is_endgame() else mid_model
        tensor = _pos_to_np(pos)
        policy, _ = _net_eval(model, tensor, device)

        # Mask illegal moves
        legal    = pos.legal_moves()
        mask     = np.zeros(POLICY_SIZE, dtype=np.float32)
        for mv in legal:
            idx = _move_to_index(mv)
            if idx < POLICY_SIZE:
                mask[idx] = policy[idx]

        # Normalise
        total = mask.sum()
        if total < 1e-8:
            mask = np.ones(POLICY_SIZE, dtype=np.float32) / POLICY_SIZE
        else:
            mask /= total

        # Sample move
        if temperature == 0 or len(legal) == 1:
            chosen_idx = int(np.argmax(mask))
        else:
            probs = np.power(mask, 1.0 / temperature)
            probs /= probs.sum()
            chosen_idx = int(np.random.choice(POLICY_SIZE, p=probs))

        # Find the legal move that matches chosen_idx
        chosen_uci = legal[0]
        for mv in legal:
            if _move_to_index(mv) == chosen_idx:
                chosen_uci = mv
                break

        history.append((tensor, mask))
        pos.make_move(chosen_uci)

    outcome = pos.result() if pos.is_terminal() else 0.0
    if math.isnan(outcome):
        outcome = 0.0

    return [(t, p, outcome) for t, p in history]
