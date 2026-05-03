"""
data_gen.py — Generate imitation-learning data from a PGN file.

Workflow:
  1. Stream through shuffled.pgn, sampling one random position per game.
  2. For each sampled position, query Stockfish (MultiPV N, depth D).
  3. Convert the result to (features, value_label, sparse_policy_label).
  4. Write .npz chunks to an output directory.

Each .npz chunk contains arrays:
    features    float32[chunk, 1152]   board tensor
    value       float32[chunk]         tanh(sf_cp / 600), White's POV
    policy_idx  int16  [chunk, n_pv]   top-N move indices in [0, 4672)
    policy_wt   float32[chunk, n_pv]   softmax weights  (sum to 1 per row)

Parallel execution: one Stockfish process per worker, each processing a
batch of FENs.  Same ProcessPoolExecutor pattern as run_elo_estimate.py.
"""
from __future__ import annotations

import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator

import chess
import chess.pgn
import numpy as np

# ── Pure-Python feature extractor ────────────────────────────────────────────
# Mirrors features.cpp / features.hpp exactly so data gen needs no C++ build.
# Layout: 18 planes × 64 squares = 1152 floats
#   0-5   White P N B R Q K
#   6-11  Black P N B R Q K
#   12-15 Castling WK WQ BK BQ  (plane filled with 1s)
#   16    Side to move  (1.0 = White)
#   17    En-passant square

_PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                chess.ROOK, chess.QUEEN,  chess.KING]


def board_to_tensor(board: chess.Board) -> np.ndarray:
    t = np.zeros(1152, dtype=np.float32)
    for ci, color in enumerate((chess.WHITE, chess.BLACK)):
        for ti, pt in enumerate(_PIECE_TYPES):
            plane = ci * 6 + ti
            for sq in board.pieces(pt, color):
                t[plane * 64 + sq] = 1.0
    if board.has_kingside_castling_rights(chess.WHITE):  t[12 * 64:13 * 64] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE): t[13 * 64:14 * 64] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):  t[14 * 64:15 * 64] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK): t[15 * 64:16 * 64] = 1.0
    if board.turn == chess.WHITE:
        t[16 * 64:17 * 64] = 1.0
    # Set ep plane only when a legal capture exists — mirrors Disservin enpassantSq()
    # which returns NO_SQ when no adjacent pawn can capture.
    if board.ep_square is not None and any(
            board.is_en_passant(m) for m in board.legal_moves):
        t[17 * 64 + board.ep_square] = 1.0
    return t

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])

# ── Stockfish helpers ────────────────────────────────────────────────────���────

def _sf_start() -> subprocess.Popen:
    sf = subprocess.Popen(
        ["stockfish"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, bufsize=1,
    )
    sf.stdin.write("uci\n"); sf.stdin.flush()
    for line in sf.stdout:
        if "uciok" in line:
            break
    return sf


def _sf_analyse(sf: subprocess.Popen, fen: str,
                depth: int, n_pv: int) -> list[tuple[str, int]]:
    """
    Return up to n_pv (move_uci, score_cp) pairs for the given FEN,
    sorted best→worst from side-to-move's perspective.
    Mate scores are mapped to ±30_000 cp.
    """
    sf.stdin.write(f"setoption name MultiPV value {n_pv}\n")
    sf.stdin.write(f"position fen {fen}\n")
    sf.stdin.write(f"go depth {depth}\n")
    sf.stdin.flush()

    best: dict[int, tuple[str, int]] = {}   # multipv_idx → (move, score)
    for line in sf.stdout:
        line = line.strip()
        if line.startswith("bestmove"):
            break
        if "multipv" not in line:
            continue
        parts = line.split()
        try:
            pv_idx = int(parts[parts.index("multipv") + 1])
            sc_type = parts[parts.index("score") + 1]
            sc_val  = int(parts[parts.index("score") + 2])
            if sc_type == "mate":
                sc_val = 30_000 if sc_val > 0 else -30_000
            move = parts[parts.index("pv") + 1]
            best[pv_idx] = (move, sc_val)
        except (ValueError, IndexError):
            continue

    return [best[i] for i in sorted(best) if i in best]


# ── Per-worker function (top-level for pickling) ──────────────────────────────

def _label_batch(fens: list[str], sf_depth: int,
                 n_pv: int, temperature: float) -> list[dict]:
    """
    Label a list of FEN strings using a single Stockfish process.
    Returns a list of sample dicts (features, value, policy_idx, policy_wt).
    Called inside a worker process.  Pure Python — no C++ engine required.
    """
    sys.path.insert(0, _PROJECT_ROOT)
    sys.path.insert(0, str(Path(_PROJECT_ROOT) / "python"))

    from training.move_encoding import move_to_index

    sf = _sf_start()
    results = []

    try:
        for fen in fens:
            pvs = _sf_analyse(sf, fen, sf_depth, n_pv)
            if not pvs:
                continue

            features = board_to_tensor(chess.Board(fen))

            # Value label: best score is from side-to-move's POV;
            # our value head is White's POV, so negate for Black.
            best_cp   = pvs[0][1]
            stm_white = fen.split()[1] == 'w'
            white_cp  = best_cp if stm_white else -best_cp
            value     = np.float32(math.tanh(white_cp / 600.0))

            # Policy label: softmax over top-N scores with temperature.
            moves  = [m for m, _ in pvs]
            scores = np.array([s for _, s in pvs], dtype=np.float64)
            scores = (scores - scores[0]) / max(temperature, 1e-6)
            weights = np.exp(scores).astype(np.float32)
            weights /= weights.sum()

            indices = np.zeros(n_pv, dtype=np.int16)
            wts     = np.zeros(n_pv, dtype=np.float32)
            for j, (m, w) in enumerate(zip(moves, weights)):
                idx = move_to_index(m)
                if idx is not None:
                    indices[j] = idx
                    wts[j]     = w

            results.append({
                "features":   features,
                "value":      value,
                "policy_idx": indices,
                "policy_wt":  wts,
            })
    finally:
        try:
            sf.stdin.write("quit\n"); sf.stdin.flush()
            sf.wait(timeout=3)
        except Exception:
            sf.kill()

    return results


# ── PGN sampler ───────────────────────────────────────────────────────────────

def _sample_fens(pgn_path: str, n_positions: int,
                 min_ply: int = 10, max_ply: int = 120) -> Iterator[str]:
    """
    Stream through the PGN file, yielding one random FEN per game until
    n_positions FENs have been yielded.  Positions from plies outside
    [min_ply, max_ply] are skipped to avoid trivial opening/ending positions.
    """
    needed   = n_positions
    rng      = random.Random(42)

    with open(pgn_path, encoding="utf-8", errors="replace") as fh:
        while needed > 0:
            game = chess.pgn.read_game(fh)
            if game is None:
                break

            # Collect eligible nodes
            nodes = []
            node  = game
            ply   = 0
            while node.variations:
                node = node.variations[0]
                ply += 1
                if min_ply <= ply <= max_ply:
                    nodes.append(node)

            if not nodes:
                continue

            chosen = rng.choice(nodes)
            yield chosen.board().fen()
            needed -= 1


# ── Main generation function ──────────────────────────────────────────────────

def generate(pgn_path: str, out_dir: str, n_positions: int,
             sf_depth: int, n_pv: int, temperature: float,
             n_workers: int, chunk_size: int = 10_000) -> None:
    """
    Generate n_positions labeled samples and write them to out_dir as
    .npz chunks of chunk_size rows each.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n_workers = n_workers or (os.cpu_count() or 2)

    print(f"\n  Collecting {n_positions:,} positions from {Path(pgn_path).name} …")
    t0 = time.time()

    fens = list(_sample_fens(pgn_path, n_positions))
    print(f"  Sampled {len(fens):,} FENs in {time.time()-t0:.1f}s")

    # Split into per-worker batches
    batch_size = max(1, math.ceil(len(fens) / n_workers))
    batches    = [fens[i:i + batch_size] for i in range(0, len(fens), batch_size)]

    print(f"  Labelling with Stockfish depth={sf_depth}, MultiPV={n_pv}, "
          f"{len(batches)} workers …\n")

    all_samples: list[dict] = []
    done = 0
    t1   = time.time()

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {
            pool.submit(_label_batch, b, sf_depth, n_pv, temperature): len(b)
            for b in batches
        }
        try:
            for fut in as_completed(futures):
                batch_results = fut.result()
                all_samples.extend(batch_results)
                done += futures[fut]
                elapsed = time.time() - t1
                rate    = done / max(elapsed, 0.1)
                print(f"\r  {done:>6}/{len(fens)}  "
                      f"labeled={len(all_samples):>6}  "
                      f"{rate:.0f} pos/s   ", end="", flush=True)
        except KeyboardInterrupt:
            print("\n  Interrupted — saving collected samples …")
            for f in futures:
                f.cancel()

    print(f"\n  Total labeled: {len(all_samples):,}  "
          f"({time.time()-t0:.0f}s)")

    # Write .npz chunks
    chunk_idx = 0
    for start in range(0, len(all_samples), chunk_size):
        chunk = all_samples[start:start + chunk_size]
        path  = out_path / f"chunk_{chunk_idx:04d}.npz"
        np.savez(
            path,
            features   = np.stack([s["features"]   for s in chunk]),
            value      = np.array( [s["value"]      for s in chunk], dtype=np.float32),
            policy_idx = np.stack([s["policy_idx"]  for s in chunk]),
            policy_wt  = np.stack([s["policy_wt"]   for s in chunk]),
        )
        chunk_idx += 1

    print(f"  Wrote {chunk_idx} chunk(s) to {out_dir}")
