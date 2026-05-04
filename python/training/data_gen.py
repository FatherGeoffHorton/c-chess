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

Parallel execution: one Stockfish process per worker (via initializer),
each handling individual FENs submitted as separate futures.  This gives
a per-position progress bar with rate and ETA.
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

# ── Stockfish helpers ─────────────────────────────────────────────────────────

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


# ── Per-worker persistent state ───────────────────────────────────────────────

_worker_sf          = None
_worker_depth: int  = 10
_worker_npv:   int  = 5
_worker_move_to_index = None


def _worker_init(sf_depth: int, n_pv: int) -> None:
    """
    Initializer for each worker process.  Starts one Stockfish instance that
    persists for the lifetime of the worker, and imports move_to_index once.
    """
    global _worker_sf, _worker_depth, _worker_npv, _worker_move_to_index
    sys.path.insert(0, _PROJECT_ROOT)
    sys.path.insert(0, str(Path(_PROJECT_ROOT) / "python"))
    from training.move_encoding import move_to_index
    _worker_move_to_index = move_to_index
    _worker_depth         = sf_depth
    _worker_npv           = n_pv
    _worker_sf            = _sf_start()


def _label_one(fen: str, temperature: float) -> dict | None:
    """
    Label a single FEN using the worker-local Stockfish process.
    Returns a sample dict or None if Stockfish returns no moves.
    Called inside a worker process — uses module-level globals set by _worker_init.
    """
    pvs = _sf_analyse(_worker_sf, fen, _worker_depth, _worker_npv)
    if not pvs:
        return None

    features = board_to_tensor(chess.Board(fen))

    best_cp   = pvs[0][1]
    stm_white = fen.split()[1] == 'w'
    white_cp  = best_cp if stm_white else -best_cp
    value     = np.float32(math.tanh(white_cp / 600.0))

    moves  = [m for m, _ in pvs]
    scores = np.array([s for _, s in pvs], dtype=np.float64)
    scores = (scores - scores[0]) / max(temperature, 1e-6)
    weights = np.exp(scores).astype(np.float32)
    weights /= weights.sum()

    indices = np.zeros(_worker_npv, dtype=np.int16)
    wts     = np.zeros(_worker_npv, dtype=np.float32)
    for j, (m, w) in enumerate(zip(moves, weights)):
        idx = _worker_move_to_index(m)
        if idx is not None:
            indices[j] = idx
            wts[j]     = w

    return {
        "features":   features,
        "value":      value,
        "policy_idx": indices,
        "policy_wt":  wts,
    }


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


# ── Endgame-targeted sampler ──────────────────────────────────────────────────

_ENDGAME_THRESHOLD = 9   # mirrors dataset.py


def _sample_endgame_fens(pgn_path: str, n_positions: int,
                          min_ply: int = 10,
                          stride: int = 3) -> Iterator[str]:
    """
    Stream through the PGN file yielding every position with <9 total pieces,
    subsampled by `stride` to reduce correlation within a single game.

    Unlike _sample_fens (one random position per game), this walks every move
    in every game and keeps all qualifying endgame positions, making it possible
    to collect hundreds of thousands of endgame positions from the same PGN.
    """
    needed = n_positions

    with open(pgn_path, encoding="utf-8", errors="replace") as fh:
        while needed > 0:
            game = chess.pgn.read_game(fh)
            if game is None:
                break

            node = game
            ply  = 0
            eg_ply = 0   # counter within the endgame stretch of this game
            while node.variations and needed > 0:
                node = node.variations[0]
                ply += 1
                if ply < min_ply:
                    continue
                board = node.board()
                if len(board.piece_map()) < _ENDGAME_THRESHOLD:
                    if eg_ply % stride == 0:
                        yield board.fen()
                        needed -= 1
                    eg_ply += 1
                else:
                    eg_ply = 0   # reset stride counter when leaving endgame


# ── Progress bar helper ───────────────────────────────────────────────────────

def _render_bar(done: int, total: int, rate: float,
                labeled: int, width: int = 30) -> str:
    frac  = done / max(total, 1)
    filled = int(frac * width)
    bar   = "#" * filled + "-" * (width - filled)
    pct   = frac * 100
    eta_s = (total - done) / max(rate, 1e-3)
    if eta_s < 3600:
        eta = f"{int(eta_s//60):02d}:{int(eta_s%60):02d}"
    else:
        eta = f"{eta_s/3600:.1f}h"
    return (f"\r  [{bar}] {pct:5.1f}%  "
            f"{done:>7}/{total}  labeled={labeled:>7}  "
            f"{rate:5.1f}/s  ETA {eta}   ")


# ── Main generation function ──────────────────────────────────────────────────

def generate(pgn_path: str, out_dir: str, n_positions: int,
             sf_depth: int, n_pv: int, temperature: float,
             n_workers: int, chunk_size: int = 10_000,
             target: str = "all", eg_stride: int = 3) -> None:
    """
    Generate n_positions labeled samples and write them to out_dir as
    .npz chunks of chunk_size rows each.

    target="all"     — one random position per game (ply 10–120)
    target="endgame" — every position with <9 pieces (strided), for
                       building a large dedicated endgame dataset
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n_workers = n_workers or (os.cpu_count() or 2)

    label = "endgame positions" if target == "endgame" else "positions"
    print(f"\n  Collecting {n_positions:,} {label} from {Path(pgn_path).name} …")
    t0 = time.time()

    if target == "endgame":
        fens = list(_sample_endgame_fens(pgn_path, n_positions, stride=eg_stride))
    else:
        fens = list(_sample_fens(pgn_path, n_positions))
    print(f"  Sampled {len(fens):,} FENs in {time.time()-t0:.1f}s")

    total = len(fens)
    print(f"  Labelling with Stockfish depth={sf_depth}, MultiPV={n_pv}, "
          f"{n_workers} workers …")

    all_samples: list[dict] = []
    done       = 0
    labeled    = 0
    t1         = time.time()
    last_print = t1

    with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_worker_init,
            initargs=(sf_depth, n_pv)) as pool:

        futures = {pool.submit(_label_one, fen, temperature): fen
                   for fen in fens}

        try:
            for fut in as_completed(futures):
                done += 1
                result = fut.result()
                if result is not None:
                    all_samples.append(result)
                    labeled += 1

                now = time.time()
                if now - last_print >= 0.5 or done == total:
                    rate = done / max(now - t1, 1e-3)
                    print(_render_bar(done, total, rate, labeled),
                          end="", flush=True)
                    last_print = now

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
