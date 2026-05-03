"""
move_encoding.py — Convert UCI chess moves to/from 8×8×73 policy indices.

Encoding (AlphaZero-style, absolute board orientation — NOT flipped for colour,
matching our to_tensor() which also uses absolute coordinates):

    policy_index = from_sq * 73 + channel

    from_sq  = rank0 * 8 + file0   (a1=0, b1=1, …, h8=63)

    Channels (73 per from-square):
      0–55   Queen-like moves:  8 directions × 7 distances
                 dir order: N, NE, E, SE, S, SW, W, NW
                 channel = dir_idx * 7 + (distance - 1)
      56–63  Knight moves:  8 offset pairs
                 (drank, dfile): (2,1),(1,2),(-1,2),(-2,1),(-2,-1),(-1,-2),(1,-2),(2,-1)
                 channel = 56 + offset_idx
      64–72  Underpromotions:  3 pieces × 3 push-directions
                 pieces:  n=0, b=1, r=2   (queen promo = queen-like, no extra channel)
                 dfile:   -1→0, 0→1, +1→2
                 channel = 64 + piece_idx * 3 + dfile_idx
"""
from __future__ import annotations

POLICY_SIZE = 4672   # 64 squares × 73 channels

# (drank, dfile) for directions 0-7
_QUEEN_DIRS: list[tuple[int, int]] = [
    ( 1,  0),   # 0 N
    ( 1,  1),   # 1 NE
    ( 0,  1),   # 2 E
    (-1,  1),   # 3 SE
    (-1,  0),   # 4 S
    (-1, -1),   # 5 SW
    ( 0, -1),   # 6 W
    ( 1, -1),   # 7 NW
]
_DIR_IDX: dict[tuple[int, int], int] = {d: i for i, d in enumerate(_QUEEN_DIRS)}

_KNIGHT_OFFSETS: list[tuple[int, int]] = [
    ( 2,  1), ( 1,  2), (-1,  2), (-2,  1),
    (-2, -1), (-1, -2), ( 1, -2), ( 2, -1),
]
_KNIGHT_IDX: dict[tuple[int, int], int] = {d: i for i, d in enumerate(_KNIGHT_OFFSETS)}

_PROMO_PIECE: dict[str, int] = {'n': 0, 'b': 1, 'r': 2}


def _parse_sq(s: str) -> int:
    """'e2' → rank0*8+file0  (a1=0, h8=63)."""
    return (int(s[1]) - 1) * 8 + (ord(s[0]) - ord('a'))


def move_to_index(uci: str) -> int | None:
    """
    Convert a UCI move string (e.g. 'e2e4', 'e7e8q', 'e7e8n') to a
    policy index in [0, 4672).  Returns None for unrecognised input.
    """
    if len(uci) < 4:
        return None
    from_sq = _parse_sq(uci[0:2])
    to_sq   = _parse_sq(uci[2:4])
    promo   = uci[4] if len(uci) == 5 else None

    fr, ff = divmod(from_sq, 8)
    tr, tf = divmod(to_sq,   8)
    drank, dfile = tr - fr, tf - ff

    # Underpromotion (r, b, n — not q)
    if promo and promo != 'q':
        piece_idx = _PROMO_PIECE.get(promo)
        if piece_idx is None:
            return None
        dfile_idx = dfile + 1          # -1,0,+1 → 0,1,2
        return from_sq * 73 + 64 + piece_idx * 3 + dfile_idx

    # Knight move
    if (drank, dfile) in _KNIGHT_IDX:
        return from_sq * 73 + 56 + _KNIGHT_IDX[(drank, dfile)]

    # Queen-like move (including queen promotion)
    dist = max(abs(drank), abs(dfile))
    if dist == 0:
        return None
    norm = (drank // dist, dfile // dist)
    dir_idx = _DIR_IDX.get(norm)
    if dir_idx is None:
        return None
    return from_sq * 73 + dir_idx * 7 + (dist - 1)


def index_to_sq_channel(idx: int) -> tuple[int, int]:
    """Return (from_sq, channel) for a policy index — useful for debugging."""
    return divmod(idx, 73)
