"""
opening_book.py — Polyglot opening book reader.

Reads a standard .bin (Polyglot) opening book.  Each 16-byte entry:
  key    uint64 big-endian   Zobrist hash (Polyglot-compatible)
  move   uint16 big-endian   encoded move (see _decode_move)
  weight uint16 big-endian   relative frequency
  learn  uint32 big-endian   unused

Position.hash() returns the Polyglot-compatible hash directly, so no
separate hash computation is needed.
"""
from __future__ import annotations

import random
import struct
from pathlib import Path

_ENTRY_SIZE = 16
_FMT        = ">QHHI"   # key, move, weight, learn

_FILES = "abcdefgh"
_RANKS = "12345678"
_PROMO = {1: "n", 2: "b", 3: "r", 4: "q"}

# Polyglot castling: king moves to rook square → convert to standard UCI
_CASTLE_FIX = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}


def _decode_move(bits: int) -> str:
    to_file   = (bits >> 0) & 7
    to_rank   = (bits >> 3) & 7
    from_file = (bits >> 6) & 7
    from_rank = (bits >> 9) & 7
    promo     = (bits >> 12) & 7
    uci = _FILES[from_file] + _RANKS[from_rank] + _FILES[to_file] + _RANKS[to_rank]
    if promo:
        uci += _PROMO[promo]
    return _CASTLE_FIX.get(uci, uci)


class OpeningBook:
    def __init__(self, path: str | Path):
        data = Path(path).read_bytes()
        assert len(data) % _ENTRY_SIZE == 0, "Corrupt Polyglot book"
        self._data      = data
        self._n_entries = len(data) // _ENTRY_SIZE

    def _read(self, i: int) -> tuple[int, int, int, int]:
        return struct.unpack_from(_FMT, self._data, i * _ENTRY_SIZE)

    def _key_at(self, i: int) -> int:
        return struct.unpack_from(">Q", self._data, i * _ENTRY_SIZE)[0]

    def probe(self, key: int) -> str | None:
        """Return a UCI move for the given Polyglot hash, or None if not in book."""
        # Binary search for the first entry with this key
        lo, hi = 0, self._n_entries
        while lo < hi:
            mid = (lo + hi) // 2
            if self._key_at(mid) < key:
                lo = mid + 1
            else:
                hi = mid

        # Collect all entries with this key
        candidates: list[tuple[int, int]] = []
        i = lo
        while i < self._n_entries:
            k, move, weight, _ = self._read(i)
            if k != key:
                break
            candidates.append((move, weight))
            i += 1

        if not candidates:
            return None

        # Weighted random selection
        total = sum(w for _, w in candidates)
        if total == 0:
            bits = random.choice([m for m, _ in candidates])
        else:
            r = random.randint(0, total - 1)
            acc = 0
            bits = candidates[-1][0]
            for m, w in candidates:
                acc += w
                if r < acc:
                    bits = m
                    break

        return _decode_move(bits)
