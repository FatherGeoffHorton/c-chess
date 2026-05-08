#!/usr/bin/env python3
"""
run_game_viewer.py — Browse and step through PGN games interactively.

Run with: conda run -n AI python python/scripts/run_game_viewer.py
  Or:    conda run -n AI python python/scripts/run_game_viewer.py logs/match.pgn

Controls during replay:
  → l Space   next move
  ← h         previous move
  g           back to game list
  q           quit
"""
from __future__ import annotations

import json
import re
import sys
import tty
import termios
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_ROOT  = _PROJECT_ROOT / "python"
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PYTHON_ROOT))

from core.config_tui import run_config_tui
from core.utils      import CONFIG_DIR, ensure_dirs

CONFIG_FILE = CONFIG_DIR / "run_game_viewer.json"

DEFAULTS: dict = {"pgn_file": "logs/match.pgn"}

FIELDS = [("pgn_file", "PGN file to view", "opt_path")]

# ── Unicode pieces ─────────────────────────────────────────────────────────────

_PIECE = {
    'K': '♔', 'Q': '♕', 'R': '♖', 'B': '♗', 'N': '♘', 'P': '♙',
    'k': '♚', 'q': '♛', 'r': '♜', 'b': '♝', 'n': '♞', 'p': '♟',
    '.': '·',
}

# ── PGN parsing ────────────────────────────────────────────────────────────────

def _parse_pgn(path: str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    raw_games = re.split(r'(?=\[Event\s)', text.strip())
    games = []
    for raw in raw_games:
        raw = raw.strip()
        if not raw:
            continue
        headers: dict[str, str] = {}
        for m in re.finditer(r'\[(\w+)\s+"([^"]*)"\]', raw):
            headers[m.group(1)] = m.group(2)

        move_text = re.sub(r'\[[^\]]*\]', '', raw)
        move_text = re.sub(r'\{[^}]*\}', ' ', move_text)
        move_text = re.sub(r'\$\d+', ' ', move_text)
        move_text = re.sub(r'\d+\.+', ' ', move_text)

        result_tokens = {'1-0', '0-1', '1/2-1/2', '*'}
        moves = [t for t in move_text.split() if t not in result_tokens]

        games.append({
            "headers": headers,
            "moves":   moves,
            "result":  headers.get("Result", "*"),
            "white":   headers.get("White", "?"),
            "black":   headers.get("Black", "?"),
            "fen":     headers.get("FEN"),
        })
    return games


# ── Board display ──────────────────────────────────────────────────────────────

# 256-colour square backgrounds and piece foregrounds
_SQ_LIGHT = "\033[48;5;223m"   # wheat
_SQ_DARK  = "\033[48;5;130m"   # warm brown
_FG_WHITE = "\033[1;97m"       # bold bright white
_FG_BLACK = "\033[1;30m"       # bold dark
_RST      = "\033[0m"


def _draw_board(fen: str) -> list[str]:
    """Return 10 lines: file labels, 8 coloured rank rows, file labels.
    Each cell is 3 chars wide: space + piece + space on a coloured background."""
    placement = fen.split()[0]
    board = []
    for rank_str in placement.split('/'):
        row = []
        for c in rank_str:
            if c.isdigit():
                row.extend(['.'] * int(c))
            else:
                row.append(c)
        board.append(row)  # board[0] = rank 8

    # File labels: 2-char rank prefix + 3 chars per file
    files = "  " + "".join(f" {c} " for c in "abcdefgh")
    lines = [files]
    for r, row in enumerate(board):
        rank_num = 8 - r
        cells = ""
        for f, piece in enumerate(row):
            # a1 is dark: dark when (file_idx + rank_idx_from_1) % 2 == 0
            # file_idx=f, rank_idx_from_1 = rank_num-1 = 7-r
            dark = (f + (7 - r)) % 2 == 0
            bg   = _SQ_DARK if dark else _SQ_LIGHT
            if piece == '.':
                cells += f"{bg}   {_RST}"
            elif piece.isupper():
                cells += f"{bg}{_FG_WHITE} {_PIECE.get(piece, piece)} {_RST}"
            else:
                cells += f"{bg}{_FG_BLACK} {_PIECE.get(piece, piece)} {_RST}"
        lines.append(f"{rank_num} {cells} {rank_num}")
    lines.append(files)
    return lines


# ── SAN → UCI ──────────────────────────────────────────────────────────────────

def _san_to_uci(pos, san: str) -> str | None:
    clean = san.rstrip('+#!?')
    for uci in pos.legal_moves():
        if pos.move_to_san(uci).rstrip('+#') == clean:
            return uci
    return None


def _precompute(game: dict) -> tuple[list[str], list[str], str | None]:
    """Return (fens, san_moves, error). fens[i] = FEN after i moves."""
    from engine import Position
    pos = Position()
    if game["fen"]:
        pos.set_fen(game["fen"])

    fens     = [pos.fen()]
    executed: list[str] = []

    for san in game["moves"]:
        uci = _san_to_uci(pos, san)
        if uci is None:
            return fens, executed, f"Cannot parse move: {san!r}"
        pos.make_move(uci)
        fens.append(pos.fen())
        executed.append(san)

    return fens, executed, None


# ── Move list display ──────────────────────────────────────────────────────────

def _format_moves(san_moves: list[str], step: int, width: int = 68) -> list[str]:
    """Wrap the move list; bracket + bold the move at position `step` (1-based)."""
    BOLD = "\033[1;33m"
    RST  = "\033[0m"

    tokens: list[str] = []
    for i, san in enumerate(san_moves):
        prefix = f"{i//2 + 1}." if i % 2 == 0 else ""
        tokens.append(f"{prefix}{san}")

    # Wrap into lines (using plain text for width accounting; apply ANSI after)
    lines: list[str] = []
    cur   = ""
    cur_i = 0  # index of first token on current line (0-based)
    line_starts: list[int] = [0]

    for i, tok in enumerate(tokens):
        if cur:
            if len(cur) + 1 + len(tok) > width:
                lines.append(cur)
                cur = tok
                line_starts.append(i)
            else:
                cur += " " + tok
        else:
            cur = tok
    if cur:
        lines.append(cur)

    if not lines:
        return []

    # Find which line contains move `step` (1-based token index)
    cur_line_idx = 0
    if step > 0 and step <= len(tokens):
        tok_i = step - 1  # 0-based index in tokens
        for li in range(len(lines) - 1, -1, -1):
            if line_starts[li] <= tok_i:
                cur_line_idx = li
                break

    # Apply ANSI highlight to the token on its line
    display_lines = list(lines)
    if step > 0 and step <= len(tokens):
        tok_i   = step - 1
        plain   = tokens[tok_i]
        li      = cur_line_idx
        # Replace only the first occurrence of this plain token in the line
        display_lines[li] = display_lines[li].replace(
            plain, f"[{BOLD}{plain}{RST}]", 1
        )

    # Return a window: 1 line before + current + 2 lines after (capped at 4 total)
    start = max(0, cur_line_idx - 1)
    end   = min(len(display_lines), cur_line_idx + 3)
    return display_lines[start:end]


# ── Keyboard ───────────────────────────────────────────────────────────────────

def _getch() -> str:
    fd  = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == '\x1b':
            c2 = sys.stdin.read(1)
            if c2 == '[':
                c3 = sys.stdin.read(1)
                if c3 == 'C': return 'right'
                if c3 == 'D': return 'left'
            return 'esc'
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ── Game list ──────────────────────────────────────────────────────────────────

def _show_game_list(games: list[dict], path: str) -> int | None:
    """Print game list; return 0-based index or None to quit."""
    W = 72
    print(f"\n  {path}  ({len(games)} game{'s' if len(games) != 1 else ''})\n")
    print(f"  {'#':>4}  {'White':<26}  {'Black':<26}  {'Result':>9}  {'Moves':>5}")
    print(f"  {'─'*4}  {'─'*26}  {'─'*26}  {'─'*9}  {'─'*5}")
    for i, g in enumerate(games):
        full_moves = (len(g["moves"]) + 1) // 2
        result = g["result"]
        winner = ("White" if result == "1-0" else
                  "Black" if result == "0-1" else
                  "Draw"  if result == "1/2-1/2" else result)
        print(f"  {i+1:>4}  {g['white']:<26.26}  {g['black']:<26.26}"
              f"  {winner:>9}  {full_moves:>5}")
    print()

    while True:
        try:
            raw = input("  Game number (q to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if raw.lower() in ('q', 'quit'):
            return None
        try:
            n = int(raw)
            if 1 <= n <= len(games):
                return n - 1
            print(f"  Enter a number between 1 and {len(games)}.")
        except ValueError:
            print("  Please enter a number or q.")


# ── Game viewer ────────────────────────────────────────────────────────────────

def _view_game(game: dict, game_idx: int, n_games: int) -> str:
    """Interactive board viewer. Returns 'list' or 'quit'."""
    print("\033[2J\033[H  Loading …", end="", flush=True)
    fens, san_moves, err = _precompute(game)
    n_steps = len(san_moves)
    step    = 0
    W       = 72
    sep     = "─" * W

    while True:
        fen         = fens[step]
        board_lines = _draw_board(fen)
        stm         = "White" if step % 2 == 0 else "Black"

        if step == 0:
            move_info = f"Start  ·  {stm} to move"
        else:
            mn     = (step + 1) // 2
            colour = "White" if step % 2 == 1 else "Black"
            last   = san_moves[step - 1]
            mv_str = f"{mn}.{last}" if colour == "White" else f"{mn}…{last}"
            move_info = f"Move {step}/{n_steps}  ·  {mv_str}  ·  {stm} to move"

        header    = f"Game {game_idx+1}/{n_games}  ·  {game['white']} vs {game['black']}  ·  {game['result']}"
        move_disp = _format_moves(san_moves, step)
        nav       = "← h: prev    → l Space: next    g: game list    q: quit"

        # ── Render ────────────────────────────────────────────────────────────
        print("\033[2J\033[H", end="")
        print(sep)
        print(f"  {header}")
        print(sep)
        for line in board_lines:
            print(f"  {line}")
        print()
        print(f"  {move_info}")
        print()
        for line in move_disp:
            print(f"  {line}")
        if err:
            print(f"  \033[31m⚠ stopped: {err}\033[0m")
        print()
        print(f"  {nav}")
        print(sep)

        # ── Input ─────────────────────────────────────────────────────────────
        key = _getch()
        if key in ('right', 'l', ' ') and step < n_steps:
            step += 1
        elif key in ('left', 'h') and step > 0:
            step -= 1
        elif key == 'g':
            return 'list'
        elif key in ('q', '\x03', '\x04', 'esc'):
            return 'quit'


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ensure_dirs()

    # Accept a PGN path directly on the command line (skips TUI)
    if len(sys.argv) > 1 and not sys.argv[1].startswith('-'):
        pgn_path = sys.argv[1]
    else:
        cfg = dict(DEFAULTS)
        if CONFIG_FILE.exists():
            cfg.update(json.loads(CONFIG_FILE.read_text()))
        cfg = run_config_tui(cfg, FIELDS)
        CONFIG_FILE.write_text(json.dumps(cfg, indent=2))
        pgn_path = cfg["pgn_file"]

    p = Path(pgn_path)
    if not p.is_absolute():
        candidate = _PROJECT_ROOT / pgn_path
        if candidate.exists():
            p = candidate

    if not p.exists():
        print(f"File not found: {p}")
        sys.exit(1)

    games = _parse_pgn(str(p))
    if not games:
        print("No games found.")
        sys.exit(1)

    while True:
        idx = _show_game_list(games, str(p))
        if idx is None:
            break
        action = _view_game(games[idx], idx, len(games))
        if action == 'quit':
            break

    print()


if __name__ == "__main__":
    main()
