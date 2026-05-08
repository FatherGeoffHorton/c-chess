#!/usr/bin/env python3
"""
run.py — Script launcher for c-chess.

Usage:
  python run.py            interactive menu
  python run.py <number>   run by menu index
  python run.py <name>     run by name fragment  (e.g. "distill", "match")
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

_ROOT    = Path(__file__).resolve().parent
_SCRIPTS = _ROOT / "python" / "scripts"


def _description(path: Path) -> str:
    """Extract the one-line description from a script's module docstring."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        doc  = ast.get_docstring(tree) or ""
        line = doc.splitlines()[0] if doc else ""
        # docstrings follow "filename — description"; return the description part
        return line.split(" — ", 1)[-1].rstrip(".")
    except Exception:
        return ""


def _load_scripts() -> list[tuple[str, Path, str]]:
    """Return sorted list of (display_name, path, description)."""
    entries = []
    for p in sorted(_SCRIPTS.glob("run_*.py")):
        name = p.stem[4:]   # strip "run_" prefix
        entries.append((name, p, _description(p)))
    return entries


def _show_menu(entries: list[tuple[str, Path, str]]) -> None:
    W    = 72
    ncol = max(len(name) for name, _, _ in entries)
    print(f"\n  {'─' * W}")
    print(f"  c-chess scripts")
    print(f"  {'─' * W}")
    for i, (name, _, desc) in enumerate(entries, 1):
        print(f"  {i:>2}  {name:<{ncol}}  {desc}")
    print(f"  {'─' * W}\n")


def _resolve(arg: str, entries: list[tuple[str, Path, str]]) -> Path | None:
    """Resolve a number or name fragment to a script path."""
    try:
        idx = int(arg) - 1
        if 0 <= idx < len(entries):
            return entries[idx][1]
        return None
    except ValueError:
        pass
    matches = [p for name, p, _ in entries if arg.lower() in name.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print(f"  Ambiguous: matches {[p.stem for p in matches]}")
    return None


def main() -> None:
    entries = _load_scripts()
    if not entries:
        print("No run_*.py scripts found in python/scripts/.")
        sys.exit(1)

    # Non-interactive: argument on command line
    if len(sys.argv) > 1:
        script = _resolve(sys.argv[1], entries)
        if script is None:
            print(f"No match for {sys.argv[1]!r}.")
            _show_menu(entries)
            sys.exit(1)
        os.chdir(_ROOT)
        os.execv(sys.executable, [sys.executable, str(script)])

    # Interactive menu
    _show_menu(entries)
    while True:
        try:
            raw = input("  Pick a script (number or name, q to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
        if raw.lower() in ("q", "quit"):
            sys.exit(0)
        script = _resolve(raw, entries)
        if script is not None:
            print()
            os.chdir(_ROOT)
            os.execv(sys.executable, [sys.executable, str(script)])
        else:
            print(f"  No match for {raw!r} — enter a number (1–{len(entries)}) or name fragment.\n")


if __name__ == "__main__":
    main()
