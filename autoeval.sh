#!/usr/bin/env bash
# autoeval.sh — Control and runner script for the hourly ML auto-eval launchd job.
#
# Usage:
#   ./autoeval.sh --run       Run one eval batch (called by launchd)
#   ./autoeval.sh --enable    Install plist + load launchd job (start hourly schedule)
#   ./autoeval.sh --disable   Unload launchd job (stop schedule; plist stays installed)
#   ./autoeval.sh --status    Show whether the job is currently loaded

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLIST_SRC="$SCRIPT_DIR/com.cchess.autoeval.plist"
PLIST_DST="$HOME/Library/LaunchAgents/com.cchess.autoeval.plist"
CONDA_EXE="/opt/miniconda3/bin/conda"
PYTHON_SCRIPT="$SCRIPT_DIR/python/scripts/run_auto_eval.py"

case "${1:-}" in
  --run)
    exec "$CONDA_EXE" run -n AI python "$PYTHON_SCRIPT"
    ;;
  --enable)
    cp "$PLIST_SRC" "$PLIST_DST" || { echo "Failed to copy plist."; exit 1; }
    launchctl load "$PLIST_DST" && echo "Auto-eval enabled — runs every hour."
    ;;
  --disable)
    launchctl unload "$PLIST_DST" && echo "Auto-eval disabled."
    ;;
  --status)
    if launchctl list | grep -q "cchess.autoeval"; then
      echo "Auto-eval is loaded (running hourly)."
      launchctl list | grep "cchess.autoeval"
    else
      echo "Auto-eval is not loaded."
    fi
    ;;
  *)
    echo "Usage: $0 --run | --enable | --disable | --status"
    exit 1
    ;;
esac
