import subprocess
from .base import Player


class StockfishPlayer(Player):
    def __init__(self, elo: int = 0, time_ms: int = 100):
        self._elo     = elo
        self._time_ms = time_ms
        self._proc    = self._launch()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _launch(self) -> subprocess.Popen:
        proc = subprocess.Popen(
            ["stockfish"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._send(proc, "uci")
        self._read_until(proc, "uciok")
        self._send(proc, "isready")
        self._read_until(proc, "readyok")
        if self._elo > 0:
            self._send(proc, "setoption name UCI_LimitStrength value true")
            self._send(proc, f"setoption name UCI_Elo value {self._elo}")
        return proc

    def _send(self, proc: subprocess.Popen, cmd: str) -> None:
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()

    def _read_until(self, proc: subprocess.Popen, token: str) -> list[str]:
        lines: list[str] = []
        while True:
            line = proc.stdout.readline().strip()
            lines.append(line)
            if token in line:
                return lines

    # ── Player interface ──────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        if self._elo > 0:
            return f"Stockfish(elo={self._elo})"
        return f"Stockfish(t={self._time_ms}ms)"

    def choose_move(self, pos) -> str:
        self._send(self._proc, f"position fen {pos.fen()}")
        self._send(self._proc, f"go movetime {self._time_ms}")
        lines = self._read_until(self._proc, "bestmove")
        for line in lines:
            if line.startswith("bestmove"):
                parts = line.split()
                if len(parts) >= 2 and parts[1] != "(none)":
                    return parts[1]
        return ""

    def new_game(self) -> None:
        self._send(self._proc, "ucinewgame")

    def close(self) -> None:
        try:
            self._send(self._proc, "quit")
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()
        self._proc = None

    def __del__(self) -> None:
        if self._proc is not None:
            try:
                self.close()
            except Exception:
                pass
