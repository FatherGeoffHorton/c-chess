"""
config_tui.py — Reusable Textual config TUI for training programs.

Usage:
    from python.core.config_tui import run_config_tui

    FIELDS = [
        # (key, label, type)
        # type: "int" | "float" | "str" | "opt_str" | "opt_path" | "ckpt_path" | "bool"
        ("lr",     "Learning Rate",  "float"),
        ("epochs", "Epochs",         "int"),
        ("resume", "Resume From",    "opt_path"),   # validated on run; must exist if non-empty
        ("ckpt",   "Checkpoint",     "ckpt_path"),  # bare filename; models/checkpoints/ prepended
    ]

    cfg = run_config_tui(cfg, FIELDS)   # blocks; returns edited cfg or raises SystemExit
"""
from __future__ import annotations

from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.screen import ModalScreen
from textual.widgets import DataTable, Footer, Header, Input, Label, Static

_CKPT_DIR = "models/checkpoints/"


def _ckpt_display(val) -> str:
    if not val:
        return ""
    s = str(val).replace("\\", "/")
    return s[len(_CKPT_DIR):] if s.lower().startswith(_CKPT_DIR) else s


def _ckpt_store(raw: str) -> str | None:
    v = raw.strip()
    if v.lower() in ("", "none"):
        return None
    v = v.replace("\\", "/")
    return v if "/" in v else _CKPT_DIR + v


class _EditScreen(ModalScreen[str | None]):
    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]

    def __init__(self, label: str, current: str):
        super().__init__()
        self._label   = label
        self._current = current

    def compose(self) -> ComposeResult:
        yield Label(f"  {self._label}")
        yield Input(value=self._current, id="edit_input")

    def on_mount(self):
        self.query_one("#edit_input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted):
        self.dismiss(event.value)


class ConfigApp(App[dict | None]):
    CSS = """
    Screen { align: center middle; }
    DataTable { height: auto; }
    _EditScreen { width: 60; height: auto; border: solid $accent; padding: 1; }
    #error { color: $error; height: auto; padding: 0 2; }
    """

    BINDINGS = [
        Binding("r", "run",      "Run"),
        Binding("q", "quit_app", "Quit"),
    ]

    def __init__(self, cfg: dict, fields: list):
        super().__init__()
        self._cfg    = dict(cfg)
        self._fields = fields
        self._cursor = 0

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Static("  Arrow keys to navigate · Enter to edit · r to run · q to quit",
                     id="hint")
        yield DataTable(id="table", cursor_type="row")
        yield Static("", id="error")
        yield Footer()

    def on_mount(self):
        table = self.query_one("#table", DataTable)
        table.add_columns("#", "Parameter", "Value")
        self._refresh_table()

    def _display_value(self, key: str, typ: str) -> str:
        val = self._cfg.get(key)
        if typ == "ckpt_path":
            return _ckpt_display(val)
        return str(val) if val is not None else ""

    def _refresh_table(self):
        table = self.query_one("#table", DataTable)
        table.clear()
        for i, (key, label, typ) in enumerate(self._fields):
            table.add_row(str(i + 1), label, self._display_value(key, typ))
        table.move_cursor(row=self._cursor)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted):
        self._cursor = event.cursor_row

    async def on_data_table_row_selected(self, event: DataTable.RowSelected):
        await self.action_edit()

    async def action_edit(self):
        key, label, typ = self._fields[self._cursor]
        current = self._display_value(key, typ)

        def handle(new_val: str | None):
            if new_val is None:
                return
            try:
                if   typ == "int":       self._cfg[key] = int(new_val)
                elif typ == "float":     self._cfg[key] = float(new_val)
                elif typ == "bool":      self._cfg[key] = new_val.lower() in ("1", "true", "yes")
                elif typ == "ckpt_path": self._cfg[key] = _ckpt_store(new_val)
                elif typ in ("opt_str", "opt_path"):
                    self._cfg[key] = None if new_val.strip().lower() in ("", "none") else new_val.strip()
                else:
                    self._cfg[key] = new_val
            except ValueError:
                pass
            self.query_one("#error", Static).update("")
            self._refresh_table()

        await self.push_screen(_EditScreen(label, current), handle)

    def action_run(self):
        errors = []
        for key, label, typ in self._fields:
            if typ in ("opt_path", "ckpt_path"):
                val = self._cfg.get(key)
                if val and not Path(val).exists():
                    errors.append(f"  {label}: file not found — {_ckpt_display(val)}")
        if errors:
            self.query_one("#error", Static).update("\n".join(errors))
            return
        self.exit(self._cfg)

    def action_quit_app(self):
        self.exit(None)


def run_config_tui(cfg: dict, fields: list) -> dict:
    """Show config TUI. Returns edited cfg or raises SystemExit on quit."""
    result = ConfigApp(cfg, fields).run()
    if result is None:
        raise SystemExit(0)
    return result
