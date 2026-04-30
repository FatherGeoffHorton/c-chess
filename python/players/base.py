from abc import ABC, abstractmethod


class Player(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier shown in match output."""
        ...

    @abstractmethod
    def choose_move(self, pos) -> str:
        """Return a UCI move string for the given Position. Empty string if no move."""
        ...

    def new_game(self) -> None:
        """Called once before each game starts. Override to reset per-game state."""

    def close(self) -> None:
        """Release resources (e.g. subprocess). Called when the match is over."""
