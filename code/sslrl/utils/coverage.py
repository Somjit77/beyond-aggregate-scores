"""State-visitation coverage measurement for Atari training runs.

This records an *environment-appropriate exploration measurement* alongside the
usual scalar return, so that exploration can be assessed directly rather than
inferred from return. It is opt-in (``logging.log_coverage: true``) and has no
effect on the agent, the reward, or the evaluation protocol when disabled.

Discretisation follows the standard Atari pseudo-count preprocessing: the 84x84
grayscale observation is downsampled to 42x42 and quantised to 3 bits before
hashing (Bellemare et al., 2016). Raw 128-byte ALE RAM is deliberately NOT used
as the state key -- it does not saturate within a 100k-step budget (measured:
~20000 distinct states out of 20000 steps on every game tested), so it cannot
distinguish games or agents.

For games with a documented room/level RAM byte, the set of distinct rooms is
also recorded as a semantically interpretable secondary measure.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - optional
    cv2 = None

# RAM byte holding the current room/level, for games where it is well documented.
ROOM_BYTE = {"montezuma_revenge": 3}


class CoverageTracker:
    """Accumulates distinct-state counts over a training run."""

    def __init__(self, game: str, results_dir: str | Path, snapshot_interval: int = 1000):
        self.game = game
        self.results_dir = Path(results_dir)
        self.snapshot_interval = int(snapshot_interval)
        self.room_byte = ROOM_BYTE.get(game)
        self._states: set[bytes] = set()
        self._rooms: set[int] = set()
        self.snapshots: list[dict] = []

    @staticmethod
    def _key(frame: np.ndarray) -> bytes:
        """42x42 at 3-bit greyscale, hashed."""
        small = cv2.resize(frame, (42, 42), interpolation=cv2.INTER_AREA)
        return hashlib.blake2b((small >> 5).astype(np.uint8).tobytes(), digest_size=16).digest()

    def observe(self, state, ale=None, step: int | None = None) -> None:
        """Record one visited state.

        ``state`` is the agent's frame stack; only the most recent frame is used,
        so the count measures distinct observations rather than distinct histories.
        """
        if cv2 is None:
            return
        frame = state[-1]
        if hasattr(frame, "detach"):
            frame = frame.detach().cpu().numpy()
        frame = np.asarray(frame)
        if frame.dtype != np.uint8:  # training frames are float in [0, 1]
            frame = (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
        self._states.add(self._key(frame))
        if self.room_byte is not None and ale is not None:
            self._rooms.add(int(np.asarray(ale.getRAM())[self.room_byte]))
        if step is not None and self.snapshot_interval and step % self.snapshot_interval == 0:
            self.snapshots.append(
                {"step": int(step), "n_states": len(self._states), "n_rooms": len(self._rooms)}
            )

    @property
    def n_states(self) -> int:
        return len(self._states)

    @property
    def n_rooms(self) -> int:
        return len(self._rooms)

    def save(self, filename: str = "coverage.json") -> None:
        payload = {
            "game": self.game,
            "n_states_final": len(self._states),
            "n_rooms_final": len(self._rooms) if self.room_byte is not None else None,
            "snapshots": self.snapshots,
        }
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / filename).write_text(json.dumps(payload, indent=2))
