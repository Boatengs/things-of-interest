"""Core data types shared by the tracker and the counters."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One object found by a detector in one frame.

    box is (x1, y1, x2, y2) in pixels, score is the detector's confidence in
    [0, 1], and label is the object's class name, such as "car" or "sheep".
    """

    box: tuple[float, float, float, float]
    score: float
    label: str

    def as_array(self) -> np.ndarray:
        return np.asarray(self.box, dtype=float)


@dataclass
class Track:
    """An object followed across frames under one stable ID."""

    track_id: int
    label: str
    box: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    score: float = 0.0
    hits: int = 1
    age: int = 0
    frames_since_seen: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)
    last_box: np.ndarray | None = None
    camera_since_seen: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def __post_init__(self) -> None:
        if self.last_box is None:
            self.last_box = np.array(self.box, dtype=float)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Where the object meets the ground: the usual point for counting."""
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2.0, float(y2))
