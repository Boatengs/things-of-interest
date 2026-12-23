"""Counters that turn tracks into per-class counts.

Three kinds of count, because different things of interest behave differently:

LineCounter: objects that move through a place (vehicles on a road, people
    through a doorway, sheep through a chute). Each track is counted once per
    line, in the direction it crossed.
ZoneCounter: objects that enter an area (a crosswalk, a pen). Each track is
    counted once per zone.
InventoryCounter: objects that stay put (buildings, parked cars, boats at a
    dock). Counted from what is visible in a steady view, not from crossings.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .motion import apply_affine
from .types import Detection, Track


def _side(p: tuple[float, float], a: np.ndarray, b: np.ndarray) -> float:
    """Positive on one side of the line through a and b, negative on the other."""
    return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def _segments_cross(p1, p2, a, b) -> bool:
    """True if the path p1 to p2 crosses the segment a to b."""
    d1, d2 = _side(p1, a, b), _side(p2, a, b)
    d3, d4 = _side(a, np.asarray(p1), np.asarray(p2)), _side(b, np.asarray(p1), np.asarray(p2))
    return (d1 * d2 < 0) and (d3 * d4 < 0)


class LineCounter:
    """Counts each track once when its ground point crosses a line segment.

    The line moves with the camera when a camera motion matrix is passed to
    update(), so a panning or shaking camera keeps the line on the same spot.
    """

    def __init__(self, a: tuple[float, float], b: tuple[float, float], name: str = "line") -> None:
        self.name = name
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.counted: set[int] = set()
        self.counts: dict[str, Counter] = {"in": Counter(), "out": Counter()}
        self.events: list[tuple[int, int, str, str]] = []  # (frame, id, label, direction)
        self._last_point: dict[int, tuple[float, float]] = {}

    def move_with_camera(self, m: np.ndarray) -> None:
        self.a, self.b = apply_affine(np.stack([self.a, self.b]), m)
        for tid, p in list(self._last_point.items()):
            self._last_point[tid] = tuple(apply_affine(np.asarray(p), m)[0])

    def update(self, frame_index: int, tracks: list[Track]) -> None:
        for t in tracks:
            p = t.bottom_center
            if abs(_side(p, self.a, self.b)) < 1e-9:
                # Exactly on the line: wait for the next frame to see which side
                # it ends up on, measured from the last point off the line.
                continue
            prev = self._last_point.get(t.track_id)
            self._last_point[t.track_id] = p
            if prev is None or t.track_id in self.counted:
                continue
            if _segments_cross(prev, p, self.a, self.b):
                direction = "in" if _side(p, self.a, self.b) > 0 else "out"
                self.counted.add(t.track_id)
                self.counts[direction][t.label] += 1
                self.events.append((frame_index, t.track_id, t.label, direction))

    def forget_positions(self) -> None:
        """Called after a scene cut: positions from the old view mean nothing."""
        self._last_point.clear()

    def totals(self) -> dict[str, int]:
        total: Counter = Counter()
        for c in self.counts.values():
            total.update(c)
        return dict(total)


class ZoneCounter:
    """Counts each track once when its ground point is inside a polygon."""

    def __init__(self, polygon: list[tuple[float, float]], name: str = "zone") -> None:
        self.name = name
        self.polygon = np.asarray(polygon, dtype=float)
        self.counted: set[int] = set()
        self.counts: Counter = Counter()

    def move_with_camera(self, m: np.ndarray) -> None:
        self.polygon = apply_affine(self.polygon, m)

    def _inside(self, p: tuple[float, float]) -> bool:
        x, y = p
        poly = self.polygon
        inside = False
        j = len(poly) - 1
        for i in range(len(poly)):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
                inside = not inside
            j = i
        return inside

    def update(self, frame_index: int, tracks: list[Track]) -> None:
        for t in tracks:
            if t.track_id not in self.counted and self._inside(t.bottom_center):
                self.counted.add(t.track_id)
                self.counts[t.label] += 1

    def totals(self) -> dict[str, int]:
        return dict(self.counts)


class InventoryCounter:
    """Counts stationary objects from a steady view.

    Each stationary object gets a slot, remembered by its position. A new
    detection that overlaps a slot (same class) is the same object seen again;
    one that overlaps none opens a new slot. An object counts as present when
    it was seen in at least min_presence of the recent frames, so a detector
    that misses it now and then, or a truck that hides it for a few seconds,
    does not change the count, while a one-frame false alarm never adds one.
    """

    def __init__(
        self,
        labels: set[str] | None = None,
        window: int = 30,
        min_score: float = 0.5,
        match_iou: float = 0.5,
        min_presence: float = 0.3,
    ) -> None:
        self.labels = labels
        self.window = window
        self.min_score = min_score
        self.match_iou = match_iou
        self.min_presence = min_presence
        self._slots: list[dict] = []  # {"label", "box", "seen": list[bool]}
        self._frames = 0

    def update(self, detections: list[Detection]) -> None:
        from .tracker import iou_matrix

        dets = [
            d
            for d in detections
            if d.score >= self.min_score and (self.labels is None or d.label in self.labels)
        ]
        self._frames += 1
        hit = [False] * len(self._slots)
        matched: set[int] = set()
        if dets and self._slots:
            sb = np.stack([s["box"] for s in self._slots])
            db = np.stack([d.as_array() for d in dets])
            iou = iou_matrix(sb, db)
            for j, d in enumerate(dets):
                best, best_iou = None, self.match_iou
                for i, s in enumerate(self._slots):
                    if s["label"] == d.label and not hit[i] and iou[i, j] >= best_iou:
                        best, best_iou = i, iou[i, j]
                if best is None:
                    continue
                hit[best] = True
                s = self._slots[best]
                s["box"] = 0.9 * s["box"] + 0.1 * d.as_array()
                matched.add(j)
        for i, s in enumerate(self._slots):
            s["seen"].append(hit[i])
            del s["seen"][: -self.window]
        for j, d in enumerate(dets):
            if j not in matched:
                self._slots.append({"label": d.label, "box": d.as_array(), "seen": [True]})
        # Forget slots that have not been seen for a whole window.
        self._slots = [s for s in self._slots if any(s["seen"])]

    def reset(self) -> None:
        self._slots = []
        self._frames = 0

    def totals(self) -> dict[str, int]:
        frames = min(self._frames, self.window)
        counts: Counter = Counter()
        for s in self._slots:
            if frames and sum(s["seen"]) / frames >= self.min_presence:
                counts[s["label"]] += 1
        return dict(counts)
