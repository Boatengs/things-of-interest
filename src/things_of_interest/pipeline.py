"""Ties detection output, camera motion, cut detection, tracking and counting together."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .counting import InventoryCounter, LineCounter, ZoneCounter
from .motion import CameraMotion, CutDetector
from .tracker import Tracker
from .types import Detection, Track


@dataclass
class FrameResult:
    frame_index: int
    tracks: list[Track]
    cut: bool
    camera_motion: np.ndarray
    line_totals: dict[str, dict[str, int]] = field(default_factory=dict)
    zone_totals: dict[str, dict[str, int]] = field(default_factory=dict)
    inventory: dict[str, int] = field(default_factory=dict)


class ThingsOfInterest:
    """Counts every class of object separately, frame by frame.

    Feed it each frame together with that frame's detections (from any
    detector). Moving objects are counted by lines and zones; stationary
    classes listed in static_labels are counted by the inventory counter.
    """

    def __init__(
        self,
        lines: Sequence[LineCounter] = (),
        zones: Sequence[ZoneCounter] = (),
        static_labels: set[str] | None = None,
        tracker: Tracker | None = None,
        compensate_camera: bool = True,
        detect_cuts: bool = True,
    ) -> None:
        self.lines = list(lines)
        self.zones = list(zones)
        self.static_labels = static_labels or set()
        self.tracker = tracker or Tracker()
        self.camera = CameraMotion() if compensate_camera else None
        self.cuts = CutDetector() if detect_cuts else None
        self.inventory = InventoryCounter(labels=self.static_labels) if self.static_labels else None
        self.frame_index = -1
        self.cut_frames: list[int] = []

    def process(self, frame: np.ndarray | None, detections: Sequence[Detection]) -> FrameResult:
        self.frame_index += 1
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        m = identity
        cut = False

        if frame is not None and self.cuts is not None and self.cuts.update(frame):
            cut = True
            self.cut_frames.append(self.frame_index)
            # A new view: old tracks and positions mean nothing here.
            self.tracker.reset()
            for line in self.lines:
                line.forget_positions()
            if self.inventory is not None:
                self.inventory.reset()
            if self.camera is not None:
                self.camera.reset()

        if frame is not None and self.camera is not None:
            m = self.camera.update(frame)
            if cut:
                m = identity

        moving = [d for d in detections if d.label not in self.static_labels]
        static = [d for d in detections if d.label in self.static_labels]

        if not np.allclose(m, identity):
            for line in self.lines:
                line.move_with_camera(m)
            for zone in self.zones:
                zone.move_with_camera(m)

        shift = None if np.allclose(m, identity) else m[:, 2]
        tracks = self.tracker.update(moving, camera_shift=shift)
        for line in self.lines:
            line.update(self.frame_index, tracks)
        for zone in self.zones:
            zone.update(self.frame_index, tracks)
        if self.inventory is not None:
            self.inventory.update(static)

        return FrameResult(
            frame_index=self.frame_index,
            tracks=tracks,
            cut=cut,
            camera_motion=m,
            line_totals={l.name: l.totals() for l in self.lines},
            zone_totals={z.name: z.totals() for z in self.zones},
            inventory=self.inventory.totals() if self.inventory else {},
        )
