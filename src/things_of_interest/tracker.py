"""Multi-object tracker in the style of ByteTrack.

Each frame, existing tracks are moved forward by their own velocity (and by
the camera's motion, if known), then matched to new detections by box overlap.
High-confidence detections are matched first; low-confidence ones are then
used only to keep existing tracks alive, which is what lets a briefly occluded
object keep its ID. Tracks that go unseen are kept for a while so that an
object reappearing near where it was expected recovers its old ID instead of
being counted again under a new one.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import Detection, Track


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union between every box in a and every box in b."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = a[:, None, :]
    b = b[None, :, :]
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def _center_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between box centers, divided by the larger box's diagonal."""
    ca = np.stack([(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2], axis=1)
    cb = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], axis=1)
    d = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
    diag_a = np.hypot(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1])
    diag_b = np.hypot(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    scale = np.maximum(diag_a[:, None], diag_b[None, :])
    return d / np.maximum(scale, 1e-6)


class Tracker:
    """Assigns stable IDs to detections across frames.

    Parameters
    ----------
    high_score: detections at or above this confidence can start new tracks.
    low_score: detections between low_score and high_score only extend tracks.
    match_iou: minimum overlap for a detection to continue a visible track.
    max_lost: frames a track may go unseen before it is dropped.
    recovery_distance: how far (in box diagonals) a reappearing object may be
        from its predicted position and still recover its old ID.
    min_hits: detections a new track needs before it is reported as confirmed.
    """

    def __init__(
        self,
        high_score: float = 0.5,
        low_score: float = 0.1,
        match_iou: float = 0.3,
        max_lost: int = 30,
        recovery_distance: float = 1.0,
        min_hits: int = 2,
        velocity_smoothing: float = 0.6,
    ) -> None:
        self.high_score = high_score
        self.low_score = low_score
        self.match_iou = match_iou
        self.max_lost = max_lost
        self.recovery_distance = recovery_distance
        self.min_hits = min_hits
        self.velocity_smoothing = velocity_smoothing
        self.tracks: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        """Forget every track, as after a scene cut. IDs are never reused."""
        self.tracks = []

    def _predict(self, camera_shift: np.ndarray | None) -> None:
        for t in self.tracks:
            t.box = t.box + t.velocity
            if camera_shift is not None:
                shift4 = np.array(
                    [camera_shift[0], camera_shift[1], camera_shift[0], camera_shift[1]]
                )
                t.box = t.box + shift4
                t.camera_since_seen = t.camera_since_seen + shift4
            t.age += 1
            t.frames_since_seen += 1

    def _update_track(self, t: Track, det: Detection, camera_shift: np.ndarray | None) -> None:
        new_box = det.as_array()
        # Velocity is the object's own motion: where it is now, minus where it
        # was last seen, minus how far the camera moved in between.
        own_motion = new_box - t.last_box - t.camera_since_seen
        steps = max(t.frames_since_seen, 1)
        per_frame = own_motion / steps
        a = self.velocity_smoothing
        t.velocity = a * t.velocity + (1 - a) * per_frame
        t.box = new_box
        t.last_box = new_box.copy()
        t.camera_since_seen = np.zeros(4)
        t.score = det.score
        t.hits += 1
        t.frames_since_seen = 0
        t.history.append(t.bottom_center)

    def _match(self, tracks: list[Track], dets: list[Detection], use_distance: bool):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        tb = np.stack([t.box for t in tracks])
        db = np.stack([d.as_array() for d in dets])
        iou = iou_matrix(tb, db)
        cost = 1.0 - iou
        allowed = iou >= self.match_iou
        if use_distance:
            dist = _center_distance(tb, db)
            near = dist <= self.recovery_distance
            allowed = allowed | near
            cost = np.where(iou >= self.match_iou, cost, 1.0 + dist)
        # Never let a track change class.
        same_label = np.array([[t.label == d.label for d in dets] for t in tracks])
        allowed &= same_label
        cost = np.where(allowed, cost, 1e6)
        rows, cols = linear_sum_assignment(cost)
        matches = [(r, c) for r, c in zip(rows, cols) if allowed[r, c]]
        matched_t = {r for r, _ in matches}
        matched_d = {c for _, c in matches}
        return (
            matches,
            [i for i in range(len(tracks)) if i not in matched_t],
            [j for j in range(len(dets)) if j not in matched_d],
        )

    def update(
        self, detections: Sequence[Detection], camera_shift: np.ndarray | None = None
    ) -> list[Track]:
        """Advance one frame. Returns the confirmed tracks seen in this frame."""
        self._predict(camera_shift)
        high = [d for d in detections if d.score >= self.high_score]
        low = [d for d in detections if self.low_score <= d.score < self.high_score]

        visible = [t for t in self.tracks if t.frames_since_seen <= 1]
        lost = [t for t in self.tracks if t.frames_since_seen > 1]

        # 1. Visible tracks take high-confidence detections by overlap.
        m1, un_vis, un_high = self._match(visible, high, use_distance=False)
        for ti, di in m1:
            self._update_track(visible[ti], high[di], camera_shift)

        # 2. Lost tracks try to recover from the remaining high-confidence ones,
        #    allowing a jump of up to recovery_distance box diagonals.
        rest_high = [high[j] for j in un_high]
        m2, _, un_high2 = self._match(lost, rest_high, use_distance=True)
        for ti, di in m2:
            self._update_track(lost[ti], rest_high[di], camera_shift)

        # 3. Still-unmatched visible tracks are kept alive by low-confidence boxes.
        left_vis = [visible[i] for i in un_vis]
        m3, _, _ = self._match(left_vis, low, use_distance=False)
        for ti, di in m3:
            self._update_track(left_vis[ti], low[di], camera_shift)

        # 4. Leftover high-confidence detections start new tracks.
        for j in un_high2:
            d = rest_high[j]
            t = Track(track_id=self._next_id, label=d.label, box=d.as_array(), score=d.score)
            t.history.append(t.bottom_center)
            self._next_id += 1
            self.tracks.append(t)

        self.tracks = [t for t in self.tracks if t.frames_since_seen <= self.max_lost]
        return [
            t for t in self.tracks if t.frames_since_seen == 0 and t.hits >= self.min_hits
        ]
