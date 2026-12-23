"""Camera motion compensation and scene cut detection.

Public cameras pan, tilt, zoom and switch views. Two things go wrong when they
do: a fixed counting line drifts off the road or doorway it was drawn on, and
tracks from the old view get matched to unrelated objects in the new one. The
CameraMotion estimator measures how the whole picture moved between frames so
the counting line and track predictions can move with it. The CutDetector
notices when the view changes completely so tracking can start fresh.
"""

from __future__ import annotations

import cv2
import numpy as np


class CameraMotion:
    """Estimates the frame-to-frame motion of the camera itself.

    Uses ORB feature points matched between consecutive frames and a RANSAC
    fit of a similarity transform (shift, rotation, uniform scale), so moving
    objects in the scene are treated as outliers and ignored.
    """

    def __init__(self, work_width: int = 640, max_features: int = 1500) -> None:
        self.work_width = work_width
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._prev_kp = None
        self._prev_des = None
        self._scale = 1.0

    def reset(self) -> None:
        self._prev_kp = None
        self._prev_des = None

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        self._scale = min(1.0, self.work_width / w)
        if self._scale < 1.0:
            gray = cv2.resize(gray, (int(w * self._scale), int(h * self._scale)), interpolation=cv2.INTER_AREA)
        return gray

    def update(self, frame: np.ndarray) -> np.ndarray:
        """Returns a 2x3 matrix mapping the previous frame's pixels to this one's.

        Returns the identity when there is no previous frame or too few points.
        """
        gray = self._prepare(frame)
        kp, des = self.orb.detectAndCompute(gray, None)
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        prev_kp, prev_des = self._prev_kp, self._prev_des
        self._prev_kp, self._prev_des = kp, des
        if prev_des is None or des is None or len(kp) < 10 or len(prev_kp) < 10:
            return identity
        matches = self.matcher.match(prev_des, des)
        if len(matches) < 10:
            return identity
        src = np.float32([prev_kp[m.queryIdx].pt for m in matches])
        dst = np.float32([kp[m.trainIdx].pt for m in matches])
        m, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=2000
        )
        if m is None or inliers is None or inliers.sum() < 10:
            return identity
        # Bring the shift back to full-resolution pixels.
        m = m.astype(float)
        m[:, 2] /= self._scale
        return m


def apply_affine(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Moves an (N, 2) array of points by a 2x3 affine matrix."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return pts @ m[:, :2].T + m[:, 2]


class CutDetector:
    """Flags a scene cut when consecutive frames stop looking alike.

    Compares hue-saturation histograms of consecutive frames. A correlation
    below threshold means the camera switched views or the feed jumped.
    """

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._prev_hist = None

    def reset(self) -> None:
        self._prev_hist = None

    @staticmethod
    def _hist(frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        if small.ndim == 2:
            hist = cv2.calcHist([small], [0], None, [64], [0, 256])
        else:
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        return cv2.normalize(hist, hist).flatten()

    def update(self, frame: np.ndarray) -> bool:
        hist = self._hist(frame)
        prev, self._prev_hist = self._prev_hist, hist
        if prev is None:
            return False
        similarity = cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL)
        return similarity < self.threshold
