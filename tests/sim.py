"""A small synthetic scene generator for testing the counting engine.

Objects move in straight lines in "world" coordinates over a textured
background. The camera can pan (shifting everything in the frame), the feed
can cut to a different view, and the detector can miss objects or report them
with low confidence. Because every object's true path is known, the true count
is known exactly, which is what the tests check against.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from things_of_interest import Detection


@dataclass
class SimObject:
    label: str
    start: tuple[float, float]  # world position of the box's top-left corner
    velocity: tuple[float, float]
    size: tuple[float, float] = (40.0, 40.0)
    first_frame: int = 0

    def box_at(self, frame: int, camera_offset: tuple[float, float]):
        if frame < self.first_frame:
            return None
        k = frame - self.first_frame
        x = self.start[0] + self.velocity[0] * k + camera_offset[0]
        y = self.start[1] + self.velocity[1] * k + camera_offset[1]
        return (x, y, x + self.size[0], y + self.size[1])


def textured_background(seed: int, width: int = 1400, height: int = 900) -> np.ndarray:
    """A random but feature-rich image, like a street scene has, for motion tracking."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(height // 8, width // 8, 3), dtype=np.uint8)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    for _ in range(250):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(8, 60))), c, -1)
    return img


def frame_view(background: np.ndarray, camera_offset: tuple[float, float], size=(640, 480)) -> np.ndarray:
    """What the camera sees: a window into the background, shifted by the pan."""
    w, h = size
    m = np.float32([[1, 0, camera_offset[0]], [0, 1, camera_offset[1]]])
    shifted = cv2.warpAffine(background, m, (background.shape[1], background.shape[0]))
    x0, y0 = 300, 200
    return shifted[y0 : y0 + h, x0 : x0 + w].copy()


def detections_for(
    objects: list[SimObject],
    frame: int,
    camera_offset=(0.0, 0.0),
    miss: dict[int, set[int]] | None = None,
    low: dict[int, set[int]] | None = None,
    view_origin=(300.0, 200.0),
) -> list[Detection]:
    """Detector output for one frame. miss/low map object index -> frames."""
    dets = []
    for i, o in enumerate(objects):
        box = o.box_at(frame, camera_offset)
        if box is None:
            continue
        if miss and frame in miss.get(i, set()):
            continue
        score = 0.3 if (low and frame in low.get(i, set())) else 0.9
        x1, y1, x2, y2 = box
        dets.append(Detection((x1 - view_origin[0], y1 - view_origin[1], x2 - view_origin[0], y2 - view_origin[1]), score, o.label))
    return dets
