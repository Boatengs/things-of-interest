"""Tests of the counting engine on synthetic scenes with a known true count."""

from __future__ import annotations

import numpy as np
import cv2

from things_of_interest import (
    CameraMotion,
    CutDetector,
    Detection,
    InventoryCounter,
    LineCounter,
    ThingsOfInterest,
    Tracker,
    ZoneCounter,
)

from sim import SimObject, detections_for, frame_view, textured_background

# A horizontal counting line across the middle of a 640 x 480 view.
LINE = ((0.0, 240.0), (640.0, 240.0))


def run(objects, frames, engine=None, **kw):
    engine = engine or ThingsOfInterest(lines=[LineCounter(*LINE)], compensate_camera=False, detect_cuts=False)
    for f in range(frames):
        engine.process(None, detections_for(objects, f, **kw))
    return engine


def downward(label, x, first_frame=0, speed=6.0):
    # Starts above the line (view y about 100) and moves down through it.
    return SimObject(label, (300.0 + x, 300.0), (0.0, speed), first_frame=first_frame)


def test_each_object_counted_once_per_class():
    objects = [downward("car", 0), downward("car", 120, first_frame=5), downward("person", 260),
               downward("dog", 400, first_frame=8), downward("person", 500, first_frame=12)]
    engine = run(objects, 60)
    assert engine.lines[0].totals() == {"car": 2, "person": 2, "dog": 1}


def test_occlusion_gap_does_not_double_count():
    # Each object vanishes for 6 frames right as it reaches the line.
    objects = [downward("car", 0), downward("bus", 200)]
    miss = {0: set(range(20, 26)), 1: set(range(19, 25))}
    engine = run(objects, 60, miss=miss)
    assert engine.lines[0].totals() == {"car": 1, "bus": 1}
    # And the tracker never handed out a second ID to either object.
    assert engine.tracker._next_id == 3


def test_low_confidence_frames_keep_the_same_track():
    objects = [downward("truck", 0)]
    low = {0: set(range(15, 22))}
    engine = run(objects, 60, low=low)
    assert engine.lines[0].totals() == {"truck": 1}
    assert engine.tracker._next_id == 2


def test_crowded_neighbours_are_counted_separately():
    # Eight sheep side by side, 44 px apart with 40 px wide boxes.
    objects = [downward("sheep", 44.0 * i) for i in range(8)]
    engine = run(objects, 60)
    assert engine.lines[0].totals() == {"sheep": 8}


def test_classes_never_swap_ids():
    # A person and a bicycle overlapping almost completely.
    objects = [downward("person", 100), SimObject("bicycle", (402.0, 302.0), (0.0, 6.0))]
    engine = run(objects, 60)
    assert engine.lines[0].totals() == {"person": 1, "bicycle": 1}


def test_direction_is_recorded():
    objects = [downward("car", 0), SimObject("car", (500.0, 600.0), (0.0, -6.0))]
    engine = run(objects, 60)
    line = engine.lines[0]
    assert sum(line.counts["in"].values()) == 1
    assert sum(line.counts["out"].values()) == 1


def test_zone_counts_each_track_once():
    zone = ZoneCounter([(0, 200), (640, 200), (640, 300), (0, 300)], name="crosswalk")
    engine = ThingsOfInterest(zones=[zone], compensate_camera=False, detect_cuts=False)
    objects = [downward("person", 0), downward("person", 100), downward("dog", 300)]
    run(objects, 60, engine=engine)
    assert zone.totals() == {"person": 2, "dog": 1}


def test_camera_motion_is_measured():
    bg = textured_background(1)
    est = CameraMotion()
    est.update(frame_view(bg, (0.0, 0.0)))
    m = est.update(frame_view(bg, (12.0, -7.0)))
    assert abs(m[0, 2] - 12.0) < 0.75 and abs(m[1, 2] + 7.0) < 0.75


def _panning_scene(compensate: bool):
    bg = textured_background(2)
    line = LineCounter(*LINE)
    engine = ThingsOfInterest(lines=[line], compensate_camera=compensate, detect_cuts=False)
    objects = [downward("car", 0), downward("car", 150, first_frame=6), downward("person", 330, first_frame=10),
               # A parked car below the line. It never moves, so it must never be counted.
               SimObject("car", (860.0, 480.0), (0.0, 0.0))]
    # The camera tilts down 4 px per frame for 40 frames: the road, the parked
    # car and everything else slide up in the picture by 160 px.
    for f in range(70):
        offset = (0.0, -4.0 * min(f, 40))
        frame = frame_view(bg, offset)
        engine.process(frame, detections_for(objects, f, camera_offset=offset))
    return line


def test_counting_line_follows_a_panning_camera():
    assert _panning_scene(compensate=True).totals() == {"car": 2, "person": 1}


def test_without_compensation_the_parked_car_is_wrongly_counted():
    # The control case: with compensation off, the parked car slides across
    # the fixed line and is counted, which shows the compensation does the work.
    assert _panning_scene(compensate=False).totals() == {"car": 3, "person": 1}


def test_scene_cut_is_detected_and_ids_are_not_reused():
    bg_a, bg_b = textured_background(3), textured_background(4)
    line = LineCounter(*LINE)
    engine = ThingsOfInterest(lines=[line], compensate_camera=True, detect_cuts=True)
    view_a = [downward("car", 0), downward("car", 200)]
    view_b = [SimObject("bus", (330.0, 300.0), (0.0, 6.0), first_frame=30)]
    seen_ids = set()
    for f in range(30):
        r = engine.process(frame_view(bg_a, (0, 0)), detections_for(view_a, f))
        seen_ids |= {t.track_id for t in r.tracks}
    ids_before = set(seen_ids)
    for f in range(30, 80):
        r = engine.process(frame_view(bg_b, (0, 0)), detections_for(view_b, f))
        seen_ids |= {t.track_id for t in r.tracks}
    assert engine.cut_frames == [30]
    assert line.totals() == {"car": 2, "bus": 1}
    assert not (ids_before & ({t.track_id for t in engine.tracker.tracks}))


def test_cut_detector_ignores_ordinary_motion():
    bg = textured_background(5)
    cd = CutDetector()
    cuts = [cd.update(frame_view(bg, (0.0, -3.0 * f))) for f in range(30)]
    assert not any(cuts)


def test_inventory_counts_static_objects_through_misses_and_occlusion():
    rng = np.random.default_rng(0)
    buildings = [(30 + 120 * i, 50, 130 + 120 * i, 200) for i in range(5)]
    inv = InventoryCounter(labels={"building"}, window=30)
    for f in range(60):
        dets = []
        for i, b in enumerate(buildings):
            if rng.random() < 0.2:  # the detector misses a building 20% of the time
                continue
            if 20 <= f < 28 and i in (1, 2):  # a passing truck hides two buildings
                continue
            dets.append(Detection(b, 0.85, "building"))
        inv.update(dets)
    assert inv.totals() == {"building": 5}


def test_static_and_moving_classes_are_counted_separately():
    engine = ThingsOfInterest(lines=[LineCounter(*LINE)], static_labels={"building"},
                              compensate_camera=False, detect_cuts=False)
    objects = [downward("car", 0), downward("person", 200)]
    for f in range(60):
        dets = detections_for(objects, f) + [Detection((20, 20, 120, 150), 0.9, "building"),
                                              Detection((500, 20, 620, 160), 0.9, "building")]
        r = engine.process(None, dets)
    assert r.line_totals["line"] == {"car": 1, "person": 1}
    assert r.inventory == {"building": 2}
