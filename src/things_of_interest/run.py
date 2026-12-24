"""Run detection and counting on a video file, a stream URL or a folder of images.

Example:

    python -m things_of_interest.run street.mp4 --line 0,400,1280,400 \\
        --open-vocab "building,shopping cart" --static building --every 5

Prints the running counts per class and per group, and writes a JSON summary.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2

from .categories import group_of
from .counting import LineCounter, ZoneCounter
from .detectors import FastDetector, OpenVocabularyDetector, merge
from .pipeline import ThingsOfInterest


def frames(source: str):
    """Yields BGR frames from a video file, stream URL, webcam index or image folder."""
    p = Path(source)
    if p.is_dir():
        for f in sorted(x for x in p.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            img = cv2.imread(str(f))
            if img is not None:
                yield img
        return
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def _points(text: str) -> list[tuple[float, float]]:
    v = [float(x) for x in text.split(",")]
    return list(zip(v[0::2], v[1::2]))


def by_group(totals: dict[str, int]) -> dict[str, int]:
    g: Counter = Counter()
    for label, n in totals.items():
        g[group_of(label)] += n
    return dict(g)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--line", action="append", default=[], help="x1,y1,x2,y2 counting line (repeatable)")
    ap.add_argument("--zone", action="append", default=[], help="x1,y1,x2,y2,... polygon (repeatable)")
    ap.add_argument("--open-vocab", default="", help="comma separated classes for the open vocabulary detector")
    ap.add_argument("--static", default="", help="comma separated classes to count as stationary inventory")
    ap.add_argument("--every", type=int, default=5, help="run the open vocabulary detector every N frames")
    ap.add_argument("--min-score", type=float, default=0.45)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="counts.json")
    args = ap.parse_args(argv)

    lines = [LineCounter(*_points(l)[:2], name=f"line{i + 1}") for i, l in enumerate(args.line)]
    zones = [ZoneCounter(_points(z), name=f"zone{i + 1}") for i, z in enumerate(args.zone)]
    static = {s.strip().lower() for s in args.static.split(",") if s.strip()}
    engine = ThingsOfInterest(lines=lines, zones=zones, static_labels=static)
    fast = FastDetector(threads=args.threads or None, min_score=args.min_score)
    open_labels = [s.strip() for s in args.open_vocab.split(",") if s.strip()]
    ov = OpenVocabularyDetector(open_labels, threads=args.threads or None) if open_labels else None

    last_ov: list = []
    t0 = time.perf_counter()
    n = 0
    result = None
    for n, frame in enumerate(frames(args.source), start=1):
        dets = fast(frame)
        if ov is not None:
            if (n - 1) % args.every == 0:
                last_ov = ov(frame)
            dets = merge(dets, last_ov)
        result = engine.process(frame, dets)
        if args.max_frames and n >= args.max_frames:
            break
    elapsed = time.perf_counter() - t0

    summary = {
        "source": args.source,
        "frames": n,
        "seconds": round(elapsed, 2),
        "frames_per_second": round(n / elapsed, 2) if elapsed else None,
        "scene_cuts": engine.cut_frames,
        "lines": {k: {"by_class": v, "by_group": by_group(v)} for k, v in (result.line_totals if result else {}).items()},
        "zones": {k: {"by_class": v, "by_group": by_group(v)} for k, v in (result.zone_totals if result else {}).items()},
        "inventory": {"by_class": result.inventory, "by_group": by_group(result.inventory)} if result else {},
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
