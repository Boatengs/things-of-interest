# Things of Interest

Things of Interest counts and tells apart anything visible in live public camera feeds: vehicles, pedestrians, cyclists, animals, objects and buildings. Each kind is counted separately, each moving object is counted once, and every published count comes with its measured error against hand counts.

No counting system is error free. Objects hide behind each other, cameras pan and switch views, and detectors miss things at night and in rain. This project is built around measuring those errors honestly and keeping them small, not around claiming they are zero.

## Status

| Part | State |
| --- | --- |
| Counting engine: tracking, line, zone and stationary object counts, camera motion compensation, scene cut detection | Built, automated tests passing on synthetic scenes with known true counts |
| Detectors: RT-DETR v2 for the 80 common COCO classes, and Grounding DINO tiny for anything named in a text prompt, both Apache 2.0 and run with ONNX Runtime on a CPU | Running. First measurement on 200 held out COCO photos: RT-DETR v2 counts objects at least 32 x 32 px with 17.4% absolute error (95% CI 14.1% to 21.1%) and a bias of −3.4%, at 467 ms per image on 2 CPU cores. See [docs/RESULTS_COCO.md](docs/RESULTS_COCO.md) |
| Video runner: video files, stream URLs and image folders, with counts per class and per group | Built |
| Public camera feeds, after checking each one's terms of use | Next |
| Hand counted test set across day, night, rain and snow | Next |
| Live dashboard | Later |

## How it works

1. **Detect.** A fast detector (RT-DETR v2) finds the 80 common classes on every frame, such as people, cars, buses, dogs and traffic lights. An open vocabulary detector (Grounding DINO tiny) finds anything named in words, such as "building" or "shopping cart", and can run on every few frames. Their results are merged so no object is counted twice. Each class belongs to a group (people, vehicles, animals, structures, street objects, other objects), so counts can be read per class or per group. The engine also accepts boxes from any other detector.
2. **Track.** A ByteTrack style tracker follows each object across frames under one ID. Confident detections are matched first; low confidence detections only keep existing tracks alive, so an object that is briefly blurred or half hidden keeps its ID. A track that goes unseen is held for a while and recovers its old ID if the object reappears where it was expected, so it is not counted twice. A track never changes class.
3. **Follow the camera.** Feature points matched between frames measure how the camera itself moved. The counting lines, zones and track predictions move with it, so a pan or tilt does not drag a line off the road it was drawn on.
4. **Notice cuts.** When the feed switches views, tracking starts fresh and old IDs are never reused.
5. **Count.** Three counters, because things behave differently:
   - **Lines** count each moving object once when it crosses, with its direction.
   - **Zones** count each moving object once when it enters an area.
   - **Inventory** counts stationary things, such as buildings or parked cars, by remembering each one's position and treating it as present when it is seen in at least 30% of recent frames.

## What the tests check

Each test builds a scene where the true count is known exactly:

- Five objects of three classes crossing a line give exactly 2 cars, 2 people and 1 dog.
- Objects that vanish for 6 frames at the line, or drop to low confidence for 7 frames, keep one ID and are counted once.
- Eight animals side by side, 4 pixels apart, are counted as eight.
- A person and a bicycle overlapping almost completely are counted as one of each.
- With the camera tilting 160 pixels, a parked car slides across a fixed line. With camera compensation on it is not counted; with it off it is wrongly counted. That control shows the compensation is doing the work.
- A scene cut is found at the exact frame, and no ID from the old view is reused.
- Five buildings with 20% of detections missed, an 8 frame occlusion and random one frame false alarms are counted as five in 200 of 200 random trials.

Run them with:

```sh
pip install -e ".[dev]"          # counting engine and tests
pip install -e ".[detect]"       # adds the two detectors
pytest
```

## Running it

```sh
pip install -e ".[detect]"
python -m things_of_interest.run street.mp4 --line 0,400,1280,400 \
    --open-vocab "building,shopping cart" --static building --every 5
```

This counts everything crossing the line by class and group, counts buildings as stationary inventory, runs the open vocabulary detector every 5 frames, and writes `counts.json`.

## Privacy

Things of Interest counts and classifies. It does not recognize faces, read license plates or follow any person across cameras. See [docs/PRIVACY.md](docs/PRIVACY.md).

## Validation

How accuracy will be measured, and the rules fixed before any results are seen, are in [docs/VALIDATION.md](docs/VALIDATION.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).

Copyright 2026 Sampson Boateng.
