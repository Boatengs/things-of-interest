# First measurement: per-class count error on COCO

December 24, 2026. This is a check of the two detectors on still photos with hand labeled objects. It is not yet the validation described in [VALIDATION.md](VALIDATION.md), which uses public camera footage, tracking across frames and conditions such as night and rain.

## Setup

- **Images:** 400 images from the COCO 2017 validation set (first shard of the Hugging Face copy `detection-datasets/coco`) that contain at least one of eight classes: person, bicycle, car, motorcycle, bus, truck, traffic light, dog. Chosen at random with seed 20261224. COCO validation images were not used to train either detector.
- **Split:** 200 images to choose RT-DETR's confidence threshold (chosen value: 0.55), and 200 held out. Every number below comes from the held out images.
- **Measure:** for each image and class, the detector's count minus the hand count. "Absolute error" is the sum of those differences, ignoring sign, as a share of all hand counted objects. "Bias" is the signed total: negative means the detector counts too few. Intervals are 95% bootstrap intervals over images.
- **Sizes:** reported for all objects, and for objects at least 32 by 32 pixels. COCO labels many tiny, distant people and cars that a traffic camera's counting line would not need.
- **Hardware:** 2 CPU cores, no GPU. Median time per image: RT-DETR v2 467 ms, Grounding DINO tiny 5,874 ms.

Full table: [results/coco_count_error.csv](../results/coco_count_error.csv). Code: [scripts/eval_coco_counts.py](../scripts/eval_coco_counts.py).

## Results

### RT-DETR v2, 200 held out images

| Objects | Hand counted | Counted | Bias | Absolute error (95% CI) | Images counted exactly |
| --- | --- | --- | --- | --- | --- |
| All sizes | 977 | 827 | −15.4% | 27.2% (22.7% to 32.3%) | 53.8% |
| At least 32 x 32 px | 671 | 648 | −3.4% | 17.4% (14.1% to 21.1%) | 66.5% |

By class, objects at least 32 x 32 px:

| Class | Hand counted | Counted | Absolute error (95% CI) |
| --- | --- | --- | --- |
| person | 537 | 529 | 14.2% (10.6% to 17.9%) |
| car | 40 | 42 | 35.0% (16.7% to 59.1%) |
| bus | 30 | 27 | 23.3% (8.3% to 44.5%) |
| motorcycle | 17 | 15 | 11.8% (0.0% to 30.0%) |
| truck | 15 | 8 | 73.3% (42.9% to 108.3%) |
| dog | 12 | 10 | 16.7% (0.0% to 37.5%) |
| traffic light | 11 | 7 | 36.4% (12.5% to 100.0%) |
| bicycle | 9 | 10 | 11.1% (0.0% to 28.6%) |

Classes other than person have few objects here, so their intervals are wide.

### Grounding DINO tiny compared with RT-DETR v2, same 60 held out images

| Objects | Detector | Absolute error (95% CI) | Images counted exactly |
| --- | --- | --- | --- |
| All sizes | Grounding DINO tiny | 57.8% (42.0% to 70.9%) | 41.0% |
| All sizes | RT-DETR v2 | 26.9% (20.8% to 33.3%) | 54.4% |
| At least 32 x 32 px | Grounding DINO tiny | 43.7% (25.0% to 62.1%) | 48.5% |
| At least 32 x 32 px | RT-DETR v2 | 19.6% (13.6% to 26.3%) | 66.2% |

## What this shows

- RT-DETR v2 is the right detector for the classes it knows: on objects a counting line would need, it is within 3.4% of the true total, with a 17.4% absolute error per image and class.
- Most of its error on all sizes comes from missing small, distant objects.
- Trucks are its weakest class, mostly undercounted. Some are probably labeled as cars, which a combined "vehicles" count would absorb; fine tuning on camera footage is the direct fix.
- Grounding DINO tiny is about twice as error prone and 12 times slower. It stays in the system only for classes RT-DETR does not know, and those counts will be reported with their own, larger error.

## Limits

- Still photos, one frame each. Tracking across video frames should recover some misses; that is measured in the camera validation.
- COCO photos are not traffic camera footage: angles, distances and image quality differ.
- The thresholds were chosen on COCO and will be chosen again on camera footage.
