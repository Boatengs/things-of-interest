"""Plain class names and the broad groups that counts are reported under.

Detectors use their own spellings ("motorbike", "aeroplane"). Counts use one
plain name per class, and each class belongs to one group, so a dashboard can
show "vehicles: 41 (cars 33, buses 2, trucks 6)" as well as each class alone.
"""

from __future__ import annotations

RENAME = {
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
    "sofa": "couch",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
    "tvmonitor": "tv",
}

GROUPS: dict[str, set[str]] = {
    "people": {"person", "pedestrian", "cyclist"},
    "vehicles": {
        "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "van", "scooter", "taxi",
    },
    "animals": {
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "goat", "pig", "chicken", "duck",
    },
    "structures": {"building", "house", "bridge", "tower", "shop", "bus stop", "tent"},
    "street objects": {
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "traffic cone", "trash can", "street light",
    },
}

_GROUP_OF = {label: group for group, labels in GROUPS.items() for label in labels}


def plain_name(label: str) -> str:
    label = label.strip().lower()
    return RENAME.get(label, label)


def group_of(label: str) -> str:
    """The broad group a class belongs to; anything not listed is an "object"."""
    return _GROUP_OF.get(plain_name(label), "objects")
