"""Detectors that turn a frame into Detection objects.

Two detectors, both Apache 2.0 and both run with ONNX Runtime on an ordinary
CPU, with no PyTorch:

FastDetector: RT-DETR v2 (ResNet-18 backbone) trained on the 80 COCO classes,
    which cover people, vehicles, common animals and street objects. Fast
    enough to run on every frame.
OpenVocabularyDetector: Grounding DINO tiny. Finds anything named in a text
    prompt, such as "building. shopping cart. goat.", so classes outside COCO
    can be counted. Slower, so it can run on every Nth frame.

Both take a BGR frame (as OpenCV reads it) and return detections in that
frame's pixel coordinates.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .categories import plain_name
from .types import Detection

RTDETR_REPO = "onnx-community/rtdetr_v2_r18vd-ONNX"
RTDETR_REVISION = "936f90b6a4"
GDINO_REPO = "onnx-community/grounding-dino-tiny-ONNX"
GDINO_REVISION = "ff690b0a80"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _download(repo: str, revision: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, revision=revision))


def _session(model_path: Path, threads: int | None):
    import onnxruntime as ort

    # ONNX Runtime can send usage telemetry to Microsoft. Turn it off: this
    # project processes public camera frames and sends nothing anywhere.
    if hasattr(ort, "disable_telemetry_events"):
        ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


def _to_rgb_float(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a BGR uint8 frame to (width, height) and scale it to [0, 1] RGB."""
    resized = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def _cxcywh_to_xyxy(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    out = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    out[:, [0, 2]] *= width
    out[:, [1, 3]] *= height
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, height)
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class FastDetector:
    """RT-DETR v2 on the 80 COCO classes."""

    def __init__(self, model_dir: Path | None = None, threads: int | None = None, min_score: float = 0.3,
                 file: str = "onnx/model.onnx") -> None:
        if model_dir is None:
            model_path = _download(RTDETR_REPO, RTDETR_REVISION, file)
            config_path = _download(RTDETR_REPO, RTDETR_REVISION, "config.json")
        else:
            model_path, config_path = Path(model_dir) / file, Path(model_dir) / "config.json"
        config = json.loads(Path(config_path).read_text())
        self.labels = [plain_name(config["id2label"][str(i)]) for i in range(len(config["id2label"]))]
        self.session = _session(model_path, threads)
        self.input_name = self.session.get_inputs()[0].name
        self.min_score = min_score
        self.size = (640, 640)

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        # The model's processor rescales to [0, 1] and does not normalize.
        return _to_rgb_float(frame, self.size).transpose(2, 0, 1)[None]

    def postprocess(self, logits: np.ndarray, boxes: np.ndarray, width: int, height: int) -> list[Detection]:
        scores = _sigmoid(logits[0])  # (queries, classes)
        q = scores.shape[0]
        flat = scores.reshape(-1)
        top = np.argsort(-flat)[:q]
        keep = top[flat[top] >= self.min_score]
        query_idx, class_idx = np.divmod(keep, scores.shape[1])
        xyxy = _cxcywh_to_xyxy(boxes[0][query_idx], width, height)
        return [
            Detection(tuple(float(v) for v in xyxy[i]), float(flat[keep[i]]), self.labels[class_idx[i]])
            for i in range(len(keep))
        ]

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        outputs = self.session.run(None, {self.input_name: self.preprocess(frame)})
        named = dict(zip([o.name for o in self.session.get_outputs()], outputs))
        return self.postprocess(named["logits"], named["pred_boxes"], w, h)


def prompt_spans(prompt_labels: Sequence[str], tokenizer) -> tuple[dict, list[tuple[int, int, str]]]:
    """Builds Grounding DINO's text prompt and finds which tokens belong to which label.

    Returns the tokenizer's encoding and a list of (first token, last token + 1,
    label) for every label in the prompt.
    """
    labels = [plain_name(l) for l in prompt_labels]
    text = ". ".join(labels) + "."
    enc = tokenizer.encode(text)
    spans = []
    char_start = 0
    for label in labels:
        char_end = char_start + len(label)
        toks = [i for i, (a, b) in enumerate(enc.offsets) if b > a and a >= char_start and b <= char_end]
        if toks:
            spans.append((toks[0], toks[-1] + 1, label))
        char_start = char_end + 2  # skip ". "
    return {"text": text, "ids": enc.ids, "attention": enc.attention_mask, "types": enc.type_ids}, spans


class OpenVocabularyDetector:
    """Grounding DINO tiny: detects whatever the prompt names."""

    def __init__(self, labels: Sequence[str], model_dir: Path | None = None, threads: int | None = None,
                 box_threshold: float = 0.35, text_threshold: float = 0.25, file: str = "onnx/model.onnx") -> None:
        from tokenizers import Tokenizer

        if model_dir is None:
            model_path = _download(GDINO_REPO, GDINO_REVISION, file)
            tok_path = _download(GDINO_REPO, GDINO_REVISION, "tokenizer.json")
        else:
            model_path, tok_path = Path(model_dir) / file, Path(model_dir) / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.session = _session(model_path, threads)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.size = (800, 800)
        self.set_labels(labels)

    def set_labels(self, labels: Sequence[str]) -> None:
        self.prompt, self.spans = prompt_spans(labels, self.tokenizer)
        n = len(self.prompt["ids"])
        self._text_inputs = {
            "input_ids": np.array([self.prompt["ids"]], dtype=np.int64),
            "attention_mask": np.array([self.prompt["attention"]], dtype=np.int64),
            "token_type_ids": np.array([self.prompt["types"]], dtype=np.int64),
        }
        self._n_tokens = n

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        x = (_to_rgb_float(frame, self.size) - IMAGENET_MEAN) / IMAGENET_STD
        return x.transpose(2, 0, 1)[None].astype(np.float32)

    def postprocess(self, logits: np.ndarray, boxes: np.ndarray, width: int, height: int) -> list[Detection]:
        probs = _sigmoid(logits[0][:, : self._n_tokens])  # (queries, tokens)
        best = probs.max(axis=1)
        keep = np.where(best >= self.box_threshold)[0]
        xyxy = _cxcywh_to_xyxy(boxes[0][keep], width, height)
        out = []
        for row, q in enumerate(keep):
            # The label is the prompt phrase whose tokens this box matches best.
            span_scores = [probs[q, a:b].max() for a, b, _ in self.spans]
            k = int(np.argmax(span_scores))
            if span_scores[k] < self.text_threshold:
                continue
            out.append(Detection(tuple(float(v) for v in xyxy[row]), float(best[q]), self.spans[k][2]))
        return out

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        pixels = self.preprocess(frame)
        feeds = dict(self._text_inputs)
        feeds["pixel_values"] = pixels
        names = {i.name for i in self.session.get_inputs()}
        if "pixel_mask" in names:
            feeds["pixel_mask"] = np.ones((1, pixels.shape[2], pixels.shape[3]), dtype=np.int64)
        feeds = {k: v for k, v in feeds.items() if k in names}
        outputs = self.session.run(None, feeds)
        named = dict(zip([o.name for o in self.session.get_outputs()], outputs))
        return self.postprocess(named["logits"], named["pred_boxes"], w, h)


def merge(fast: Sequence[Detection], open_vocab: Sequence[Detection], iou: float = 0.6) -> list[Detection]:
    """Combines both detectors' output without counting one object twice.

    Where an open vocabulary box overlaps a fast detector box of the same class,
    the fast detector's box is kept; open vocabulary boxes of other classes are
    added as they are.
    """
    from .tracker import iou_matrix

    out = list(fast)
    if not open_vocab:
        return out
    if not fast:
        return list(open_vocab)
    m = iou_matrix(np.stack([d.as_array() for d in open_vocab]), np.stack([d.as_array() for d in fast]))
    for i, d in enumerate(open_vocab):
        same = [j for j, f in enumerate(fast) if f.label == d.label and m[i, j] >= iou]
        if not same:
            out.append(d)
    return out
