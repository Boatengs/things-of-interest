"""Tests of detector pre and post processing that need no model weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from things_of_interest.categories import group_of, plain_name
from things_of_interest.detectors import FastDetector, OpenVocabularyDetector, merge, prompt_spans
from things_of_interest.types import Detection


def test_plain_names_and_groups():
    assert plain_name("Motorbike") == "motorcycle"
    assert group_of("motorbike") == "vehicles"
    assert group_of("person") == "people"
    assert group_of("sheep") == "animals"
    assert group_of("building") == "structures"
    assert group_of("umbrella") == "objects"


def _logit(p):
    return np.log(p / (1 - p))


def test_fast_postprocess_maps_boxes_and_classes():
    det = FastDetector.__new__(FastDetector)
    det.labels = ["person", "bicycle", "car"]
    det.min_score = 0.3
    logits = np.full((1, 4, 3), _logit(0.01))
    logits[0, 0, 2] = _logit(0.9)   # query 0 is a car
    logits[0, 2, 0] = _logit(0.6)   # query 2 is a person
    boxes = np.array([[[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.1, 0.1], [0.25, 0.75, 0.1, 0.2], [0.9, 0.9, 0.1, 0.1]]])
    out = det.postprocess(logits, boxes, width=1000, height=500)
    assert [d.label for d in out] == ["car", "person"]
    assert np.allclose(out[0].box, (400, 150, 600, 350))
    assert np.isclose(out[0].score, 0.9)


def test_merge_keeps_one_box_per_object():
    fast = [Detection((0, 0, 100, 100), 0.9, "car")]
    ov = [Detection((2, 2, 101, 99), 0.5, "car"), Detection((300, 0, 500, 200), 0.6, "building")]
    out = merge(fast, ov)
    assert sorted(d.label for d in out) == ["building", "car"]


TOKENIZER = None
for p in Path.home().glob(".cache/huggingface/hub/models--onnx-community--grounding-dino-tiny-ONNX/snapshots/*/tokenizer.json"):
    TOKENIZER = p


@pytest.mark.skipif(TOKENIZER is None, reason="Grounding DINO tokenizer not downloaded")
def test_prompt_spans_cover_each_label():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER))
    prompt, spans = prompt_spans(["Building", "shopping cart", "goat"], tok)
    assert prompt["text"] == "building. shopping cart. goat."
    assert [s[2] for s in spans] == ["building", "shopping cart", "goat"]
    words = [tok.decode(prompt["ids"][a:b]) for a, b, _ in spans]
    assert words == ["building", "shopping cart", "goat"]


@pytest.mark.skipif(TOKENIZER is None, reason="Grounding DINO tokenizer not downloaded")
def test_open_vocab_postprocess_assigns_phrases():
    from tokenizers import Tokenizer

    det = OpenVocabularyDetector.__new__(OpenVocabularyDetector)
    det.tokenizer = Tokenizer.from_file(str(TOKENIZER))
    det.box_threshold, det.text_threshold = 0.35, 0.25
    det.set_labels(["building", "shopping cart"])
    n = det._n_tokens
    logits = np.full((1, 3, 256), _logit(0.01))
    (a1, b1, _), (a2, b2, _) = det.spans
    logits[0, 0, a1:b1] = _logit(0.8)   # query 0 matches "building"
    logits[0, 1, a2:b2] = _logit(0.5)   # query 1 matches "shopping cart"
    logits[0, 2, n + 5] = _logit(0.99)  # padding tokens must be ignored
    boxes = np.array([[[0.5, 0.5, 0.5, 0.5], [0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]])
    out = det.postprocess(logits, boxes, 800, 600)
    assert [d.label for d in out] == ["building", "shopping cart"]
