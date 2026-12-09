"""Tests for the GLiNER zero-shot PII engine (tools/gliner_engine.py) and its
dispatch in run_page_text_redaction. The real GLiNER model is replaced with a
fake so no model download or GPU is needed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import tools.gliner_engine as gliner_engine
from tools.config import GLINER_PII_OPTION, LOCAL_PII_OPTION, PII_DETECTION_MODELS
from tools.gliner_engine import (
    analyze_text_gliner,
    gliner_labels_for_entities,
    set_gliner_custom_terms,
)


class FakeGLiNER:
    """Minimal stand-in for gliner.GLiNER: finds fixed phrases per label."""

    PHRASES = {
        "person name": "John Smith",
        "email address": "john@example.com",
    }

    def predict_entities(self, text, labels, threshold=0.5):
        results = []
        for label in labels:
            phrase = self.PHRASES.get(label)
            if not phrase:
                continue
            idx = text.find(phrase)
            if idx >= 0:
                results.append(
                    {
                        "start": idx,
                        "end": idx + len(phrase),
                        "text": phrase,
                        "label": label,
                        "score": 0.99,
                    }
                )
        return results


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(gliner_engine, "_model", FakeGLiNER())
    set_gliner_custom_terms([])
    yield
    set_gliner_custom_terms([])


def test_gliner_option_not_shown_by_default():
    # Opt-in flag: GLiNER should not appear unless SHOW_GLINER_PII_OPTIONS=True
    assert GLINER_PII_OPTION not in PII_DETECTION_MODELS
    assert LOCAL_PII_OPTION in PII_DETECTION_MODELS


def test_label_map_translation():
    labels = gliner_labels_for_entities(["PERSON", "EMAIL_ADDRESS", "CUSTOM_VLM_FACES"])
    assert "person name" in labels
    assert "email address" in labels
    # CUSTOM_VLM_* entities are handled by the VLM path, not text NER
    assert not any("custom_vlm" in label for label in labels)


def test_unknown_entity_passes_through_as_label():
    labels = gliner_labels_for_entities(["SOME_NEW_THING"])
    assert labels == ["some new thing"]


def test_custom_terms_registered_as_labels():
    set_gliner_custom_terms(["SecretProject", ""])
    labels = gliner_labels_for_entities(["PERSON"])
    assert "SecretProject" in labels
    assert "person name" in labels


def test_analyze_returns_recognizer_results_with_global_offsets():
    text = "Contact John Smith or john@example.com today."
    results = analyze_text_gliner(text, ["PERSON", "EMAIL_ADDRESS"])
    by_type = {r.entity_type: r for r in results}
    assert by_type["PERSON"].start == text.find("John Smith")
    assert by_type["PERSON"].end == text.find("John Smith") + len("John Smith")
    assert by_type["EMAIL_ADDRESS"].start == text.find("john@example.com")
    assert by_type["PERSON"].score == pytest.approx(0.99)
    assert text[by_type["PERSON"].start : by_type["PERSON"].end] == "John Smith"


def test_chunking_preserves_page_global_offsets(monkeypatch):
    monkeypatch.setattr(gliner_engine, "GLINER_MAX_WORDS_PER_CHUNK", 5)
    # "John Smith" sits in the second chunk (words 6-7 of 10)
    text = "one two three four five John Smith six seven eight"
    results = analyze_text_gliner(text, ["PERSON"])
    assert len(results) == 1
    assert text[results[0].start : results[0].end] == "John Smith"


def test_empty_text_and_no_labels():
    assert analyze_text_gliner("", ["PERSON"]) == []
    assert analyze_text_gliner("John Smith", []) == []


def test_run_page_text_redaction_dispatches_to_gliner_without_spacy():
    from tools.custom_image_analyser_engine import run_page_text_redaction

    line_text = "John Smith lives here"
    line = SimpleNamespace(text=line_text)
    chars = [
        {"text": ch, "bbox": [float(i), 0.0, float(i) + 1, 10.0]}
        for i, ch in enumerate(line_text)
    ]

    bounding_boxes, comprehend_units, llm_model, in_tok, out_tok = (
        run_page_text_redaction(
            language="en",
            chosen_redact_entities=["PERSON"],
            chosen_redact_comprehend_entities=[],
            line_level_text_results_list=[line],
            line_characters=[chars],
            allow_list=[],
            pii_identification_method=GLINER_PII_OPTION,
            nlp_analyser=None,  # GLiNER must work without a spaCy/Presidio analyser
            score_threshold=0.0,
        )
    )

    assert comprehend_units == 0
    assert bounding_boxes, "expected at least one redaction bounding box"
    box = bounding_boxes[0]
    # Bounding box should cover "John Smith" (chars 0-9 -> x 0..10)
    assert box["result"].entity_type == "PERSON"
    assert box["text"] == "John Smith"
    assert box["boundingBox"][0] == pytest.approx(0.0)
    assert box["boundingBox"][2] == pytest.approx(10.0)
