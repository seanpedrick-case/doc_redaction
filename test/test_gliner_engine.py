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
        "first_name": "John Smith",
        "email": "john@example.com",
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


def test_gliner_option_wiring():
    # GLiNER appears in the method list exactly when SHOW_GLINER_PII_OPTIONS is on
    from tools import config

    assert (GLINER_PII_OPTION in PII_DETECTION_MODELS) == config.SHOW_GLINER_PII_OPTIONS
    assert LOCAL_PII_OPTION in PII_DETECTION_MODELS


def test_label_map_translation():
    labels = gliner_labels_for_entities(["PERSON", "EMAIL_ADDRESS", "CUSTOM_VLM_FACES"])
    # Presidio-style aliases map to the nemotron-pii training labels (snake_case)
    assert "first_name" in labels
    assert "last_name" in labels
    assert "email" in labels
    # CUSTOM_VLM_* entities are handled by the VLM path, not text NER
    assert not any("custom_vlm" in label for label in labels)


def test_comprehend_style_entity_names():
    # The GLiNER entity list is based on the AWS Comprehend entity list
    labels = gliner_labels_for_entities(
        ["NAME", "EMAIL", "PHONE", "UK_NATIONAL_INSURANCE_NUMBER"]
    )
    assert "first_name" in labels
    assert "last_name" in labels
    assert "email" in labels
    assert "phone_number" in labels
    assert "national_id" in labels


def test_unknown_entity_passes_through_as_label():
    labels = gliner_labels_for_entities(["SOME_NEW_THING"])
    assert labels == ["some new thing"]


def test_custom_terms_registered_as_labels():
    set_gliner_custom_terms(["SecretProject", ""])
    labels = gliner_labels_for_entities(["PERSON"])
    assert "SecretProject" in labels
    assert "first_name" in labels


def test_analyze_returns_recognizer_results_with_global_offsets():
    text = "Contact John Smith or john@example.com today."
    results = analyze_text_gliner(text, ["PERSON", "EMAIL_ADDRESS"])
    by_type = {r.entity_type: r for r in results}
    # labels reverse-map to the canonical (Comprehend-style) entity names
    assert by_type["NAME"].start == text.find("John Smith")
    assert by_type["NAME"].end == text.find("John Smith") + len("John Smith")
    assert by_type["EMAIL"].start == text.find("john@example.com")
    assert by_type["NAME"].score == pytest.approx(0.99)
    assert text[by_type["NAME"].start : by_type["NAME"].end] == "John Smith"


def test_chunking_preserves_page_global_offsets(monkeypatch):
    monkeypatch.setattr(gliner_engine, "GLINER_MAX_WORDS_PER_CHUNK", 5)
    # "John Smith" sits in the second chunk (words 6-7 of 10)
    text = "one two three four five John Smith six seven eight"
    results = analyze_text_gliner(text, ["PERSON"])
    assert len(results) == 1
    assert text[results[0].start : results[0].end] == "John Smith"


class FakeGLiNERWithInference(FakeGLiNER):
    """Newer gliner API: model.inference(texts, labels, ...) instead of the
    deprecated batch_predict_entities."""

    def __init__(self):
        self.batch_predict_entities = None  # deprecated path must not be used
        del self.batch_predict_entities

    def inference(self, texts, labels, threshold=0.5, batch_size=8):
        assert not hasattr(self, "batch_predict_entities")
        return [self.predict_entities(t, labels, threshold=threshold) for t in texts]


def test_inference_api_preferred_over_deprecated_batch(monkeypatch):
    monkeypatch.setattr(gliner_engine, "_model", FakeGLiNERWithInference())
    monkeypatch.setattr(gliner_engine, "GLINER_MAX_WORDS_PER_CHUNK", 5)
    text = "one two three four five John Smith six seven eight"
    import warnings

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        results = analyze_text_gliner(text, ["PERSON"])
    assert not any("batch_predict_entities" in str(w.message) for w in record)
    assert len(results) == 1
    assert text[results[0].start : results[0].end] == "John Smith"


def test_empty_text_and_no_labels():
    assert analyze_text_gliner("", ["PERSON"]) == []
    assert analyze_text_gliner("John Smith", []) == []


def test_split_entities_routes_deterministic_to_spacy():
    from tools.gliner_engine import split_entities_for_gliner

    gliner_entities, deterministic = split_entities_for_gliner(
        [
            "PERSON",
            "TITLES",
            "STREETNAME",
            "UKPOSTCODE",
            "CUSTOM",
            "CUSTOM_FUZZY",
            "EMAIL_ADDRESS",
        ]
    )
    assert deterministic == [
        "TITLES",
        "STREETNAME",
        "UKPOSTCODE",
        "CUSTOM",
        "CUSTOM_FUZZY",
    ]
    assert gliner_entities == ["PERSON", "EMAIL_ADDRESS"]


class FakeNlpAnalyser:
    """Stand-in for the Presidio AnalyzerEngine: regex-style hit for TITLES."""

    def __init__(self):
        self.seen_entities = None

        class _Registry:
            def get_supported_entities(self, languages=None):
                return ["TITLES", "STREETNAME", "UKPOSTCODE", "PERSON"]

        self.registry = _Registry()

    def analyze(self, text, language, entities=None, **kwargs):
        self.seen_entities = entities
        from presidio_analyzer import RecognizerResult

        results = []
        if entities and "TITLES" in entities:
            idx = text.find("Mr")
            if idx >= 0:
                results.append(
                    RecognizerResult(
                        entity_type="TITLES", start=idx, end=idx + 2, score=1.0
                    )
                )
        return results


def test_gliner_hybrid_runs_deterministic_entities_via_spacy():
    from tools.custom_image_analyser_engine import run_page_text_redaction

    line_text = "Mr John Smith lives here"
    line = SimpleNamespace(text=line_text)
    chars = [
        {"text": ch, "bbox": [float(i), 0.0, float(i) + 1, 10.0]}
        for i, ch in enumerate(line_text)
    ]
    fake_nlp = FakeNlpAnalyser()

    bounding_boxes, _, _, _, _ = run_page_text_redaction(
        language="en",
        chosen_redact_entities=["TITLES", "PERSON"],
        chosen_redact_comprehend_entities=[],
        line_level_text_results_list=[line],
        line_characters=[chars],
        page_analyser_results=[],
        page_analysed_bounding_boxes=[],
        allow_list=[],
        pii_identification_method=GLINER_PII_OPTION,
        nlp_analyser=fake_nlp,
        score_threshold=0.0,
    )

    # TITLES went through the spaCy analyser, not GLiNER
    assert fake_nlp.seen_entities == ["TITLES"]
    texts = {b["text"] for b in bounding_boxes}
    entity_types = {b["result"].entity_type for b in bounding_boxes}
    # "Mr" detected via deterministic spaCy rules, "John Smith" via GLiNER
    assert "Mr" in texts
    assert "TITLES" in entity_types
    assert any("NAME" in t for t in entity_types)


def test_gliner_falls_back_to_gliner_labels_when_no_spacy():
    from tools.custom_image_analyser_engine import run_page_text_redaction

    line_text = "John Smith lives here"
    line = SimpleNamespace(text=line_text)
    chars = [
        {"text": ch, "bbox": [float(i), 0.0, float(i) + 1, 10.0]}
        for i, ch in enumerate(line_text)
    ]

    bounding_boxes, _, _, _, _ = run_page_text_redaction(
        language="en",
        chosen_redact_entities=["PERSON"],
        chosen_redact_comprehend_entities=[],
        line_level_text_results_list=[line],
        line_characters=[chars],
        page_analyser_results=[],
        page_analysed_bounding_boxes=[],
        allow_list=[],
        pii_identification_method=GLINER_PII_OPTION,
        nlp_analyser=None,  # no spaCy: deterministic entities would fall back to GLiNER labels
        score_threshold=0.0,
    )
    assert {b["result"].entity_type for b in bounding_boxes} == {"NAME"}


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
    assert box["result"].entity_type == "NAME"
    assert box["text"] == "John Smith"
    assert box["boundingBox"][0] == pytest.approx(0.0)
    assert box["boundingBox"][2] == pytest.approx(10.0)
