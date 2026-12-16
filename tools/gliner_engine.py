"""
GLiNER zero-shot NER engine for PII detection.

Alternative to the Local (Presidio/spaCy) and AWS Comprehend PII methods.
GLiNER takes entity labels at inference time, so the repo's FULL_ENTITY_LIST
names are translated via GLINER_LABEL_MAP (see tools/config.py) and custom
deny-list terms are passed through as their own labels. GLINER_LABEL_MAP uses
the exact snake_case labels from the nvidia/nemotron-pii training dataset.

Results are returned as presidio_analyzer RecognizerResult objects so the
existing map_back_entity_results pipeline works unchanged.

Requires the optional dependency extra: pip install ".[gliner]"
Model weights are downloaded from Hugging Face on first use (GLINER_MODEL_NAME,
e.g. "urchade/gliner_multi-v2.1" or "nvidia/gliner-PII").
"""

import json
import re
import threading
from typing import Dict, List, Optional, Tuple

from presidio_analyzer import RecognizerResult

from tools.config import (
    GLINER_BATCH_SIZE,
    GLINER_DETERMINISTIC_ENTITIES,
    GLINER_DEVICE,
    GLINER_LABEL_MAP,
    GLINER_MAX_WORDS_PER_CHUNK,
    GLINER_MODEL_NAME,
    GLINER_SCORE_THRESHOLD,
)

_model = None
_model_lock = threading.Lock()

# Custom deny-list terms, registered the same way the Local engine mutates the
# Presidio registry (see tools/file_redaction.py). Passed to GLiNER as labels.
_custom_terms: List[str] = []
_custom_terms_lock = threading.Lock()


def set_gliner_custom_terms(terms: Optional[List[str]]) -> None:
    """Register custom deny-list terms to be used as extra GLiNER labels."""
    with _custom_terms_lock:
        _custom_terms.clear()
        if terms:
            _custom_terms.extend(str(t) for t in terms if t and str(t).strip())


def get_gliner_label_map() -> Dict[str, List[str]]:
    """Parse GLINER_LABEL_MAP (JSON object of repo entity name -> GLiNER labels)."""
    try:
        parsed = json.loads(GLINER_LABEL_MAP)
        if isinstance(parsed, dict):
            return {
                str(k): [str(v) for v in (vals if isinstance(vals, list) else [vals])]
                for k, vals in parsed.items()
            }
    except (json.JSONDecodeError, TypeError):
        pass
    return {}


def _reverse_label_map() -> Dict[str, str]:
    reverse: Dict[str, str] = {}
    for entity, labels in get_gliner_label_map().items():
        for label in labels:
            reverse.setdefault(label, entity)
    return reverse


def gliner_labels_for_entities(entities: Optional[List[str]]) -> List[str]:
    """Translate repo entity names to GLiNER labels, preserving order, no duplicates.

    Unknown entity names are passed through lowercased (GLiNER is zero-shot, so
    custom labels work out of the box). Registered custom terms are added as labels.
    """
    label_map = get_gliner_label_map()
    labels: List[str] = []
    seen = set()

    def _add(label: str):
        key = label.strip().lower()
        if key and key not in seen:
            seen.add(key)
            labels.append(label.strip())

    for entity in entities or []:
        entity = str(entity)
        if entity in label_map:
            for label in label_map[entity]:
                _add(label)
        elif entity.startswith("CUSTOM_VLM_"):
            continue  # handled by the VLM path, not text NER
        else:
            _add(entity.replace("_", " ").lower())

    with _custom_terms_lock:
        for term in _custom_terms:
            _add(term)

    return labels


def split_entities_for_gliner(
    entities: Optional[List[str]],
) -> Tuple[List[str], List[str]]:
    """Split chosen entities into (gliner_entities, deterministic_entities).

    Deterministic entities (GLINER_DETERMINISTIC_ENTITIES: regex/rule-based
    recognizers such as TITLES, STREETNAME, UKPOSTCODE, and the word-list /
    fuzzy CUSTOM, CUSTOM_FUZZY) are routed to the spaCy/Presidio analyser even
    when the GLiNER method is selected, because they are pattern rules rather
    than learned NER tags.
    """
    deterministic = {str(e) for e in (GLINER_DETERMINISTIC_ENTITIES or [])}
    gliner_entities = []
    deterministic_entities = []
    for entity in entities or []:
        if str(entity) in deterministic:
            deterministic_entities.append(str(entity))
        else:
            gliner_entities.append(str(entity))
    return gliner_entities, deterministic_entities


def _get_gliner_model():
    """Lazily load and cache the GLiNER model (thread-safe singleton)."""
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        try:
            from gliner import GLiNER
        except ImportError as e:
            raise ImportError(
                "The GLiNER PII method requires the optional 'gliner' package. "
                'Install it with: pip install ".[gliner]"'
            ) from e

        device = GLINER_DEVICE
        if device == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    print(
                        "GLINER_DEVICE=cuda but CUDA is not available; falling back to CPU"
                    )
                    device = "cpu"
            except ImportError:
                device = "cpu"

        print(f"Loading GLiNER model '{GLINER_MODEL_NAME}' on {device} ...")
        model = GLiNER.from_pretrained(GLINER_MODEL_NAME)
        try:
            model.to(device)
        except Exception as e:
            print(
                f"Could not move GLiNER model to {device} ({e}); using default device"
            )
        _model = model
        return _model


def _chunk_text(text: str, max_words: int) -> List[Tuple[int, str]]:
    """Split text into chunks of at most max_words words, keeping char offsets.

    Returns a list of (char_offset, chunk_text) so entity offsets can be mapped
    back to page-global positions.
    """
    if max_words <= 0:
        max_words = GLINER_MAX_WORDS_PER_CHUNK
    words = list(re.finditer(r"\S+", text))
    if not words:
        return []
    chunks: List[Tuple[int, str]] = []
    start_idx = 0
    while start_idx < len(words):
        end_idx = min(start_idx + max_words, len(words))
        chunk_start = words[start_idx].start()
        chunk_end = words[end_idx - 1].end()
        chunks.append((chunk_start, text[chunk_start:chunk_end]))
        start_idx = end_idx
    return chunks


def analyze_text_gliner(
    text: str,
    entities: Optional[List[str]] = None,
    score_threshold: Optional[float] = None,
    language: Optional[str] = None,
) -> List[RecognizerResult]:
    """Run GLiNER over text and return Presidio-style RecognizerResults.

    Args:
        text: Page (or cell) text to analyse.
        entities: Repo entity names (FULL_ENTITY_LIST) to detect.
        score_threshold: Minimum confidence; defaults to GLINER_SCORE_THRESHOLD.
        language: Unused by GLiNER itself (kept for interface parity); the
            multilingual models handle language detection implicitly.

    Returns:
        List of RecognizerResult(entity_type, start, end, score) with
        page-global char offsets.
    """
    labels = gliner_labels_for_entities(entities)
    if not text or not text.strip() or not labels:
        return []

    threshold = GLINER_SCORE_THRESHOLD if score_threshold is None else score_threshold
    model = _get_gliner_model()
    reverse = _reverse_label_map()

    results: List[RecognizerResult] = []
    chunks = _chunk_text(text, GLINER_MAX_WORDS_PER_CHUNK)

    def _collect(chunk_offset: int, chunk_entities) -> None:
        for ent in chunk_entities:
            start = int(ent["start"]) + chunk_offset
            end = int(ent["end"]) + chunk_offset
            label = str(ent.get("label", ""))
            entity_type = reverse.get(label, label.upper().replace(" ", "_"))
            with _custom_terms_lock:
                if label in _custom_terms:
                    entity_type = "CUSTOM"
            results.append(
                RecognizerResult(
                    entity_type=entity_type,
                    start=start,
                    end=end,
                    score=float(ent.get("score", 0.0)),
                )
            )

    # Prefer batched inference over chunks. Newer gliner releases expose
    # model.inference(texts, labels, ...); older ones only have the deprecated
    # batch_predict_entities or per-text predict_entities.
    chunk_texts = [c for _, c in chunks]
    if len(chunks) > 1 and hasattr(model, "inference"):
        try:
            batched = model.inference(
                chunk_texts, labels, threshold=threshold, batch_size=GLINER_BATCH_SIZE
            )
        except TypeError:
            # Some versions don't accept batch_size
            batched = model.inference(chunk_texts, labels, threshold=threshold)
        for (chunk_offset, _), chunk_entities in zip(chunks, batched):
            _collect(chunk_offset, chunk_entities)
        return results

    if len(chunks) > 1 and hasattr(model, "batch_predict_entities"):
        try:
            batched = model.batch_predict_entities(
                chunk_texts, labels, threshold=threshold, batch_size=GLINER_BATCH_SIZE
            )
            for (chunk_offset, _), chunk_entities in zip(chunks, batched):
                _collect(chunk_offset, chunk_entities)
            return results
        except TypeError:
            # Older gliner versions: fall back to per-chunk predict_entities
            pass

    for chunk_offset, chunk_text in chunks:
        entities_found = model.predict_entities(chunk_text, labels, threshold=threshold)
        _collect(chunk_offset, entities_found)

    return results
