#!/usr/bin/env python3
"""Compare gold vs run word-level OCR CSVs (token precision / recall / F1).

Example::

    python app_evals/compare_ocr_words_csvs.py \\
        gold/example/ocr_results_with_words.csv \\
        runs/run_xxx/ocr_results_with_words.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_SAMPLE_CAP = 20


def normalize_word_text(raw: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text.casefold()


@dataclass(frozen=True)
class WordRow:
    page: int
    text_norm: str
    text_raw: str
    x0: float | None = None
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    source_index: int = -1

    @property
    def has_bbox(self) -> bool:
        return None not in (self.x0, self.y0, self.x1, self.y1)


def _page_int(raw: Any) -> int:
    try:
        return int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return 0


def _float_cell(row: dict[str, Any], key: str) -> float | None:
    raw = row.get(key)
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return float(str(raw).strip())
    except ValueError:
        return None


def load_word_rows(path: str | Path) -> list[WordRow]:
    """Load word rows from a ``*ocr_results_with_words*`` CSV."""
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing OCR CSV: {csv_path}")

    rows: list[WordRow] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return rows
        lower_map = {name.lower(): name for name in reader.fieldnames if name}
        text_key = lower_map.get("word_text") or lower_map.get("text")
        if not text_key:
            raise ValueError(
                f"{csv_path.name} missing word_text column; found {list(reader.fieldnames)}"
            )
        page_key = lower_map.get("page")
        x0_key = lower_map.get("word_x0") or lower_map.get("x0")
        y0_key = lower_map.get("word_y0") or lower_map.get("y0")
        x1_key = lower_map.get("word_x1") or lower_map.get("x1")
        y1_key = lower_map.get("word_y1") or lower_map.get("y1")

        for idx, row in enumerate(reader):
            raw_text = str(row.get(text_key, "") or "").strip()
            if not raw_text:
                continue
            norm = normalize_word_text(raw_text)
            if not norm:
                continue
            page = _page_int(row.get(page_key, 0)) if page_key else 0
            rows.append(
                WordRow(
                    page=page,
                    text_norm=norm,
                    text_raw=raw_text,
                    x0=_float_cell(row, x0_key) if x0_key else None,
                    y0=_float_cell(row, y0_key) if y0_key else None,
                    x1=_float_cell(row, x1_key) if x1_key else None,
                    y1=_float_cell(row, y1_key) if y1_key else None,
                    source_index=idx,
                )
            )
    return rows


def word_bbox_gold_coverage(a: WordRow, b: WordRow) -> float:
    """Fraction of the *gold* word box (a) covered by the observed box (b).

    Unlike IoU this does not penalise a larger observed box, so a padded box
    that fully covers the gold word still scores 1.0 — the redaction-relevant
    property ("is the word covered?").
    """
    if a.page != b.page or not a.has_bbox or not b.has_bbox:
        return 0.0
    assert (
        a.x0 is not None and a.y0 is not None and a.x1 is not None and a.y1 is not None
    )
    assert (
        b.x0 is not None and b.y0 is not None and b.x1 is not None and b.y1 is not None
    )
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a.x1 - a.x0) * max(0.0, a.y1 - a.y0)
    if area_a <= 0:
        return 0.0
    return inter / area_a


def word_bbox_iou(a: WordRow, b: WordRow) -> float:
    if a.page != b.page or not a.has_bbox or not b.has_bbox:
        return 0.0
    assert (
        a.x0 is not None and a.y0 is not None and a.x1 is not None and a.y1 is not None
    )
    assert (
        b.x0 is not None and b.y0 is not None and b.x1 is not None and b.y1 is not None
    )
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a.x1 - a.x0) * max(0.0, a.y1 - a.y0)
    area_b = max(0.0, b.x1 - b.x0) * max(0.0, b.y1 - b.y0)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def word_ink_coverage(
    a: WordRow,
    b: WordRow,
    page_image: Any,
    ink_threshold: float = 128.0,
) -> float:
    """Fraction of ink (dark) pixels inside the gold word box (a) that also fall
    inside the observed box (b).

    Unlike gold-box coverage this ignores whitespace inside the gold box, so a
    tight observed box around the actual glyphs scores 1.0 even when the gold
    box is much larger — while a box that clips the glyphs still scores low.
    *page_image* is a grayscale array (H, W); word coords are normalized 0-1
    relative to the page width/height. Returns 1.0 when the gold box contains
    no ink (nothing to cover) and 0.0 when either box or the image is missing.
    """
    if a.page != b.page or not a.has_bbox or not b.has_bbox or page_image is None:
        return 0.0
    import numpy as np

    img = np.asarray(page_image)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    if img.ndim != 2:
        return 0.0
    h, w = img.shape
    if h == 0 or w == 0:
        return 0.0

    def _px(box: WordRow) -> tuple[int, int, int, int]:
        assert box.x0 is not None and box.y0 is not None
        assert box.x1 is not None and box.y1 is not None
        x0 = max(0, min(w, int(np.floor(box.x0 * w))))
        y0 = max(0, min(h, int(np.floor(box.y0 * h))))
        x1 = max(0, min(w, int(np.ceil(box.x1 * w))))
        y1 = max(0, min(h, int(np.ceil(box.y1 * h))))
        return x0, y0, x1, y1

    gx0, gy0, gx1, gy1 = _px(a)
    ox0, oy0, ox1, oy1 = _px(b)
    if gx1 <= gx0 or gy1 <= gy0:
        return 0.0
    gold_region = img[gy0:gy1, gx0:gx1]
    total = int((gold_region < ink_threshold).sum())
    if total == 0:
        return 1.0
    ix0, iy0 = max(gx0, ox0), max(gy0, oy0)
    ix1, iy1 = min(gx1, ox1), min(gy1, oy1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    covered = int((img[iy0:iy1, ix0:ix1] < ink_threshold).sum())
    return covered / total


def load_page_images(
    doc_path: str | Path,
    pages: list[int] | None = None,
    *,
    zoom: float = 2.0,
) -> dict[int, Any]:
    """Render *doc_path* (PDF or image) to grayscale arrays keyed by 1-based page.

    PDFs are rendered with PyMuPDF at *zoom* (2.0 ≈ 144 dpi); image files load
    as page 1. Returns ``{page_number: 2D uint8 array}``. Word CSV coords are
    assumed normalized against the same page width/height used here.
    """
    import numpy as np

    path = Path(doc_path)
    suffix = path.suffix.casefold()
    images: dict[int, Any] = {}
    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        from PIL import Image

        with Image.open(path) as im:
            images[1] = np.asarray(im.convert("L"))
        return images
    if suffix == ".pdf":
        import fitz

        doc = fitz.open(path)
        try:
            wanted = pages if pages else list(range(1, doc.page_count + 1))
            for pno in wanted:
                if pno < 1 or pno > doc.page_count:
                    continue
                pix = doc[pno - 1].get_pixmap(
                    matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY
                )
                images[pno] = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width
                )
        finally:
            doc.close()
        return images
    raise ValueError(f"Unsupported document type for ink coverage: {path}")


def env_ink_threshold() -> float:
    """Grayscale ink threshold from ``AGENT_EVAL_OCR_INK_THRESHOLD`` (default 128)."""
    raw = (os.environ.get("AGENT_EVAL_OCR_INK_THRESHOLD") or "").strip()
    if not raw:
        return 128.0
    try:
        return float(raw)
    except ValueError:
        return 128.0


_ARTIFACT_NAME_HINTS = ("redact", "review", "ocr", "visuali", "overlay", "summary")


def _resolve_source_document(
    gold_case_dir: Path,
    run_dir: Path,
    explicit: str | Path | None = None,
) -> Path | None:
    """Locate the source PDF/image for ink-coverage scoring.

    Resolution order: explicit path, gold case dir (``input.pdf`` / manifest
    ``input_pdf`` / any PDF or image), then the benchmark run case dir
    (``<case>/eval/run_N`` → ``<case>``), which holds a copy of the source
    document alongside the ``eval/`` folder.
    """
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return candidate.resolve()
    gold_case_dir = gold_case_dir.resolve()
    run_dir = run_dir.resolve()
    direct = gold_case_dir / "input.pdf"
    if direct.is_file():
        return direct
    manifest_path = gold_case_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        rel = str(data.get("input_pdf") or "").strip()
        if rel:
            repo_root = Path(__file__).resolve().parents[1]
            for base in (gold_case_dir, repo_root, repo_root.parent):
                candidate = (base / rel).resolve()
                if candidate.is_file():
                    return candidate
    for pattern in ("*.pdf", "*.png", "*.jpg", "*.jpeg"):
        matches = sorted(gold_case_dir.glob(pattern))
        if matches:
            return matches[0]
    case_dir = run_dir.parent.parent
    if case_dir.is_dir() and case_dir not in (run_dir, gold_case_dir):
        for pattern in ("*.pdf", "*.png", "*.jpg", "*.jpeg"):
            matches = [
                m
                for m in sorted(case_dir.glob(pattern))
                if not any(h in m.name.casefold() for h in _ARTIFACT_NAME_HINTS)
            ]
            if matches:
                return matches[0]
    return None


@dataclass
class OcrCompareReport:
    gold_word_count: int = 0
    observed_word_count: int = 0
    matched: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    skipped: bool = False
    skip_reason: str = ""
    notes: list[str] = field(default_factory=list)
    bbox_iou_threshold: float | None = None
    gold_coverage_threshold: float | None = None
    ink_coverage_threshold: float | None = None
    ink_threshold: float | None = None
    mean_matched_ink_coverage: float | None = None
    unmatched_gold_samples: list[str] = field(default_factory=list)
    unmatched_observed_samples: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_ocr_words_csvs(
    gold_csv: str | Path,
    observed_csv: str | Path,
    *,
    bbox_iou_threshold: float | None = None,
    gold_coverage_threshold: float | None = None,
    page_images: dict[int, Any] | None = None,
    ink_threshold: float = 128.0,
    ink_coverage_threshold: float | None = None,
) -> OcrCompareReport:
    """
    Match words by ``(page, normalized word_text)`` in file order (1:1 greedy).

    When *bbox_iou_threshold* is set, a candidate pair must also meet word bbox IoU.
    When *gold_coverage_threshold* is set, the observed box must additionally cover
    at least that fraction of the gold word box (intersection / gold area) — the
    redaction-relevant "is the word covered?" test, which tolerates padded boxes.
    When *ink_coverage_threshold* is set, the observed box must additionally cover
    at least that fraction of the actual ink (dark) pixels inside the gold word
    box, measured against *page_images* (see :func:`load_page_images`) — this
    ignores whitespace inside the gold box, so tight boxes around the glyphs are
    not penalised while boxes that clip ink still fail.
    """
    gold_rows = load_word_rows(gold_csv)
    obs_rows = load_word_rows(observed_csv)

    if ink_coverage_threshold is not None and not page_images:
        return OcrCompareReport(
            skipped=True,
            skip_reason="ink coverage gate requires page images (page_images)",
            ink_coverage_threshold=ink_coverage_threshold,
            ink_threshold=ink_threshold,
        )

    used_obs: set[int] = set()
    matched = 0
    unmatched_gold: list[str] = []
    matched_pairs: list[tuple[WordRow, WordRow]] = []
    missing_image_pages: set[int] = set()

    for g in gold_rows:
        found = False
        for oi, o in enumerate(obs_rows):
            if oi in used_obs:
                continue
            if g.page != o.page or g.text_norm != o.text_norm:
                continue
            if bbox_iou_threshold is not None:
                if word_bbox_iou(g, o) < bbox_iou_threshold:
                    continue
            if gold_coverage_threshold is not None:
                if word_bbox_gold_coverage(g, o) < gold_coverage_threshold:
                    continue
            if ink_coverage_threshold is not None:
                img = page_images.get(g.page) if page_images else None
                if img is None:
                    missing_image_pages.add(g.page)
                    continue
                if word_ink_coverage(g, o, img, ink_threshold) < ink_coverage_threshold:
                    continue
            used_obs.add(oi)
            matched += 1
            matched_pairs.append((g, o))
            found = True
            break
        if not found:
            unmatched_gold.append(f"p{g.page}:{g.text_raw}")

    unmatched_obs = [
        f"p{o.page}:{o.text_raw}" for oi, o in enumerate(obs_rows) if oi not in used_obs
    ]

    g_n = len(gold_rows)
    o_n = len(obs_rows)
    recall = (matched / g_n) if g_n else 1.0
    precision = (matched / o_n) if o_n else 1.0
    if precision + recall <= 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    notes: list[str] = []
    if missing_image_pages:
        notes.append(
            "no page image for page(s) "
            f"{sorted(missing_image_pages)}; those words cannot pass the ink gate"
        )
    mean_ink: float | None = None
    if ink_coverage_threshold is not None and matched_pairs and page_images:
        covs = [
            word_ink_coverage(g, o, page_images.get(g.page), ink_threshold)
            for g, o in matched_pairs
        ]
        if covs:
            mean_ink = sum(covs) / len(covs)

    return OcrCompareReport(
        gold_word_count=g_n,
        observed_word_count=o_n,
        matched=matched,
        precision=precision,
        recall=recall,
        f1=f1,
        notes=notes,
        bbox_iou_threshold=bbox_iou_threshold,
        gold_coverage_threshold=gold_coverage_threshold,
        ink_coverage_threshold=ink_coverage_threshold,
        ink_threshold=ink_threshold if ink_coverage_threshold is not None else None,
        mean_matched_ink_coverage=mean_ink,
        unmatched_gold_samples=unmatched_gold[:_SAMPLE_CAP],
        unmatched_observed_samples=unmatched_obs[:_SAMPLE_CAP],
    )


def _read_manifest_ocr_method(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    return str(data.get("ocr_method") or "").strip().casefold()


def ocr_method_mismatch(
    *,
    gold_case_dir: Path,
    run_dir: Path,
) -> tuple[bool, str]:
    """
    Return (should_skip, reason) when fixture manifest ocr_method differs from run manifest.
    """
    gold_method = _read_manifest_ocr_method(gold_case_dir / "manifest.json")
    run_method = _read_manifest_ocr_method(run_dir / "manifest.json")
    if not gold_method or not run_method:
        return False, ""
    if gold_method == run_method:
        return False, ""
    return True, f"ocr_method mismatch: gold={gold_method!r} run={run_method!r}"


def env_bbox_iou_threshold() -> float | None:
    raw = (os.environ.get("AGENT_EVAL_OCR_IOU_THRESHOLD") or "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if val > 0 else None


def compare_ocr_gold_for_run(
    *,
    gold_case_dir: Path,
    run_dir: Path,
    gold_csv: Path | None = None,
    observed_csv: Path | None = None,
    fixture_dir: Path | None = None,
    bbox_iou_threshold: float | None = None,
    gold_coverage_threshold: float | None = None,
    ink_coverage_threshold: float | None = None,
    ink_threshold: float | None = None,
    source_doc: str | Path | None = None,
) -> OcrCompareReport:
    """Compare gold case OCR to run OCR (always when both CSVs exist).

    *bbox_iou_threshold* overrides ``AGENT_EVAL_OCR_IOU_THRESHOLD`` for this
    call (used to also emit a fixed position-aware variant, e.g. IoU 0.75).
    Pass ``0`` to explicitly disable the IoU filter (text-only matching) even
    when the env var is set. *gold_coverage_threshold* requires the observed
    box to cover that fraction of the gold word box (e.g. 0.9).
    *ink_coverage_threshold* requires the observed box to cover that fraction
    of the ink pixels inside the gold word box (e.g. 0.9); the source document
    is resolved via *source_doc* or :func:`_resolve_source_document` and rendered
    with :func:`load_page_images`. *ink_threshold* overrides
    ``AGENT_EVAL_OCR_INK_THRESHOLD`` (default 128 grayscale).
    """
    if bbox_iou_threshold is not None and bbox_iou_threshold <= 0:
        bbox_iou_threshold = None
        use_env_threshold = False
    else:
        use_env_threshold = bbox_iou_threshold is None
    if fixture_dir is not None:
        gold_case_dir = fixture_dir
    gold_case_dir = gold_case_dir.resolve()
    run_dir = run_dir.resolve()
    gold_path = gold_csv or (gold_case_dir / "ocr_results_with_words.csv")
    obs_path = observed_csv or (run_dir / "ocr_results_with_words.csv")

    if not gold_path.is_file():
        return OcrCompareReport(
            skipped=True,
            skip_reason="missing gold case ocr_results_with_words.csv",
        )
    if not obs_path.is_file():
        return OcrCompareReport(
            skipped=True,
            skip_reason="missing run ocr_results_with_words.csv",
        )

    notes: list[str] = []
    skip_legacy, reason = ocr_method_mismatch(
        gold_case_dir=gold_case_dir, run_dir=run_dir
    )
    if skip_legacy and reason:
        notes.append(f"{reason} (comparison still ran; gold OCR is method-agnostic)")
    if (
        os.environ.get("AGENT_EVAL_OCR_SKIP_ON_METHOD_MISMATCH") or ""
    ).strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return OcrCompareReport(skipped=True, skip_reason=reason, notes=notes)

    page_images: dict[int, Any] | None = None
    if ink_coverage_threshold is not None:
        ink_threshold = (
            ink_threshold if ink_threshold is not None else env_ink_threshold()
        )
        doc_path = _resolve_source_document(gold_case_dir, run_dir, source_doc)
        if doc_path is None:
            return OcrCompareReport(
                skipped=True,
                skip_reason="no source document resolvable for ink coverage",
                notes=notes,
                ink_coverage_threshold=ink_coverage_threshold,
                ink_threshold=ink_threshold,
            )
        try:
            pages = sorted(
                {r.page for r in load_word_rows(gold_path)}
                | {r.page for r in load_word_rows(obs_path)}
            )
            page_images = load_page_images(doc_path, pages)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            return OcrCompareReport(
                skipped=True,
                skip_reason=(f"failed to load page images from {doc_path.name}: {exc}"),
                notes=notes,
                ink_coverage_threshold=ink_coverage_threshold,
                ink_threshold=ink_threshold,
            )
        if not page_images:
            return OcrCompareReport(
                skipped=True,
                skip_reason=f"no renderable pages in {doc_path.name} for ink coverage",
                notes=notes,
                ink_coverage_threshold=ink_coverage_threshold,
                ink_threshold=ink_threshold,
            )

    report = compare_ocr_words_csvs(
        gold_path,
        obs_path,
        bbox_iou_threshold=(
            env_bbox_iou_threshold() if use_env_threshold else bbox_iou_threshold
        ),
        gold_coverage_threshold=gold_coverage_threshold,
        page_images=page_images,
        ink_threshold=ink_threshold if ink_threshold is not None else 128.0,
        ink_coverage_threshold=ink_coverage_threshold,
    )
    if notes or report.notes:
        combined_notes = notes + report.notes
        return OcrCompareReport(
            gold_word_count=report.gold_word_count,
            observed_word_count=report.observed_word_count,
            matched=report.matched,
            precision=report.precision,
            recall=report.recall,
            f1=report.f1,
            skipped=report.skipped,
            skip_reason=report.skip_reason,
            notes=combined_notes,
            bbox_iou_threshold=report.bbox_iou_threshold,
            gold_coverage_threshold=report.gold_coverage_threshold,
            ink_coverage_threshold=report.ink_coverage_threshold,
            ink_threshold=report.ink_threshold,
            mean_matched_ink_coverage=report.mean_matched_ink_coverage,
            unmatched_gold_samples=report.unmatched_gold_samples,
            unmatched_observed_samples=report.unmatched_observed_samples,
        )
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare gold vs observed word-level OCR CSVs (F1)."
    )
    p.add_argument("gold_csv", help="Fixture ocr_results_with_words.csv")
    p.add_argument("observed_csv", help="Run ocr_results_with_words.csv")
    p.add_argument(
        "--bbox-iou-threshold",
        type=float,
        default=None,
        help="Require word bbox IoU >= threshold (overrides AGENT_EVAL_OCR_IOU_THRESHOLD).",
    )
    p.add_argument("--json-out", type=Path, default=None)
    p.add_argument(
        "--min-f1",
        type=float,
        default=None,
        help="Exit 1 if F1 is below this threshold.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    threshold = args.bbox_iou_threshold
    if threshold is None:
        threshold = env_bbox_iou_threshold()
    report = compare_ocr_words_csvs(
        args.gold_csv,
        args.observed_csv,
        bbox_iou_threshold=threshold,
    )
    payload = report.to_dict()
    text = json.dumps(payload, indent=2)
    if args.json_out:
        args.json_out.write_text(text, encoding="utf-8")
    else:
        print(text)
    if args.min_f1 is not None and not report.skipped and report.f1 < args.min_f1:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
