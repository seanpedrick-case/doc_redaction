"""Unit tests for app_evals/compare_ocr_words_csvs.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from compare_ocr_words_csvs import (  # noqa: E402
    WordRow,
    compare_ocr_gold_for_run,
    compare_ocr_words_csvs,
    load_page_images,
    ocr_method_mismatch,
    word_bbox_gold_coverage,
    word_bbox_iou,
    word_ink_coverage,
)


def _write_ocr_csv(
    path: Path, rows: list[tuple[int, str, float, float, float, float]]
) -> None:
    lines = ["page,line,word_text,word_x0,word_y0,word_x1,word_y1"]
    for page, word, x0, y0, x1, y1 in rows:
        lines.append(f"{page},1,{word},{x0},{y0},{x1},{y1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def test_compare_ocr_words_perfect_match(tmp_path: Path) -> None:
    gold = tmp_path / "gold.csv"
    obs = tmp_path / "obs.csv"
    rows = [(1, "Hello", 0.1, 0.2, 0.2, 0.3), (1, "World", 0.3, 0.2, 0.4, 0.3)]
    _write_ocr_csv(gold, rows)
    _write_ocr_csv(obs, rows)
    report = compare_ocr_words_csvs(gold, obs)
    assert report.f1 == 1.0
    assert report.matched == 2
    assert report.gold_word_count == 2


def test_compare_ocr_words_partial_recall(tmp_path: Path) -> None:
    gold = tmp_path / "gold.csv"
    obs = tmp_path / "obs.csv"
    _write_ocr_csv(gold, [(1, "Alpha", 0, 0, 0.1, 0.1), (1, "Beta", 0, 0, 0.1, 0.1)])
    _write_ocr_csv(obs, [(1, "Alpha", 0, 0, 0.1, 0.1)])
    report = compare_ocr_words_csvs(gold, obs)
    assert report.recall == 0.5
    assert report.precision == 1.0
    assert abs(report.f1 - 2 / 3) < 1e-6


def test_ocr_method_mismatch_skips(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    run = tmp_path / "run"
    fixture.mkdir()
    run.mkdir()
    (fixture / "manifest.json").write_text(
        json.dumps({"ocr_method": "pymupdf"}), encoding="utf-8"
    )
    (run / "manifest.json").write_text(
        json.dumps({"ocr_method": "paddle"}), encoding="utf-8"
    )
    skip, reason = ocr_method_mismatch(gold_case_dir=fixture, run_dir=run)
    assert skip is True
    assert "mismatch" in reason


def test_compare_ocr_gold_runs_despite_method_mismatch(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    run = tmp_path / "run"
    fixture.mkdir()
    run.mkdir()
    rows = [(1, "Hello", 0.1, 0.2, 0.2, 0.3)]
    _write_ocr_csv(fixture / "ocr_results_with_words.csv", rows)
    _write_ocr_csv(run / "ocr_results_with_words.csv", rows)
    (fixture / "manifest.json").write_text(
        json.dumps({"ocr_method": "pymupdf"}), encoding="utf-8"
    )
    (run / "manifest.json").write_text(
        json.dumps({"ocr_method": "paddle"}), encoding="utf-8"
    )
    report = compare_ocr_gold_for_run(gold_case_dir=fixture, run_dir=run)
    assert report.skipped is False
    assert report.f1 == 1.0
    assert report.notes


def test_compare_ocr_gold_for_run_writes_skipped(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture"
    run = tmp_path / "run"
    fixture.mkdir()
    run.mkdir()
    report = compare_ocr_gold_for_run(gold_case_dir=fixture, run_dir=run)
    assert report.skipped is True


def _word(text: str, x0: float, y0: float, x1: float, y1: float) -> WordRow:
    return WordRow(
        page=1,
        text_norm=text.lower(),
        text_raw=text,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        source_index=0,
    )


def test_word_bbox_gold_coverage_padded_box_scores_one() -> None:
    gold = _word("Hello", 0.10, 0.20, 0.20, 0.30)
    # Observed box spans the whole line: covers the gold word fully.
    padded = _word("Hello", 0.00, 0.20, 0.50, 0.30)
    assert word_bbox_gold_coverage(gold, padded) == 1.0
    # ...while IoU is low because the union is dominated by the padding.
    assert word_bbox_iou(gold, padded) < 0.25


def test_compare_ocr_words_iou75_rejects_padded_box_cov90_accepts(
    tmp_path: Path,
) -> None:
    gold = tmp_path / "gold.csv"
    obs = tmp_path / "obs.csv"
    _write_ocr_csv(
        gold, [(1, "Hello", 0.1, 0.2, 0.2, 0.3), (1, "World", 0.3, 0.2, 0.4, 0.3)]
    )
    # Same words, correct order, but each observed box is the entire line.
    _write_ocr_csv(
        obs, [(1, "Hello", 0.0, 0.2, 0.5, 0.3), (1, "World", 0.0, 0.2, 0.5, 0.3)]
    )
    strict = compare_ocr_words_csvs(gold, obs, bbox_iou_threshold=0.75)
    assert strict.matched == 0
    assert strict.f1 == 0.0
    cov90 = compare_ocr_words_csvs(
        gold, obs, bbox_iou_threshold=0, gold_coverage_threshold=0.9
    )
    assert cov90.matched == 2
    assert cov90.f1 == 1.0
    assert cov90.gold_coverage_threshold == 0.9


def test_compare_ocr_words_cov90_rejects_half_covered_word(tmp_path: Path) -> None:
    gold = tmp_path / "gold.csv"
    obs = tmp_path / "obs.csv"
    _write_ocr_csv(gold, [(1, "Alpha", 0.0, 0.0, 0.2, 0.1)])
    # Covers only the left half of the gold word box.
    _write_ocr_csv(obs, [(1, "Alpha", 0.0, 0.0, 0.1, 0.1)])
    cov90 = compare_ocr_words_csvs(
        gold, obs, bbox_iou_threshold=0, gold_coverage_threshold=0.9
    )
    assert cov90.matched == 0
    text_only = compare_ocr_words_csvs(gold, obs, bbox_iou_threshold=0)
    assert text_only.matched == 1


def _ink_image(width: int = 128, height: int = 128):
    """White 128x128 canvas with a black ink block at pixels x/y 16..31.

    All normalized coords used below are dyadic rationals (multiples of
    1/128) so pixel mapping is exact in floating point.
    """
    import numpy as np

    arr = np.full((height, width), 255, dtype=np.uint8)
    arr[16:32, 16:32] = 0
    return arr


def test_word_ink_coverage_tight_box_around_ink_scores_one() -> None:
    img = _ink_image()
    # Gold box is much larger than the ink (whitespace padding included).
    gold = _word("Alpha", 0.0625, 0.0625, 0.375, 0.375)
    # Observed box hugs the glyphs exactly (pixels 16..31 == 0.125..0.25).
    tight = _word("Alpha", 0.125, 0.125, 0.25, 0.25)
    assert word_ink_coverage(gold, tight, img) == 1.0
    # ...while gold-box coverage is low because the gold box is mostly blank.
    assert word_bbox_gold_coverage(gold, tight) < 0.9


def test_word_ink_coverage_clipped_box_scores_partial() -> None:
    img = _ink_image()
    gold = _word("Alpha", 0.0625, 0.0625, 0.375, 0.375)
    # Covers only the left half of the ink block (pixels x 16..23).
    clipped = _word("Alpha", 0.125, 0.125, 0.1875, 0.25)
    assert word_ink_coverage(gold, clipped, img) == 0.5


def test_word_ink_coverage_no_ink_in_gold_box_scores_one() -> None:
    img = _ink_image()
    blank = _word("Alpha", 0.5, 0.5, 0.625, 0.625)
    assert word_ink_coverage(blank, blank, img) == 1.0


def test_word_ink_coverage_missing_image_scores_zero() -> None:
    gold = _word("Alpha", 0.0625, 0.0625, 0.375, 0.375)
    assert word_ink_coverage(gold, gold, None) == 0.0


def test_compare_ocr_words_ink90_accepts_tight_box_cov90_rejects(
    tmp_path: Path,
) -> None:
    gold = tmp_path / "gold.csv"
    obs = tmp_path / "obs.csv"
    _write_ocr_csv(gold, [(1, "Alpha", 0.0625, 0.0625, 0.375, 0.375)])
    _write_ocr_csv(obs, [(1, "Alpha", 0.125, 0.125, 0.25, 0.25)])
    img = _ink_image()
    ink90 = compare_ocr_words_csvs(
        gold,
        obs,
        bbox_iou_threshold=0,
        page_images={1: img},
        ink_coverage_threshold=0.9,
    )
    assert ink90.matched == 1
    assert ink90.f1 == 1.0
    assert ink90.mean_matched_ink_coverage == 1.0
    assert ink90.ink_coverage_threshold == 0.9
    # The same pair fails the gold-box coverage gate.
    cov90 = compare_ocr_words_csvs(
        gold, obs, bbox_iou_threshold=0, gold_coverage_threshold=0.9
    )
    assert cov90.matched == 0


def test_compare_ocr_words_ink90_rejects_clipped_box(tmp_path: Path) -> None:
    gold = tmp_path / "gold.csv"
    obs = tmp_path / "obs.csv"
    _write_ocr_csv(gold, [(1, "Alpha", 0.0625, 0.0625, 0.375, 0.375)])
    _write_ocr_csv(obs, [(1, "Alpha", 0.125, 0.125, 0.1875, 0.25)])
    ink90 = compare_ocr_words_csvs(
        gold,
        obs,
        bbox_iou_threshold=0,
        page_images={1: _ink_image()},
        ink_coverage_threshold=0.9,
    )
    assert ink90.matched == 0
    assert ink90.f1 == 0.0


def test_compare_ocr_words_ink_gate_requires_page_images(tmp_path: Path) -> None:
    gold = tmp_path / "gold.csv"
    obs = tmp_path / "obs.csv"
    _write_ocr_csv(gold, [(1, "Alpha", 0.0625, 0.0625, 0.375, 0.375)])
    _write_ocr_csv(obs, [(1, "Alpha", 0.125, 0.125, 0.25, 0.25)])
    report = compare_ocr_words_csvs(
        gold, obs, bbox_iou_threshold=0, ink_coverage_threshold=0.9
    )
    assert report.skipped is True
    assert "page images" in report.skip_reason


def test_compare_ocr_words_ink_gate_missing_page_image_not_matched(
    tmp_path: Path,
) -> None:
    gold = tmp_path / "gold.csv"
    obs = tmp_path / "obs.csv"
    _write_ocr_csv(gold, [(1, "Alpha", 0.0625, 0.0625, 0.375, 0.375)])
    _write_ocr_csv(obs, [(1, "Alpha", 0.125, 0.125, 0.25, 0.25)])
    # Image only for page 2; the words are on page 1.
    report = compare_ocr_words_csvs(
        gold,
        obs,
        bbox_iou_threshold=0,
        page_images={2: _ink_image()},
        ink_coverage_threshold=0.9,
    )
    assert report.matched == 0
    assert any("no page image" in n for n in report.notes)


def test_load_page_images_png(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    png = tmp_path / "page.png"
    Image.fromarray(_ink_image()).save(png)
    images = load_page_images(png)
    assert set(images) == {1}
    arr = np.asarray(images[1])
    assert arr.shape == (128, 128)
    assert int(arr[16, 16]) == 0
    assert int(arr[0, 0]) == 255


def test_compare_ocr_gold_for_run_ink90_skips_without_source_doc(
    tmp_path: Path,
) -> None:
    fixture = tmp_path / "fixture"
    run = tmp_path / "run"
    fixture.mkdir()
    run.mkdir()
    _write_ocr_csv(
        fixture / "ocr_results_with_words.csv",
        [(1, "Alpha", 0.0625, 0.0625, 0.375, 0.375)],
    )
    _write_ocr_csv(
        run / "ocr_results_with_words.csv", [(1, "Alpha", 0.125, 0.125, 0.25, 0.25)]
    )
    report = compare_ocr_gold_for_run(
        gold_case_dir=fixture,
        run_dir=run,
        bbox_iou_threshold=0,
        ink_coverage_threshold=0.9,
    )
    assert report.skipped is True
    assert "no source document" in report.skip_reason


def test_compare_ocr_gold_for_run_ink90_end_to_end(tmp_path: Path) -> None:
    from PIL import Image

    fixture = tmp_path / "fixture"
    run = tmp_path / "run"
    fixture.mkdir()
    run.mkdir()
    # Source document inside the gold case dir, referenced by the manifest.
    Image.fromarray(_ink_image()).save(fixture / "source.png")
    (fixture / "manifest.json").write_text(
        json.dumps({"input_pdf": "source.png"}), encoding="utf-8"
    )
    _write_ocr_csv(
        fixture / "ocr_results_with_words.csv",
        [(1, "Alpha", 0.0625, 0.0625, 0.375, 0.375)],
    )
    _write_ocr_csv(
        run / "ocr_results_with_words.csv", [(1, "Alpha", 0.125, 0.125, 0.25, 0.25)]
    )
    report = compare_ocr_gold_for_run(
        gold_case_dir=fixture,
        run_dir=run,
        bbox_iou_threshold=0,
        ink_coverage_threshold=0.9,
    )
    assert report.skipped is False
    assert report.matched == 1
    assert report.f1 == 1.0
    assert report.mean_matched_ink_coverage == 1.0
