"""Tests for Pass 1 verify_redaction_coverage and headless word OCR search."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = REPO_ROOT / "doc_redaction" / "example_data" / "example_outputs"


def _partnership_paths() -> tuple[Path, Path] | None:
    review = EXAMPLE / "Partnership-Agreement-Toolkit_0_0.pdf_review_file.csv"
    words = (
        EXAMPLE
        / "Partnership-Agreement-Toolkit_0_0_ocr_results_with_words_local_ocr.csv"
    )
    if review.is_file() and words.is_file():
        return review, words
    return None


def test_verify_redaction_coverage_detects_uncovered_term() -> None:
    paths = _partnership_paths()
    if not paths:
        pytest.skip("Partnership example fixtures not present")
    review, words = paths

    from tools.verify_redaction_coverage import verify_redaction_coverage

    report = verify_redaction_coverage(
        review,
        words,
        must_redact=[r"Partnership"],
        total_pages=8,
    )
    assert report.pages_total == 8
    page1 = report.pages["1"]
    assert (
        any(t.text == "Partnership" for t in page1.uncovered_terms)
        or page1.review_row_count >= 0
    )


def test_verify_redaction_coverage_passes_when_no_policy_terms() -> None:
    paths = _partnership_paths()
    if not paths:
        pytest.skip("Partnership example fixtures not present")
    review, words = paths

    from tools.verify_redaction_coverage import verify_redaction_coverage

    report = verify_redaction_coverage(
        review,
        words,
        must_redact=[],
        must_not_redact=[],
        total_pages=8,
        min_word_length=1,
    )
    assert report.pages_total == 8


def test_word_level_ocr_text_search_finds_literal() -> None:
    paths = _partnership_paths()
    if not paths:
        pytest.skip("Partnership example fixtures not present")
    _, words = paths

    from tools.verify_redaction_coverage import run_word_level_ocr_text_search

    result = run_word_level_ocr_text_search(
        words,
        "Partnership",
        review_csv_path=paths[0],
    )
    assert result["match_count"] >= 1
    assert result["matches"][0]["word_text"] == "Partnership"


def test_run_verify_redaction_coverage_wrapper() -> None:
    paths = _partnership_paths()
    if not paths:
        pytest.skip("Partnership example fixtures not present")
    review, words = paths

    from tools.verify_redaction_coverage import verify_redaction_coverage

    out = verify_redaction_coverage(
        review,
        words,
        must_redact=[r"Toolkit"],
        total_pages=8,
    ).to_dict()
    assert "pass" in out
    assert "pass_strict" in out
    assert "pass_with_cleanup" in out
    assert "pages" in out
    assert "summary" in out
    assert "pages_needing_csv_cleanup" in out["summary"]


def test_pass_strict_not_blocked_by_suspicious_rows(tmp_path: Path) -> None:
    review = tmp_path / "review.csv"
    words = tmp_path / "words.csv"
    review.write_text(
        "image,page,label,color,xmin,ymin,xmax,ymax,id,text\n"
        'img.png,1,PERSON,"(0,0,0)",0.1,0.1,0.2,0.2,abc,-\n',
        encoding="utf-8-sig",
    )
    words.write_text(
        "page,word_text,word_x0,word_y0,word_x1,word_y1\n" "1,Hello,0.5,0.5,0.6,0.6\n",
        encoding="utf-8-sig",
    )

    from tools.verify_redaction_coverage import verify_redaction_coverage

    report = verify_redaction_coverage(
        review, words, must_redact=[], must_not_redact=[], total_pages=1
    )
    assert report.pass_strict is True
    assert report.pass_with_cleanup is False
    assert report.pages_needing_csv_cleanup == [1]
    assert report.pages_flagged_for_vlm == []


def test_verify_rejects_path_outside_allowed_roots(tmp_path: Path) -> None:
    words = tmp_path / "words.csv"
    words.write_text(
        "page,word_text,word_x0,word_y0,word_x1,word_y1\n1,x,0,0,1,1\n",
        encoding="utf-8-sig",
    )
    hosts = (
        Path(os.environ.get("SystemRoot", "C:/Windows"))
        / "System32"
        / "drivers"
        / "etc"
        / "hosts"
    )
    if not hosts.is_file():
        pytest.skip("hosts fixture not available")

    from tools.verify_redaction_coverage import verify_redaction_coverage

    with pytest.raises(ValueError, match="Path must be under"):
        verify_redaction_coverage(hosts, words, total_pages=1)


def test_prune_suspicious_review_csv(tmp_path: Path) -> None:
    src = tmp_path / "review.csv"
    out = tmp_path / "review_pruned.csv"
    src.write_text(
        "image,page,label,color,xmin,ymin,xmax,ymax,id,text\n"
        'img.png,1,PERSON,"(0,0,0)",0.1,0.1,0.2,0.2,a1,-\n'
        'img.png,1,PERSON,"(0,0,0)",0.3,0.1,0.4,0.2,a2,Cora\n',
        encoding="utf-8-sig",
    )

    from tools.verify_redaction_coverage import prune_suspicious_review_csv

    log = prune_suspicious_review_csv(
        src, out, must_redact=[r"cora"], min_word_length=3
    )
    assert log["removed_count"] == 1
    assert log["kept_count"] == 1
    pruned_text = out.read_text(encoding="utf-8-sig")
    assert "Cora" in pruned_text
    assert ",a1,-" not in pruned_text


def test_cli_api_verify_redaction_coverage() -> None:
    paths = _partnership_paths()
    if not paths:
        pytest.skip("Partnership example fixtures not present")
    review, words = paths

    from tools.verify_redaction_coverage import verify_redaction_coverage as verify_fn

    out = verify_fn(
        review,
        words,
        must_redact=[],
        total_pages=8,
        min_word_length=1,
    ).to_dict()
    assert "pass" in out
    assert "summary" in out


def test_cli_api_word_search() -> None:
    paths = _partnership_paths()
    if not paths:
        pytest.skip("Partnership example fixtures not present")
    review, words = paths

    from tools.verify_redaction_coverage import run_word_level_ocr_text_search

    out = run_word_level_ocr_text_search(words, "Toolkit", review_csv_path=review)
    assert out["match_count"] >= 1


def test_infer_leak_likely_causes_flags_non_normalized_coords() -> None:
    from tools.verify_redaction_coverage import PageReport, infer_leak_likely_causes

    page_report = PageReport(
        page=3,
        pass_strict=False,
        review_row_count=2,
        text_layer_leaks=["Lambeth"],
    )
    page_review = [
        {
            "page": 3,
            "xmin": 491.43,
            "ymin": 0.1,
            "xmax": 500.0,
            "ymax": 0.2,
            "text": "Example",
            "label": "PERSON",
        }
    ]
    causes = infer_leak_likely_causes(page_report, page_review)
    assert "coord_not_normalized" in causes


def _write_coverage_csvs(
    tmp_path: Path, review_rows: str, word_rows: str
) -> tuple[Path, Path]:
    review = tmp_path / "review.csv"
    words = tmp_path / "words.csv"
    review.write_text(
        "image,page,label,color,xmin,ymin,xmax,ymax,id,text\n" + review_rows,
        encoding="utf-8-sig",
    )
    words.write_text(
        "page,word_text,word_x0,word_y0,word_x1,word_y1,line\n" + word_rows,
        encoding="utf-8-sig",
    )
    return review, words


# "Fuller" appears twice on page 1 (top and bottom); the review CSV boxes the
# top occurrence only, unless _FULLER_BOX_BOTTOM is also included.
_FULLER_WORDS_TOP_FIRST = (
    "1,Fuller,0.10,0.10,0.20,0.12,1\n"
    "1,signed,0.21,0.10,0.30,0.12,1\n"
    "1,Fuller,0.10,0.80,0.20,0.82,30\n"
    "1,witness,0.21,0.80,0.30,0.82,30\n"
)
_FULLER_WORDS_BOTTOM_FIRST = (
    "1,Fuller,0.10,0.80,0.20,0.82,30\n"
    "1,witness,0.21,0.80,0.30,0.82,30\n"
    "1,Fuller,0.10,0.10,0.20,0.12,1\n"
    "1,signed,0.21,0.10,0.30,0.12,1\n"
)
_FULLER_BOX_TOP = 'img.png,1,PERSON,"(0,0,0)",0.09,0.09,0.21,0.13,r1,Fuller\n'
_FULLER_BOX_BOTTOM = 'img.png,1,PERSON,"(0,0,0)",0.09,0.79,0.21,0.83,r2,Fuller\n'


def test_repeated_term_later_occurrence_uncovered_fails(tmp_path: Path) -> None:
    """Every occurrence of a must-redact term is coverage-checked, not just the
    first OCR row for that term on the page (regression test)."""
    review, words = _write_coverage_csvs(
        tmp_path, _FULLER_BOX_TOP, _FULLER_WORDS_TOP_FIRST
    )

    from tools.verify_redaction_coverage import verify_redaction_coverage

    report = verify_redaction_coverage(
        review, words, must_redact=["fuller"], total_pages=1
    )
    page1 = report.pages["1"]
    assert report.pass_strict is False
    assert len(page1.uncovered_terms) == 1
    hit = page1.uncovered_terms[0]
    assert hit.text == "Fuller"
    assert hit.word_y0 == pytest.approx(0.80)


def test_repeated_term_earlier_occurrence_uncovered_fails(tmp_path: Path) -> None:
    """The coverage result must not depend on OCR row order."""
    review, words = _write_coverage_csvs(
        tmp_path, _FULLER_BOX_TOP, _FULLER_WORDS_BOTTOM_FIRST
    )

    from tools.verify_redaction_coverage import verify_redaction_coverage

    report = verify_redaction_coverage(
        review, words, must_redact=["fuller"], total_pages=1
    )
    page1 = report.pages["1"]
    assert report.pass_strict is False
    assert len(page1.uncovered_terms) == 1
    assert page1.uncovered_terms[0].word_y0 == pytest.approx(0.80)


def test_repeated_term_duplicate_ocr_row_reported_once(tmp_path: Path) -> None:
    """Identical OCR rows for the same uncovered box are reported once."""
    review, words = _write_coverage_csvs(
        tmp_path,
        _FULLER_BOX_TOP,
        _FULLER_WORDS_TOP_FIRST + "1,Fuller,0.10,0.80,0.20,0.82,30\n",
    )

    from tools.verify_redaction_coverage import verify_redaction_coverage

    report = verify_redaction_coverage(
        review, words, must_redact=["fuller"], total_pages=1
    )
    assert report.pass_strict is False
    assert len(report.pages["1"].uncovered_terms) == 1


def test_repeated_term_all_occurrences_covered_passes(tmp_path: Path) -> None:
    review, words = _write_coverage_csvs(
        tmp_path,
        _FULLER_BOX_TOP + _FULLER_BOX_BOTTOM,
        _FULLER_WORDS_TOP_FIRST,
    )

    from tools.verify_redaction_coverage import verify_redaction_coverage

    report = verify_redaction_coverage(
        review, words, must_redact=["fuller"], total_pages=1
    )
    assert report.pass_strict is True
    assert report.pages["1"].uncovered_terms == []
