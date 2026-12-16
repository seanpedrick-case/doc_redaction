"""Tests for app_evals/page_slice_gold.py (page-slicing gold cases)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from page_slice_gold import slice_case  # noqa: E402


def _make_case(
    tmp_path: Path, pages_review=(1, 2, 3), pages_ocr=(1, 2, 3), pmin=0, pmax=0
) -> Path:
    case = tmp_path / "my_case"
    case.mkdir()
    (case / "app_eval_settings.json").write_text(
        json.dumps({"page_min": pmin, "page_max": pmax}), encoding="utf-8"
    )
    (case / "manifest.json").write_text(
        json.dumps({"case_id": "my_case"}), encoding="utf-8"
    )
    with (case / "ideal_review_file.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "image",
                "page",
                "label",
                "xmin",
                "ymin",
                "xmax",
                "ymax",
                "text",
            ],
        )
        w.writeheader()
        for p in pages_review:
            w.writerow(
                {
                    "image": "img",
                    "page": p,
                    "label": "NAME",
                    "xmin": 0,
                    "ymin": 0,
                    "xmax": 1,
                    "ymax": 1,
                    "text": "x",
                }
            )
    with (case / "ocr_results_with_words.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=["page", "line", "word_text"])
        w.writeheader()
        for p in pages_ocr:
            w.writerow({"page": p, "line": 1, "word_text": "word"})
    return case


def _pages(path: Path) -> list[int]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return sorted(int(r["page"]) for r in csv.DictReader(fh))


def test_slice_case_filters_to_page_range(tmp_path):
    case = _make_case(tmp_path, pmin=2, pmax=2)
    result = slice_case(case)
    assert result["page_min"] == 2 and result["page_max"] == 2
    assert _pages(case / "ideal_review_file.csv") == [2]
    assert _pages(case / "ocr_results_with_words.csv") == [2]
    manifest = json.loads((case / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["page_min"] == 2 and manifest["page_max"] == 2
    assert manifest["page_slice"] is True
    # backups created
    assert (case / "ideal_review_file.csv.bak").is_file()
    assert (case / "manifest.json.bak").is_file()
    # idempotent
    result2 = slice_case(case)
    assert result2["ideal_review_file.csv"] == 0
    assert result2["manifest_changed"] is False


def test_slice_case_whole_document_is_noop(tmp_path):
    case = _make_case(tmp_path, pmin=0, pmax=0)
    result = slice_case(case)
    assert result["ideal_review_file.csv"] == 0
    assert _pages(case / "ideal_review_file.csv") == [1, 2, 3]
    assert result["manifest_changed"] is False


def test_slice_case_explicit_range_overrides_settings(tmp_path):
    case = _make_case(tmp_path, pmin=0, pmax=0)
    result = slice_case(case, page_min=3, page_max=3)
    assert _pages(case / "ocr_results_with_words.csv") == [3]
    assert result["page_min"] == 3


def test_slice_case_dry_run_writes_nothing(tmp_path):
    case = _make_case(tmp_path, pmin=1, pmax=1)
    result = slice_case(case, dry_run=True)
    assert result["ideal_review_file.csv"] == 2  # rows it would remove
    assert _pages(case / "ideal_review_file.csv") == [1, 2, 3]  # unchanged
    assert not (case / "ideal_review_file.csv.bak").exists()
