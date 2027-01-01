"""Tests for the harness doc_redact payload surfacing of pages-with-images lists."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from tools import agentcore_harness as ah


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Page 1: John Smith, 1 High Street")
    doc.save(path)
    doc.close()
    return path


def _session(sample_pdf: Path, tmp_path: Path) -> ah.HarnessSession:
    return ah.HarnessSession(
        sample_pdf,
        output_root=tmp_path / "out",
        run_id="run1",
        staging_prefix="",
    )


def _fake_doc_redact_api(session: ah.HarnessSession, pages_csv_rows):
    """Build a fake doc_redact_api returning review + pages-with-images CSVs."""
    redact_dir = session.session_dir / "output_redact"
    redact_dir.mkdir(parents=True, exist_ok=True)

    review_csv = redact_dir / "sample_review_file.csv"
    review_csv.write_text(
        "image,page,label,color,xmin,ymin,xmax,ymax,text,id\n", encoding="utf-8"
    )

    paths = [str(review_csv)]
    if pages_csv_rows is not None:
        pages_csv = redact_dir / "sample_pages_with_images.csv"
        with open(pages_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "page",
                    "embedded_image_count",
                    "max_image_coverage_fraction",
                ],
            )
            writer.writeheader()
            writer.writerows(pages_csv_rows)
        paths.append(str(pages_csv))

    def fake_api(**kwargs):
        return paths, "doc_redact completed"

    return fake_api


def test_doc_redact_payload_includes_pages_with_images(
    sample_pdf, tmp_path, monkeypatch
):
    session = _session(sample_pdf, tmp_path)
    monkeypatch.setattr(
        "tools.simplified_api.doc_redact_api",
        _fake_doc_redact_api(
            session,
            [
                {
                    "page": 3,
                    "embedded_image_count": 1,
                    "max_image_coverage_fraction": 0.2,
                },
                {
                    "page": 7,
                    "embedded_image_count": 2,
                    "max_image_coverage_fraction": 0.1,
                },
            ],
        ),
    )

    payload = session.doc_redact({})

    assert payload["review_csv_path"].endswith("sample_review_file.csv")
    assert payload["pages_with_images_csv_path"].endswith(
        "sample_pages_with_images.csv"
    )
    assert payload["pages_with_images"] == [3, 7]
    assert "pages_with_images" in payload["note"]


def test_doc_redact_payload_omits_pages_with_images_when_absent(
    sample_pdf, tmp_path, monkeypatch
):
    session = _session(sample_pdf, tmp_path)
    monkeypatch.setattr(
        "tools.simplified_api.doc_redact_api",
        _fake_doc_redact_api(session, None),
    )

    payload = session.doc_redact({})

    assert "pages_with_images_csv_path" not in payload
    assert "pages_with_images" not in payload
    assert "pages_with_images" not in payload["note"]
