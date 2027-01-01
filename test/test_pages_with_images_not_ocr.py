"""Tests for the pages-with-images review list (text extraction only runs).

When pages are processed via text extraction only (no OCR), text inside embedded
images is not read. _pages_with_embedded_images_not_ocr collects per-page stats for
pages whose embedded images meet the configured thresholds so they can be listed in
a *_pages_with_images.csv output for human/agent review.
"""

from __future__ import annotations

import pytest

pymupdf = pytest.importorskip("pymupdf")
from PIL import Image  # noqa: E402


@pytest.fixture()
def pdf_with_images(tmp_path):
    """Three-page PDF: page 1 large image, page 2 text only, page 3 tiny image."""
    img_path = tmp_path / "img.png"
    Image.new("RGB", (200, 200), (255, 0, 0)).save(img_path)

    doc = pymupdf.open()
    page1 = doc.new_page(width=595, height=842)
    page1.insert_text((72, 72), "Selectable text on page one")
    # 300x300 pt placement on a 595x842 pt page -> coverage ~0.18
    page1.insert_image(pymupdf.Rect(100, 200, 400, 500), filename=str(img_path))
    page2 = doc.new_page(width=595, height=842)
    page2.insert_text((72, 72), "Text only page")
    page3 = doc.new_page(width=595, height=842)
    # 20x20 pt placement -> coverage ~0.0008 (below the 0.005 default)
    page3.insert_image(pymupdf.Rect(100, 200, 120, 220), filename=str(img_path))
    pdf_path = tmp_path / "test.pdf"
    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)


def test_detects_only_pages_meeting_default_thresholds(pdf_with_images):
    from tools.file_redaction import _pages_with_embedded_images_not_ocr

    result = _pages_with_embedded_images_not_ocr(
        pdf_with_images, [1, 2, 3], 0.005, min_embedded_image_px=10
    )

    assert [r["page"] for r in result] == [1]
    assert result[0]["embedded_image_count"] == 1
    assert result[0]["max_image_coverage_fraction"] == pytest.approx(0.18, abs=0.01)


def test_lower_threshold_flags_smaller_images(pdf_with_images):
    from tools.file_redaction import _pages_with_embedded_images_not_ocr

    result = _pages_with_embedded_images_not_ocr(
        pdf_with_images, [1, 2, 3], 0.0005, min_embedded_image_px=10
    )

    assert [r["page"] for r in result] == [1, 3]


def test_zero_coverage_fraction_disables_scan(pdf_with_images):
    from tools.file_redaction import _pages_with_embedded_images_not_ocr

    assert (
        _pages_with_embedded_images_not_ocr(
            pdf_with_images, [1, 2, 3], 0.0, min_embedded_image_px=10
        )
        == []
    )


def test_empty_page_list_returns_empty(pdf_with_images):
    from tools.file_redaction import _pages_with_embedded_images_not_ocr

    assert _pages_with_embedded_images_not_ocr(pdf_with_images, [], 0.005) == []


def test_out_of_range_pages_are_skipped(pdf_with_images):
    from tools.file_redaction import _pages_with_embedded_images_not_ocr

    result = _pages_with_embedded_images_not_ocr(
        pdf_with_images, [1, 99, 0, -3], 0.005, min_embedded_image_px=10
    )

    assert [r["page"] for r in result] == [1]


def test_min_embedded_image_px_filters_thin_placements(tmp_path):
    """A wide but very short placement must be ignored when min px is set."""
    from tools.file_redaction import _pages_with_embedded_images_not_ocr

    img_path = tmp_path / "img.png"
    Image.new("RGB", (200, 200), (0, 0, 255)).save(img_path)

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # 300x5 pt: coverage ~0.003 (above a low threshold) but height < 10 pt
    page.insert_image(pymupdf.Rect(100, 200, 400, 205), filename=str(img_path))
    pdf_path = tmp_path / "thin.pdf"
    doc.save(str(pdf_path))
    doc.close()

    assert (
        _pages_with_embedded_images_not_ocr(
            str(pdf_path), [1], 0.0001, min_embedded_image_px=10
        )
        == []
    )
    # With min px disabled the same placement is counted.
    result = _pages_with_embedded_images_not_ocr(
        str(pdf_path), [1], 0.0001, min_embedded_image_px=0
    )
    assert [r["page"] for r in result] == [1]


def test_multiple_placements_are_counted(tmp_path):
    from tools.file_redaction import _pages_with_embedded_images_not_ocr

    img_path = tmp_path / "img.png"
    Image.new("RGB", (100, 100), (0, 255, 0)).save(img_path)

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(50, 100, 250, 300), filename=str(img_path))
    page.insert_image(pymupdf.Rect(300, 400, 500, 600), filename=str(img_path))
    pdf_path = tmp_path / "multi.pdf"
    doc.save(str(pdf_path))
    doc.close()

    result = _pages_with_embedded_images_not_ocr(
        str(pdf_path), [1], 0.005, min_embedded_image_px=10
    )

    assert len(result) == 1
    assert result[0]["embedded_image_count"] == 2


def test_reuses_open_pymupdf_doc(pdf_with_images):
    from tools.file_redaction import _pages_with_embedded_images_not_ocr

    doc = pymupdf.open(pdf_with_images)
    try:
        result = _pages_with_embedded_images_not_ocr(
            pdf_with_images, [1, 2, 3], 0.005, min_embedded_image_px=10, pymupdf_doc=doc
        )
        # Document stays open for the caller when passed in.
        assert doc.page_count == 3
    finally:
        doc.close()

    assert [r["page"] for r in result] == [1]


def test_missing_file_returns_empty(tmp_path):
    from tools.file_redaction import _pages_with_embedded_images_not_ocr

    assert (
        _pages_with_embedded_images_not_ocr(
            str(tmp_path / "does_not_exist.pdf"), [1], 0.005
        )
        == []
    )


def test_config_defaults_match_efficient_ocr_thresholds():
    from tools import config

    assert config.TEXT_EXTRACTION_IMAGE_REVIEW_ENABLED is True
    assert config.TEXT_EXTRACTION_IMAGE_MIN_COVERAGE_FRACTION == pytest.approx(
        config.EFFICIENT_OCR_MIN_IMAGE_COVERAGE_FRACTION
    )
    assert (
        config.TEXT_EXTRACTION_IMAGE_MIN_EMBEDDED_IMAGE_PX
        == config.EFFICIENT_OCR_MIN_EMBEDDED_IMAGE_PX
    )
