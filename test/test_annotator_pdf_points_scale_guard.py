"""Regression: annotator display must not rescale freshly pixel-multiplied boxes.

`update_annotator_object_and_filter_df` converts the current page's relative (0-1)
state boxes to absolute pixels via `multiply_coordinates_by_page_sizes`, then calls
`_maybe_scale_pdf_points_boxes_to_pixels` to catch boxes left in PDF points. On
high-DPI page renders (image pixels >> MediaBox points), boxes near the top-left of
the page have pixel coords that fall within the MediaBox range, so the heuristic
mistook them for points and scaled them a second time by image_width/mediabox_width
-- displaying e.g. a header word's redaction box several times too large, extending
down and to the right. The fix passes a mask so only rows that were already absolute
before the multiplication are eligible for the points->pixels scaling.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTHONUTF8", "1")

import pandas as pd
import pytest

pytest.importorskip("gradio_image_annotation_redaction")

from tools.file_conversion import multiply_coordinates_by_page_sizes
from tools.redaction_review import _maybe_scale_pdf_points_boxes_to_pixels

# 612x792pt MediaBox rendered at 300dpi -> 2550x3300px image
PAGE_SIZE_ROW = pd.DataFrame(
    [
        {
            "page": 3,
            "image_width": 2550.0,
            "image_height": 3300.0,
            "mediabox_width": 612.0,
            "mediabox_height": 792.0,
        }
    ]
)

# "Connect"-style header word, relative coords near the top-left of the page
RELATIVE_BOX = {"xmin": 0.1698, "ymin": 0.0873, "xmax": 0.2361, "ymax": 0.0976}
# expected pixel box on a 2550x3300 render
EXPECTED_PX = [0.1698 * 2550, 0.0873 * 3300, 0.2361 * 2550, 0.0976 * 3300]


def _multiply_with_candidate_mask(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["page"] = 3
    df["_pts_scale_candidate"] = df[["xmin", "xmax", "ymin", "ymax"]].gt(1).any(axis=1)
    df = multiply_coordinates_by_page_sizes(df, PAGE_SIZE_ROW)
    out = _maybe_scale_pdf_points_boxes_to_pixels(
        df, PAGE_SIZE_ROW, scale_mask=df.get("_pts_scale_candidate")
    )
    return out


def test_freshly_multiplied_relative_box_not_rescaled():
    """A relative box converted to pixels must stay at pixel scale (not be treated as points)."""
    df = pd.DataFrame([RELATIVE_BOX])
    out = _multiply_with_candidate_mask(df)
    row = out.iloc[0]
    for col, expected in zip(("xmin", "ymin", "xmax", "ymax"), EXPECTED_PX):
        assert float(row[col]) == pytest.approx(expected, rel=1e-3), col


def test_genuine_pdf_points_box_still_scaled_to_pixels():
    """Boxes already in absolute PDF points (no mask) must still be scaled to pixels."""
    pts = pd.DataFrame([{"xmin": 104.0, "ymin": 69.0, "xmax": 145.0, "ymax": 77.0}])
    out = _maybe_scale_pdf_points_boxes_to_pixels(pts, PAGE_SIZE_ROW)
    row = out.iloc[0]
    sx, sy = 2550.0 / 612.0, 3300.0 / 792.0
    assert float(row["xmin"]) == pytest.approx(104.0 * sx, rel=1e-3)
    assert float(row["ymax"]) == pytest.approx(77.0 * sy, rel=1e-3)


def test_mixed_relative_and_points_rows_scale_only_points_rows():
    """With a mask, only rows that were absolute before multiplication get scaled."""
    mix = pd.DataFrame(
        [
            RELATIVE_BOX,
            {"xmin": 104.0, "ymin": 69.0, "xmax": 145.0, "ymax": 77.0},
        ]
    )
    out = _multiply_with_candidate_mask(mix)
    # Both rows must end up at the same pixel position (~433px): the relative row
    # via multiplication, the points row via the points->pixels scaling. Neither must
    # remain at 104 (unscaled points) nor be double-scaled to ~1804.
    for _, row in out.iterrows():
        assert float(row["xmin"]) == pytest.approx(EXPECTED_PX[0], rel=1e-2)
        assert float(row["xmax"]) < 1000  # not rescaled a second time
