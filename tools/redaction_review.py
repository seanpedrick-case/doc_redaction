import ast
import gc
import math
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree.ElementTree import Element, SubElement, tostring

import defusedxml
import defusedxml.ElementTree as defused_etree
import defusedxml.minidom as defused_minidom

# Defuse the standard library XML modules for security
defusedxml.defuse_stdlib()

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import polars as pl
import pymupdf
from gradio_image_annotation_redaction.image_annotator import AnnotatedImageData
from PIL import Image, ImageDraw, ImageFont
from pymupdf import Document, Rect

from tools.config import (
    COMPRESS_REDACTED_PDF,
    CUSTOM_BOX_COLOUR,
    ENABLE_PARALLEL_FILES_APPLY_REDACTIONS,
    ENABLE_REVIEW_CSV_PARALLELISM,
    INPUT_FOLDER,
    MAX_IMAGE_PIXELS,
    MAX_WORKERS,
    OUTPUT_FOLDER,
    PROFILE_REDACTION_APPLY,
    RETURN_PDF_FOR_REVIEW,
    REVIEW_OVERLAY_LABEL_ABBREV_CHARS,
    REVIEW_OVERLAY_LABEL_FONT_PX,
    REVIEW_OVERLAY_MAX_FILE_BYTES,
    REVIEW_OVERLAY_MAX_PIXELS,
    TWO_PASS_REVIEW_PDF_LOW_MEMORY,
    USE_GUI_BOX_COLOURS_FOR_OUTPUTS,
    USE_POLARS_FOR_REVIEW,
)
from tools.file_conversion import (
    convert_annotation_data_to_dataframe,
    convert_annotation_json_to_review_df,
    convert_review_df_to_annotation_json,
    divide_coordinates_by_page_sizes,
    divide_coordinates_by_page_sizes_pl,
    fill_missing_ids,
    is_pdf,
    multiply_coordinates_by_page_sizes,
    process_single_page_for_image_conversion,
    remove_duplicate_images_with_blank_boxes,
    save_pdf_with_or_without_compression,
)
from tools.file_redaction import (
    add_redaction_label_legend,
    define_box_colour,
    draw_rectangle_outline_pattern,
    redact_page_with_pymupdf,
    set_cropbox_safely,
    visualise_ocr_words_bounding_boxes,
)
from tools.helper_functions import (
    _generate_unique_ids,
    detect_file_type,
    get_file_name_without_type,
    get_ocr_visualisation_font_path,
    pymupdf_annot_str,
)
from tools.secure_path_utils import (
    sanitize_filename,
    secure_file_write,
    secure_path_join,
    validate_folder_containment,
    validate_path_safety,
)

# This module receives image paths from Gradio state / request bodies. Treat as untrusted.
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _normalize_untrusted_path_to_abs(path_str: str) -> str:
    """Expand ~ then normalize to an absolute path (no Path.resolve() on untrusted input)."""
    expanded = os.path.expanduser(str(path_str))
    if os.path.isabs(expanded):
        return os.path.normpath(os.path.abspath(expanded))
    return os.path.normpath(os.path.abspath(os.path.join(str(_REPO_ROOT), expanded)))


def _is_under_allowed_roots(candidate_abs: str) -> bool:
    roots = [
        os.path.normpath(os.path.abspath(str(_REPO_ROOT))),
        os.path.normpath(os.path.abspath(os.path.expanduser(str(INPUT_FOLDER)))),
        os.path.normpath(os.path.abspath(os.path.expanduser(str(OUTPUT_FOLDER)))),
    ]
    for root in roots:
        try:
            if os.path.commonpath([candidate_abs, root]) == root:
                return True
        except ValueError:
            # Different drive (Windows) or invalid inputs
            continue
    return False


def _validated_allowed_file_path(path_str: str) -> Optional[str]:
    """Return canonical file path if safe and under allowed roots, else None."""
    if not path_str or not validate_path_safety(path_str):
        return None
    candidate_abs = _normalize_untrusted_path_to_abs(path_str)
    candidate_real = os.path.realpath(candidate_abs)
    if not validate_path_safety(candidate_real):
        return None
    if not _is_under_allowed_roots(candidate_real):
        return None
    try:
        if not Path(candidate_real).is_file():
            return None
    except OSError:
        return None
    return candidate_real


if not MAX_IMAGE_PIXELS:
    Image.MAX_IMAGE_PIXELS = None

# Chunked review CSV: minimum number of pages to enable parallel annotation->DF build
REVIEW_CSV_PARALLEL_MIN_PAGES = 20
# Pages per chunk when building review DF from annotations in parallel
REVIEW_CSV_PAGES_PER_CHUNK = 15


def _concat_frames_without_all_na_warning(
    dfs: List[pd.DataFrame], *, ignore_index: bool = True
) -> pd.DataFrame:
    """
    Vertically concat frames while avoiding pandas FutureWarning about concat dtype
    rules when some inputs have all-NA columns (pandas >= 2.2).

    Skips void frames (no rows and no columns). For 0-row frames that still define
    columns, does not run dropna(axis=1): on empty DataFrames that would remove
    every column.
    """
    usable = [df for df in dfs if not df.empty or len(df.columns) > 0]
    if not usable:
        return pd.DataFrame()
    # No concat → no dtype FutureWarning; keep a single frame unchanged.
    if len(usable) == 1:
        return usable[0].copy()

    union_cols = list(dict.fromkeys(c for df in usable for c in df.columns))

    def _strip_all_na_columns(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df.copy()
        return df.dropna(axis=1, how="all")

    cleaned = [_strip_all_na_columns(df) for df in usable]
    return pd.concat(cleaned, ignore_index=ignore_index).reindex(columns=union_cols)


def _coerce_page_series(series: pd.Series) -> pd.Series:
    """Normalise page numbers to nullable int, accepting str/int/float."""
    return pd.to_numeric(series, errors="coerce").round().astype("Int64")


def _page_equals(series: pd.Series, page) -> pd.Series:
    """Element-wise page equality that treats ``"1"`` and ``1`` as the same page."""
    page_num = pd.to_numeric(page, errors="coerce")
    if pd.isna(page_num):
        return pd.Series(False, index=series.index)
    return _coerce_page_series(series) == int(round(float(page_num)))


def _coerce_select_cell_int(value, default=pd.NA):
    """Coerce a Gradio table cell to a nullable int.

    Dataframe values round-trip through the frontend as JSON, so a column with
    any missing cell is rebuilt as float64: ``3`` arrives as ``3.0`` and a
    missing cell as ``None``/``NaN``. ``int(None)`` and ``int(float("nan"))``
    raise, so coerce via ``pd.to_numeric`` and fall back to ``default`` when
    the cell is missing or non-numeric.
    """
    num = pd.to_numeric(value, errors="coerce")
    if pd.isna(num):
        return default
    return int(round(float(num)))


def _ensure_numeric_columns(
    df: pd.DataFrame,
    columns: List[str],
    *,
    integer: bool = False,
) -> pd.DataFrame:
    """Column-assign numeric dtypes so later ``.loc`` writes do not hit StringDtype.

    ``df.loc[mask, col] = floats`` raises TypeError on pandas 3 when ``col`` is
    ``str``. Assigning with ``df[col] = pd.to_numeric(...)`` changes the dtype.
    """
    for col in columns:
        if col not in df.columns:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if integer:
            df[col] = numeric.round().astype("Int64")
        else:
            df[col] = numeric.astype("float64")
    return df


def _annotation_records_from_review_df(
    df: pd.DataFrame, columns: List[str]
) -> List[dict]:
    """Convert review rows to annotator box dicts with PyMuPDF-safe string fields.

    Duplicate-page whole-page rows often have missing ``text``, which pandas
    stores as NaN. ``DataFrame.to_dict`` would leave that as float NaN.
    """
    frame = df.loc[:, [c for c in columns if c in df.columns]].copy()
    for col in ("text", "label", "id"):
        if col not in frame.columns:
            continue
        frame[col] = frame[col].map(lambda v: pymupdf_annot_str(v))
    return frame.to_dict(orient="records")


def _page_to_image_map(page_sizes: List[Dict]) -> Dict:
    """Map integer page numbers to image paths, ignoring unparseable pages."""
    mapping = {}
    for item in page_sizes or []:
        p = pd.to_numeric(item.get("page"), errors="coerce")
        if pd.notna(p) and "image_path" in item:
            mapping[int(p)] = item["image_path"]
    return mapping


def _align_merge_key_columns(
    left: pd.DataFrame, right: pd.DataFrame, columns: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cast merge-key columns to compatible dtypes on copies of both frames.

    pandas 2.2+/3.0 StringDtype rejects assigning integer Series into ``str``
    columns via ``df.loc[:, cols] = converted``. Reassigning per column (or
    canonicalising both sides) is required so duplicate-detection merges do
    not crash when Gradio/OCR frames store ``page`` as strings while existing
    review rows store it as int. The same mismatch otherwise makes exclude and
    row-highlight merges silently match zero rows.
    """
    left_out = left.copy()
    right_out = right.copy()
    numeric_float_cols = {"xmin", "ymin", "xmax", "ymax"}
    for col in columns:
        if col not in left_out.columns or col not in right_out.columns:
            continue
        left_num = pd.to_numeric(left_out[col], errors="coerce")
        right_num = pd.to_numeric(right_out[col], errors="coerce")
        left_numeric_ok = bool(left_out[col].isna().all() or left_num.notna().all())
        right_numeric_ok = bool(right_out[col].isna().all() or right_num.notna().all())
        if left_numeric_ok and right_numeric_ok:
            if col == "page":
                left_out[col] = left_num.round().astype("Int64")
                right_out[col] = right_num.round().astype("Int64")
            elif col in numeric_float_cols:
                left_out[col] = left_num.astype("float64")
                right_out[col] = right_num.astype("float64")
            else:
                left_out[col] = left_out[col].astype(str)
                right_out[col] = right_out[col].astype(str)
        else:
            left_out[col] = left_out[col].astype(str)
            right_out[col] = right_out[col].astype(str)
    return left_out, right_out


def _ensure_box_colour_string(colour):
    """Ensure colour is a string for gradio_image_annotation_redaction (JS expects .startsWith)."""
    if colour is None:
        return "(0, 0, 0)"
    if isinstance(colour, str):
        return colour
    if isinstance(colour, (tuple, list)) and len(colour) >= 3:
        return f"({int(colour[0])}, {int(colour[1])}, {int(colour[2])})"
    return "(0, 0, 0)"


_ANNOTATOR_BOX_OUTPUT_KEYS = frozenset(
    {"label", "xmin", "ymin", "xmax", "ymax", "color", "id", "text", "page"}
)


def _sanitize_annotator_boxes_for_gradio_output(
    boxes: Optional[List[dict]],
) -> List[dict]:
    """
    Strip client-only keys (e.g. ``scaleFactor``) and ensure coords are valid for
    ``gradio_image_annotation_redaction`` postprocess.
    """
    sanitized: List[dict] = []
    for box in boxes or []:
        if not isinstance(box, dict):
            continue
        try:
            xmin = float(box["xmin"])
            ymin = float(box["ymin"])
            xmax = float(box["xmax"])
            ymax = float(box["ymax"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(np.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
            continue
        clean = {
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
        }
        for key in ("label", "id", "text", "page"):
            if key in box and box[key] is not None:
                clean[key] = box[key]
        if "color" in box and box["color"] is not None:
            clean["color"] = _ensure_box_colour_string(box["color"])
        elif "label" in clean:
            clean["color"] = _ensure_box_colour_string(CUSTOM_BOX_COLOUR)
        if not set(clean.keys()).issubset(_ANNOTATOR_BOX_OUTPUT_KEYS):
            clean = {k: v for k, v in clean.items() if k in _ANNOTATOR_BOX_OUTPUT_KEYS}
        sanitized.append(clean)
    return sanitized


def decrease_page(number: int, all_annotations: dict):
    """
    Decrease page number for review redactions page.
    """
    if not all_annotations:
        raise Warning("No annotator object loaded")

    if number > 1:
        return number - 1, number - 1
    else:
        gr.Info("At first page", duration=5)
        raise gr.Error(
            message="At first page",
            title="At first page...",
            visible=False,
            print_exception=False,
        )


def increase_page(number: int, all_annotations: dict):
    """
    Increase page number for review redactions page.
    """

    if not all_annotations:
        raise Warning("No annotator object loaded")
        # return 1, 1

    max_pages = len(all_annotations)

    if number < max_pages:
        return number + 1, number + 1
    else:
        gr.Info("At last page", duration=5)
        raise gr.Error(
            message="At last page",
            title="At last page...",
            visible=False,
            print_exception=False,
        )


def update_zoom(
    current_zoom_level: int, annotate_current_page: int, decrease: bool = True
):
    if decrease is False:
        if current_zoom_level >= 70:
            current_zoom_level -= 10
    else:
        if current_zoom_level < 110:
            current_zoom_level += 10

    return current_zoom_level, annotate_current_page


def update_dropdown_list_based_on_dataframe(
    df: pd.DataFrame, column: str
) -> List["str"]:
    """
    Gather unique elements from a string pandas Series, then append 'ALL' to the start and return the list.
    """
    if isinstance(df, pd.DataFrame):
        # Check if the Series is empty or all NaN
        if column not in df.columns or df[column].empty or df[column].isna().all():
            return ["ALL"]
        elif column != "page":
            entities = df[column].astype(str).unique().tolist()
            entities_for_drop = sorted(entities)
            entities_for_drop.insert(0, "ALL")
        else:
            # Ensure the column can be converted to int - assumes it is the page column
            try:
                entities = df[column].astype(int).unique()
                entities_for_drop = sorted(entities)
                entities_for_drop = [
                    str(e) for e in entities_for_drop
                ]  # Convert back to string
                entities_for_drop.insert(0, "ALL")
            except ValueError:
                return ["ALL"]  # Handle case where conversion fails

        return entities_for_drop  # Ensure to return the list
    else:
        return ["ALL"]


def get_filtered_recogniser_dataframe_and_dropdowns(
    page_image_annotator_object: AnnotatedImageData,
    recogniser_dataframe_base: pd.DataFrame,
    recogniser_dropdown_value: str,
    text_dropdown_value: str,
    page_dropdown_value: str,
    review_df: pd.DataFrame = list(),
    page_sizes: List[str] = list(),
):
    """
    Create a filtered recogniser dataframe and associated dropdowns based on current information in the image annotator and review data frame.
    """

    recogniser_entities_list = ["Redaction"]
    recogniser_dataframe_out = recogniser_dataframe_base
    pd.DataFrame()
    review_dataframe = review_df

    try:

        review_dataframe = convert_annotation_json_to_review_df(
            page_image_annotator_object, review_df, page_sizes
        )

        recogniser_entities_for_drop = update_dropdown_list_based_on_dataframe(
            review_dataframe, "label"
        )
        recogniser_entities_drop_spec = dict(
            value=recogniser_dropdown_value,
            choices=recogniser_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        )

        # This is the choice list for entities when creating a new redaction box
        recogniser_entities_list = [
            entity
            for entity in recogniser_entities_for_drop.copy()
            if entity != "Redaction" and entity != "ALL"
        ]  # Remove any existing 'Redaction'
        recogniser_entities_list.insert(
            0, "Redaction"
        )  # Add 'Redaction' to the start of the list

        text_entities_for_drop = update_dropdown_list_based_on_dataframe(
            review_dataframe, "text"
        )
        text_entities_drop_spec = dict(
            value=text_dropdown_value,
            choices=text_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        )

        page_entities_for_drop = update_dropdown_list_based_on_dataframe(
            review_dataframe, "page"
        )
        page_entities_drop_spec = dict(
            value=page_dropdown_value,
            choices=page_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        )

        recogniser_dataframe_out = review_dataframe.loc[
            :, ["page", "label", "text", "id"]
        ]

    except Exception as e:
        print("Could not extract recogniser information:", e)
        recogniser_dataframe_out = recogniser_dataframe_base.loc[
            :, ["page", "label", "text", "id"]
        ]

        label_choices = review_dataframe["label"].astype(str).unique().tolist()
        text_choices = review_dataframe["text"].astype(str).unique().tolist()
        page_choices = review_dataframe["page"].astype(str).unique().tolist()

        recogniser_entities_drop_spec = dict(
            value=recogniser_dropdown_value,
            choices=label_choices,
            allow_custom_value=True,
            interactive=True,
        )
        recogniser_entities_list = ["Redaction"]
        text_entities_drop_spec = dict(
            value=text_dropdown_value,
            choices=text_choices,
            allow_custom_value=True,
            interactive=True,
        )
        page_entities_drop_spec = dict(
            value=page_dropdown_value,
            choices=page_choices,
            allow_custom_value=True,
            interactive=True,
        )

    return (
        recogniser_dataframe_out,
        recogniser_dataframe_out,
        recogniser_entities_drop_spec,
        recogniser_entities_list,
        text_entities_drop_spec,
        page_entities_drop_spec,
    )


def update_recogniser_dataframes(
    page_image_annotator_object: AnnotatedImageData,
    recogniser_dataframe_base: pd.DataFrame,
    recogniser_entities_dropdown_value: str = "ALL",
    text_dropdown_value: str = "ALL",
    page_dropdown_value: str = "ALL",
    review_df: pd.DataFrame = list(),
    page_sizes: list[str] = list(),
):
    """
    Update recogniser dataframe information that appears alongside the pdf pages on the review screen.
    """
    recogniser_entities_list = ["Redaction"]
    recogniser_dataframe_out = pd.DataFrame()
    recogniser_dataframe_out_gr = pd.DataFrame()

    # If base recogniser dataframe is empy, need to create it.
    if recogniser_dataframe_base.empty:
        (
            recogniser_dataframe_out_gr,
            recogniser_dataframe_out,
            recogniser_entities_drop_spec,
            recogniser_entities_list,
            text_entities_drop_spec,
            page_entities_drop_spec,
        ) = get_filtered_recogniser_dataframe_and_dropdowns(
            page_image_annotator_object,
            recogniser_dataframe_base,
            recogniser_entities_dropdown_value,
            text_dropdown_value,
            page_dropdown_value,
            review_df,
            page_sizes,
        )
        return (
            recogniser_entities_list,
            recogniser_dataframe_out_gr,
            recogniser_dataframe_out,
            gr.update(**recogniser_entities_drop_spec),
            gr.update(**text_entities_drop_spec),
            gr.update(**page_entities_drop_spec),
        )
    elif recogniser_dataframe_base.iloc[0, 0] == "":
        (
            recogniser_dataframe_out_gr,
            recogniser_dataframe_out,
            recogniser_entities_drop_spec,
            recogniser_entities_list,
            text_entities_drop_spec,
            page_entities_drop_spec,
        ) = get_filtered_recogniser_dataframe_and_dropdowns(
            page_image_annotator_object,
            recogniser_dataframe_base,
            recogniser_entities_dropdown_value,
            text_dropdown_value,
            page_dropdown_value,
            review_df,
            page_sizes,
        )
        return (
            recogniser_entities_list,
            recogniser_dataframe_out_gr,
            recogniser_dataframe_out,
            gr.update(**recogniser_entities_drop_spec),
            gr.update(**text_entities_drop_spec),
            gr.update(**page_entities_drop_spec),
        )
    else:
        (
            recogniser_dataframe_out_gr,
            recogniser_dataframe_out,
            _recogniser_drop_spec,
            recogniser_entities_list,
            _text_drop_spec,
            _page_drop_spec,
        ) = get_filtered_recogniser_dataframe_and_dropdowns(
            page_image_annotator_object,
            recogniser_dataframe_base,
            recogniser_entities_dropdown_value,
            text_dropdown_value,
            page_dropdown_value,
            review_df,
            page_sizes,
        )

        review_dataframe, text_entities_drop, page_entities_drop = (
            update_entities_df_recogniser_entities(
                recogniser_entities_dropdown_value,
                recogniser_dataframe_out,
                page_dropdown_value,
                text_dropdown_value,
            )
        )

        recogniser_dataframe_out_gr = review_dataframe[["page", "label", "text", "id"]]

        recogniser_entities_for_drop = update_dropdown_list_based_on_dataframe(
            recogniser_dataframe_out, "label"
        )

        recogniser_entities_list_base = (
            recogniser_dataframe_out["label"].astype(str).unique().tolist()
        )

        # Recogniser entities list is the list of choices that appear when you make a new redaction box
        recogniser_entities_list = [
            entity for entity in recogniser_entities_list_base if entity != "Redaction"
        ]
        recogniser_entities_list.insert(0, "Redaction")

        return (
            recogniser_entities_list,
            recogniser_dataframe_out_gr,
            recogniser_dataframe_out,
            gr.update(
                value=recogniser_entities_dropdown_value,
                choices=recogniser_entities_for_drop,
                allow_custom_value=True,
                interactive=True,
            ),
            text_entities_drop,
            page_entities_drop,
        )


def undo_last_removal(
    backup_review_state: pd.DataFrame,
    backup_image_annotations_state: list[dict],
    backup_recogniser_entity_dataframe_base: pd.DataFrame,
):

    if backup_image_annotations_state:
        return (
            backup_review_state,
            backup_image_annotations_state,
            backup_recogniser_entity_dataframe_base,
        )
    else:
        raise Warning("No actions have been taken to undo")


def update_annotator_page_from_review_df(
    review_df: pd.DataFrame,
    image_file_paths: List[str],
    page_sizes: List[dict],
    current_image_annotations_state: List[dict],
    current_page_annotator: object,
    selected_recogniser_entity_df_row: pd.DataFrame,
    input_folder: str,
    doc_full_file_name_textbox: str,
) -> Tuple[object, List[dict], int, List[dict], pd.DataFrame, int]:
    """
    Update the visible annotation object and related objects with the latest review file information,
    optimising by processing only the current page's data.

    Args:
        review_df (pd.DataFrame): The DataFrame containing review information for all annotations.
        image_file_paths (List[str]): List of image file paths, one per document page.
        page_sizes (List[dict]): List of dictionaries holding page size metadata (width/height etc) for each page.
        current_image_annotations_state (List[dict]): Annotation state for all pages; typically a list of dicts, one per page.
        current_page_annotator (object): The annotation object for the currently visible page, usually a dict or a custom annotation object.
        selected_recogniser_entity_df_row (pd.DataFrame): DataFrame row of the currently selected recogniser/entity, used to extract current page info.
        input_folder (str): Folder containing input source data.
        doc_full_file_name_textbox (str): The full filename of the document as displayed in the textbox/UI.

    Returns:
        Tuple[object, List[dict], int, List[dict], pd.DataFrame, int]:
            A tuple containing:
                - The updated annotation object for the current page.
                - The updated annotation state for all pages.
                - The current page number being displayed (1-based).
                - The annotation state for all pages after any updates.
                - The possibly updated recogniser/entity DataFrame row.
                - The previous page number to annotate (for navigation/state logic).
    """
    # Assume current_image_annotations_state is List[dict] and current_page_annotator is dict
    out_image_annotations_state: List[dict] = list(
        current_image_annotations_state
    )  # Make a copy to avoid modifying input in place
    out_current_page_annotator: dict = current_page_annotator

    # Get the target page number from the selected row
    # Safely access the page number, handling potential errors or empty DataFrame
    gradio_annotator_current_page_number: int = 1
    annotate_previous_page: int = (
        1  # 1-based; never 0 (index -1 would overwrite the last page)
    )

    if (
        not selected_recogniser_entity_df_row.empty
        and "page" in selected_recogniser_entity_df_row.columns
    ):
        try:
            selected_page = selected_recogniser_entity_df_row["page"].iloc[0]
            gradio_annotator_current_page_number = int(selected_page)
            annotate_previous_page = (
                gradio_annotator_current_page_number  # Store original page number
            )
        except (IndexError, ValueError, TypeError):
            print(
                "Warning: Could not extract valid page number from selected_recogniser_entity_df_row. Defaulting to page 1."
            )
            gradio_annotator_current_page_number = (
                1  # Or 0 depending on 1-based vs 0-based indexing elsewhere
            )

    # Ensure page number is valid and 1-based for external display/logic
    if gradio_annotator_current_page_number <= 0:
        gradio_annotator_current_page_number = 1

    page_max_reported = len(page_sizes)  # len(out_image_annotations_state)
    if gradio_annotator_current_page_number > page_max_reported:
        print("current page is greater than highest page:", page_max_reported)
        gradio_annotator_current_page_number = page_max_reported  # Cap at max pages

    page_num_reported_zero_indexed = gradio_annotator_current_page_number - 1

    # Process page sizes DataFrame early, as it's needed for image path handling and potentially coordinate multiplication
    page_sizes_df = pd.DataFrame(page_sizes)
    if not page_sizes_df.empty:
        # Safely convert page column to numeric and then int
        page_sizes_df["page"] = pd.to_numeric(page_sizes_df["page"], errors="coerce")
        page_sizes_df.dropna(subset=["page"], inplace=True)
        if not page_sizes_df.empty:
            page_sizes_df["page"] = page_sizes_df["page"].astype(int)
        else:
            print("Warning: Page sizes DataFrame became empty after processing.")

    if not review_df.empty:
        # Ensure 'page' column in review_df is comparable to page_num_reported
        if "page" in review_df.columns:
            review_df["page"] = (
                pd.to_numeric(review_df["page"], errors="coerce").fillna(-1).astype(int)
            )

            current_image_path = out_image_annotations_state[
                page_num_reported_zero_indexed
            ]["image"]

            replaced_image_path, page_sizes_df = (
                replace_placeholder_image_with_real_image(
                    doc_full_file_name_textbox,
                    current_image_path,
                    page_sizes_df,
                    gradio_annotator_current_page_number,
                    input_folder,
                )
            )

            # page_sizes_df has been changed - save back to page_sizes_object
            page_sizes = page_sizes_df.to_dict(orient="records")
            review_df.loc[
                review_df["page"] == gradio_annotator_current_page_number, "image"
            ] = replaced_image_path
            images_list = list(page_sizes_df["image_path"])
            images_list[page_num_reported_zero_indexed] = replaced_image_path
            out_image_annotations_state[page_num_reported_zero_indexed][
                "image"
            ] = replaced_image_path

            # ------------------------------------------------------------------
            # Update annotation boxes for ALL pages from review_df (cheap),
            # while only doing image placeholder replacement for the current page.
            # ------------------------------------------------------------------
            expected_annotation_keys = [
                "label",
                "color",
                "xmin",
                "ymin",
                "xmax",
                "ymax",
                "text",
                "id",
            ]

            # Ensure missing columns exist in review_df so downstream conversions are stable.
            for key in expected_annotation_keys:
                if key not in review_df.columns:
                    default_value = (
                        0.0 if key in ["xmin", "ymin", "xmax", "ymax"] else ""
                    )
                    review_df[key] = default_value

            # Ensure coord columns are numeric for ALL pages (prevents TypeError later).
            for coord in ["xmin", "ymin", "xmax", "ymax"]:
                review_df[coord] = (
                    pd.to_numeric(review_df[coord], errors="coerce")
                    .fillna(0.0)
                    .clip(lower=0.0, upper=1.0)
                )

            # Rebuild boxes per page from review_df and page_sizes_df.
            # We assume `out_image_annotations_state` is page-ordered (index i => page i+1).
            if not page_sizes_df.empty and "page" in page_sizes_df.columns:
                max_pages = min(
                    len(out_image_annotations_state), int(page_sizes_df["page"].max())
                )
            else:
                max_pages = len(out_image_annotations_state)

            for page_number in range(1, max_pages + 1):
                page_idx = page_number - 1
                page_review = review_df[review_df["page"] == page_number].copy()
                if page_review.empty:
                    # If a page has no rows in review_df, keep existing boxes as-is.
                    continue

                # Convert to annotator coordinate space for this page.
                try:
                    page_review = multiply_coordinates_by_page_sizes(
                        page_review, page_sizes_df
                    )
                except Exception as e:
                    print(
                        f"Warning: Could not multiply coordinates for page {page_number}: {e}. "
                        "Using unscaled coordinates for this page."
                    )

                page_boxes = _annotation_records_from_review_df(
                    page_review, expected_annotation_keys
                )
                out_image_annotations_state[page_idx]["boxes"] = page_boxes

            # Keep the current page df for downstream logic (if used below).
            current_page_review_df = review_df[
                review_df["page"] == gradio_annotator_current_page_number
            ].copy()
            try:
                current_page_review_df = multiply_coordinates_by_page_sizes(
                    current_page_review_df, page_sizes_df
                )
            except Exception:
                pass

        else:
            print(
                f"Warning: 'page' column not found in review_df. Cannot filter for page {gradio_annotator_current_page_number}. Skipping update from review_df."
            )
            current_page_review_df = pd.DataFrame()  # Empty dataframe if filter fails

        if not current_page_review_df.empty:
            # Convert the current page's review data to annotation list format for *this page*

            current_page_annotations_list = list()
            # Define expected annotation dict keys, including 'image', 'page', coords, 'label', 'text', 'color' etc.
            # Assuming review_df has compatible columns
            expected_annotation_keys = [
                "label",
                "color",
                "xmin",
                "ymin",
                "xmax",
                "ymax",
                "text",
                "id",
            ]  # Add/remove as needed

            # Ensure necessary columns exist in current_page_review_df before converting rows
            for key in expected_annotation_keys:
                if key not in current_page_review_df.columns:
                    # Add missing column with default value. Use 0.0 for coords so
                    # gradio_image_annotation_redaction never receives None/NaN (causes TypeError in preprocess_boxes).
                    default_value = (
                        0.0 if key in ["xmin", "ymin", "xmax", "ymax"] else ""
                    )
                    current_page_review_df[key] = default_value

            # Ensure coord columns have no NaN/None so image_annotator preprocess_boxes doesn't raise TypeError
            for coord in ["xmin", "ymin", "xmax", "ymax"]:
                if coord in current_page_review_df.columns:
                    current_page_review_df[coord] = pd.to_numeric(
                        current_page_review_df[coord], errors="coerce"
                    ).fillna(0.0)

            # Convert filtered DataFrame rows to list of dicts
            # Using .to_dict(orient='records') is efficient for this
            current_page_annotations_list_raw = _annotation_records_from_review_df(
                current_page_review_df, expected_annotation_keys
            )

            current_page_annotations_list = current_page_annotations_list_raw

            # Update the annotations state for the current page
            page_state_entry_found = False
            for i, page_state_entry in enumerate(out_image_annotations_state):
                # Assuming page_state_entry has a 'page' key (1-based)

                from tools.secure_regex_utils import (
                    safe_extract_page_number_from_filename,
                )

                page_no = safe_extract_page_number_from_filename(
                    page_state_entry["image"]
                )
                if page_no is None:
                    page_no = 0

                if (
                    "image" in page_state_entry
                    and page_no == page_num_reported_zero_indexed
                ):
                    # Replace the annotations list for this page with the new list from review_df
                    out_image_annotations_state[i][
                        "boxes"
                    ] = current_page_annotations_list

                    # Update the image path as well, based on review_df if available, or keep existing
                    # Assuming review_df has an 'image' column for this page
                    if (
                        "image" in current_page_review_df.columns
                        and not current_page_review_df.empty
                    ):
                        # Use the image path from the first row of the filtered review_df
                        out_image_annotations_state[i]["image"] = (
                            current_page_review_df["image"].iloc[0]
                        )
                    page_state_entry_found = True
                    break

            if not page_state_entry_found:
                print(
                    f"Warning: Entry for page {gradio_annotator_current_page_number} not found in current_image_annotations_state. Cannot update page annotations."
                )

    # --- Image Path and Page Size Handling ---
    # Get the image path for the current page from the updated state
    current_image_path = None
    if (
        len(out_image_annotations_state) > page_num_reported_zero_indexed
        and "image" in out_image_annotations_state[page_num_reported_zero_indexed]
    ):
        current_image_path = out_image_annotations_state[
            page_num_reported_zero_indexed
        ]["image"]
    else:
        print(
            f"Warning: Could not get image path from state for page index {page_num_reported_zero_indexed}."
        )

    # Replace placeholder image with real image path if needed
    if current_image_path and not page_sizes_df.empty:
        try:
            replaced_image_path, page_sizes_df = (
                replace_placeholder_image_with_real_image(
                    doc_full_file_name_textbox,
                    current_image_path,
                    page_sizes_df,
                    gradio_annotator_current_page_number,
                    input_folder,  # Use 1-based page number
                )
            )

            # Update state and review_df with the potentially replaced image path
            if len(out_image_annotations_state) > page_num_reported_zero_indexed:
                out_image_annotations_state[page_num_reported_zero_indexed][
                    "image"
                ] = replaced_image_path

            if "page" in review_df.columns and "image" in review_df.columns:
                review_df.loc[
                    review_df["page"] == gradio_annotator_current_page_number, "image"
                ] = replaced_image_path

        except Exception as e:
            print(
                f"Error during image path replacement for page {gradio_annotator_current_page_number}: {e}"
            )
    else:
        print(
            f"Warning: Page index {page_num_reported_zero_indexed} out of bounds for all_image_annotations list."
        )

    # Save back page_sizes_df to page_sizes list format
    if not page_sizes_df.empty:
        page_sizes = page_sizes_df.to_dict(orient="records")
    else:
        page_sizes = list()  # Ensure page_sizes is a list if df is empty

    # --- Re-evaluate Coordinate Multiplication and Duplicate Removal ---
    # Let's assume remove_duplicate_images_with_blank_boxes expects the raw list of dicts state format:
    try:
        out_image_annotations_state = remove_duplicate_images_with_blank_boxes(
            out_image_annotations_state
        )
    except Exception as e:
        print(
            f"Error during duplicate removal: {e}. Proceeding without duplicate removal."
        )

    # Select the current page's annotation object from the (potentially updated) state
    if len(out_image_annotations_state) > page_num_reported_zero_indexed:
        out_current_page_annotator = out_image_annotations_state[
            page_num_reported_zero_indexed
        ]
    else:
        print(
            f"Warning: Cannot select current page annotator object for index {page_num_reported_zero_indexed}."
        )
        out_current_page_annotator = {}  # Or None, depending on expected output type

    # Return final page number
    final_page_number_returned = gradio_annotator_current_page_number

    return (
        out_current_page_annotator,
        out_image_annotations_state,
        final_page_number_returned,
        page_sizes,
        review_df,  # review_df might have its 'page' column type changed, keep it as is or revert if necessary
        annotate_previous_page,
    )  # The original page number from selected_recogniser_entity_df_row


def update_annotator_page_state_from_review_df(
    review_df: pd.DataFrame,
    image_file_paths: List[str],
    page_sizes: List[dict],
    current_image_annotations_state: List[dict],
    current_page_annotator: object,
    selected_recogniser_entity_df_row: pd.DataFrame,
    input_folder: str,
    doc_full_file_name_textbox: str,
):
    """Sync annotation state from review_df without pushing the visible annotator (push separately)."""
    (
        _page_annotator,
        state,
        page_num,
        page_sizes_out,
        review_df_out,
        prev_page,
    ) = update_annotator_page_from_review_df(
        review_df,
        image_file_paths,
        page_sizes,
        current_image_annotations_state,
        current_page_annotator,
        selected_recogniser_entity_df_row,
        input_folder,
        doc_full_file_name_textbox,
    )
    return (
        gr.skip(),
        state,
        page_num,
        page_sizes_out,
        review_df_out,
        prev_page,
    )


def _merge_horizontally_adjacent_boxes(
    df: pd.DataFrame,
    x_merge_threshold: float = 0.02,
    y_merge_threshold: float = 0.01,
) -> pd.DataFrame:
    """
    Merges horizontally adjacent bounding boxes within the same visual line.

    Only merges boxes that are on the same visual line (similar y position),
    so that merged boxes do not span multiple lines and get incorrect ymax
    (e.g. 1.0 when the OCR "line" field is shared across the page).

    Args:
        df (pd.DataFrame): DataFrame containing annotation boxes with columns
                           like 'page', 'line', 'xmin', 'xmax', 'ymin', 'ymax', etc.
        x_merge_threshold (float): The maximum gap on the x-axis (normalised 0-1)
                                   to consider two boxes as adjacent.
        y_merge_threshold (float): The maximum vertical distance (normalised 0-1)
                                   to consider two boxes on the same visual line.

    Returns:
        pd.DataFrame: A new DataFrame with adjacent boxes merged.
    """
    if df.empty:
        return df

    df = df.copy()
    if "page" in df.columns:
        df["page"] = _coerce_page_series(df["page"])
    df = _ensure_numeric_columns(df, ["xmin", "ymin", "xmax", "ymax"])
    if "line" in df.columns:
        df["line"] = pd.to_numeric(df["line"], errors="coerce")

    # 1. Sort by page, then by vertical position (ymin) then horizontal (xmin)
    #    so that we compare consecutive words on the same visual line.
    df_sorted = df.sort_values(by=["page", "line", "xmin"]).copy()

    # 2. Identify groups of boxes to merge using shift() and cumsum()
    # Get properties of the 'previous' box in the sorted list
    prev_xmax = df_sorted["xmax"].shift(1)
    prev_page = df_sorted["page"].shift(1)
    prev_line = df_sorted["line"].shift(1)

    # Same text line
    same_visual_line = (df_sorted["page"] == prev_page) & (
        df_sorted["line"] == prev_line
    )

    # A box should be merged with the previous one if it's on the same page,
    # same visual line (similar y), and the horizontal gap is within threshold.
    is_adjacent = same_visual_line & (
        df_sorted["xmin"] - prev_xmax <= x_merge_threshold
    )

    # A new group starts wherever a box is NOT adjacent to the previous one.
    # cumsum() on this boolean series creates a unique ID for each group.
    df_sorted["merge_group"] = (~is_adjacent).cumsum()

    # 3. Aggregate each group into a single bounding box
    # Define how to aggregate each column
    agg_funcs = {
        "xmin": "min",
        "ymin": "min",  # To get the highest point of the combined box
        "xmax": "max",
        "ymax": "max",  # To ensure we cover all text
        "text": lambda s: " ".join(s.astype(str)),  # Join the text
        # Carry over the first value for columns that are constant within a group
        "page": "first",
        "line": "first",
        "image": "first",
        "label": "first",
        "color": "first",
    }

    merged_df = df_sorted.groupby("merge_group").agg(agg_funcs).reset_index(drop=True)

    return merged_df


def get_and_merge_current_page_annotations(
    page_sizes: List[Dict],
    annotate_current_page: int,
    existing_annotations_list: List[Dict],
    existing_annotations_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Function to extract and merge annotations for the current page
    into the main existing_annotations_df.
    """
    current_page_image = page_sizes[annotate_current_page - 1]["image_path"]

    existing_annotations_current_page = [
        item
        for item in existing_annotations_list
        if item["image"] == current_page_image
    ]

    current_page_annotations_df = convert_annotation_data_to_dataframe(
        existing_annotations_current_page
    )

    # Concatenate and clean, ensuring no duplicates and sorted order.
    # Deduplicate only by non-null id: pandas treats NaN==NaN in drop_duplicates(subset=["id"]),
    # which would collapse all rows with missing id to one and drop annotations on other pages.
    dfs_to_concat = [
        df
        for df in [existing_annotations_df, current_page_annotations_df]
        if not df.empty
    ]
    if dfs_to_concat:
        combined = _concat_frames_without_all_na_warning(
            dfs_to_concat, ignore_index=True
        )
        if "page" in combined.columns:
            combined["page"] = _coerce_page_series(combined["page"])
        combined = _ensure_numeric_columns(combined, ["xmin", "ymin", "xmax", "ymax"])
        if "id" in combined.columns:
            has_id = combined["id"].notna()
            if has_id.any():
                deduped = combined.loc[has_id].drop_duplicates(
                    subset=["id"], keep="first"
                )
                no_id = combined.loc[~has_id]
                parts = [p for p in [no_id, deduped] if not p.empty]
                if len(parts) == 1:
                    updated_df = parts[0].sort_values(by=["page", "xmin", "ymin"])
                else:
                    updated_df = _concat_frames_without_all_na_warning(
                        parts, ignore_index=True
                    ).sort_values(by=["page", "xmin", "ymin"])
            else:
                updated_df = combined.sort_values(by=["page", "xmin", "ymin"])
        else:
            updated_df = combined.sort_values(by=["page", "xmin", "ymin"])
    else:
        # Return empty DataFrame with expected columns from convert_annotation_data_to_dataframe
        updated_df = pd.DataFrame(
            columns=[
                "image",
                "page",
                "label",
                "color",
                "xmin",
                "xmax",
                "ymin",
                "ymax",
                "text",
                "id",
            ]
        )

    # Ensure no box spans to the very bottom (ymax == 1); cap ymax to just below 1
    # so that unmerged boxes (e.g. from OCR with line shared across page) don't get ymax=1.
    if (
        not updated_df.empty
        and "ymax" in updated_df.columns
        and "ymin" in updated_df.columns
    ):
        coord_cols = [
            col for col in ["xmin", "xmax", "ymin", "ymax"] if col in updated_df.columns
        ]
        updated_df = _ensure_numeric_columns(updated_df, coord_cols)
        ymax_cap = 1.0
        ymax_vals = updated_df["ymax"]
        # Only cap rows already in relative (0-1) space. Clipping an absolute pixel
        # row to 1.0 would push ymax below ymin, collapsing the box to zero height
        # and making it invisible in the annotator.
        is_relative = pd.Series(True, index=updated_df.index)
        for col in coord_cols:
            if col != "ymax":
                is_relative &= updated_df[col] <= 1
        need_cap = is_relative & (ymax_vals >= 1.0)
        if need_cap.any():
            updated_df = updated_df.copy()
            updated_df.loc[need_cap, "ymax"] = ymax_vals.loc[need_cap].clip(
                upper=ymax_cap
            )
            # Keep box valid: ymax must remain > ymin
            ymin_vals = updated_df.loc[need_cap, "ymin"]
            invalid = updated_df.loc[need_cap, "ymax"].values <= ymin_vals.values
            if invalid.any():
                idx = updated_df.index[need_cap][invalid]
                updated_df.loc[idx, "ymax"] = updated_df.loc[idx, "ymin"] + 1e-6

    return updated_df


def create_annotation_objects_from_filtered_ocr_results_with_words(
    filtered_ocr_results_with_words_df: pd.DataFrame,
    ocr_results_with_words_df_base: pd.DataFrame,
    page_sizes: List[Dict],
    existing_annotations_df: pd.DataFrame,
    existing_annotations_list: List[Dict],
    existing_recogniser_entity_df: pd.DataFrame,
    redaction_label: str = "Redaction",
    colour_label: str = str(CUSTOM_BOX_COLOUR),
    annotate_current_page: int = 1,
    progress: gr.Progress = gr.Progress(),
) -> Tuple[
    List[Dict], List[Dict], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """
    This function processes filtered OCR results with words to create new annotation objects. It merges these new annotations with existing ones, ensuring that horizontally adjacent boxes are combined for cleaner redactions. The function also updates the existing recogniser entity DataFrame and returns the updated annotations in both DataFrame and list-of-dicts formats.

    Args:
        filtered_ocr_results_with_words_df (pd.DataFrame): A DataFrame containing filtered OCR results with words.
        ocr_results_with_words_df_base (pd.DataFrame): The base DataFrame of OCR results with words.
        page_sizes (List[Dict]): A list of dictionaries containing page sizes.
        existing_annotations_df (pd.DataFrame): A DataFrame of existing annotations.
        existing_annotations_list (List[Dict]): A list of dictionaries representing existing annotations.
        existing_recogniser_entity_df (pd.DataFrame): A DataFrame of existing recogniser entities.
        progress (gr.Progress, optional): A progress tracker. Defaults to gr.Progress(track_tqdm=True).

    Returns:
        Tuple[List[Dict], List[Dict], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]: A tuple containing the updated annotations list, updated existing annotations list, updated annotations DataFrame, updated existing annotations DataFrame, updated recogniser entity DataFrame, and the original existing recogniser entity DataFrame.
    """

    existing_annotations_df = get_and_merge_current_page_annotations(
        page_sizes,
        annotate_current_page,
        existing_annotations_list,
        existing_annotations_df,
    )

    # Validate colour_label: must be a 3-number tuple string (0-255), or tuple/list, or hex string
    # If invalid, fallback to '(0, 0, 0)' as requested
    fallback_colour = str(CUSTOM_BOX_COLOUR)
    colour_label = str(colour_label)

    def _parse_hex_to_rgb(s: str):
        """Parse #RGB, #RRGGBB, RGB or RRGGBB to (r, g, b) or None."""
        s = s.strip()
        if s.startswith("#"):
            s = s[1:].strip()
        if len(s) not in (3, 6):
            return None
        if not all(c in "0123456789aAbBcCdDeEfF" for c in s):
            return None
        try:
            if len(s) == 3:
                r_val = int(s[0] * 2, 16)
                g_val = int(s[1] * 2, 16)
                b_val = int(s[2] * 2, 16)
            else:
                r_val = int(s[0:2], 16)
                g_val = int(s[2:4], 16)
                b_val = int(s[4:6], 16)
            return (r_val, g_val, b_val)
        except ValueError:
            return None

    def _parse_rgba_to_rgb(s: str):
        """Parse rgba(r, g, b, a) to (r, g, b) in 0-255, or None. Handles 0-1 and 0-255 RGB."""
        s = s.strip()
        if len(s) > 120:
            return None
        if not s.lower().startswith("rgba(") or ")" not in s:
            return None
        match = re.match(
            r"rgba\s*\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*[\d.]+\s*\)",
            s,
            re.IGNORECASE,
        )
        if not match:
            return None
        try:
            r_val = float(match.group(1))
            g_val = float(match.group(2))
            b_val = float(match.group(3))
            if max(r_val, g_val, b_val) > 1:
                r_val, g_val, b_val = (
                    int(round(r_val)),
                    int(round(g_val)),
                    int(round(b_val)),
                )
            else:
                r_val = int(round(r_val * 255))
                g_val = int(round(g_val * 255))
                b_val = int(round(b_val * 255))
            if 0 <= r_val <= 255 and 0 <= g_val <= 255 and 0 <= b_val <= 255:
                return (r_val, g_val, b_val)
        except (ValueError, TypeError):
            pass
        return None

    try:
        valid = False
        if isinstance(colour_label, str):
            label_str = colour_label.strip()
            from tools.secure_regex_utils import safe_extract_rgb_values

            rgb_values = safe_extract_rgb_values(label_str)
            if not rgb_values:
                rgb_values = _parse_hex_to_rgb(label_str)
            if not rgb_values:
                rgb_values = _parse_rgba_to_rgb(label_str)
            if rgb_values:
                r_val, g_val, b_val = rgb_values
                if 0 <= r_val <= 255 and 0 <= g_val <= 255 and 0 <= b_val <= 255:
                    colour_label = f"({r_val}, {g_val}, {b_val})"
                    valid = True
        elif isinstance(colour_label, (tuple, list)) and len(colour_label) == 3:
            r_val, g_val, b_val = colour_label
            if all(isinstance(v, int) for v in (r_val, g_val, b_val)) and all(
                0 <= v <= 255 for v in (r_val, g_val, b_val)
            ):
                colour_label = f"({r_val}, {g_val}, {b_val})"
                valid = True
        if not valid:
            colour_label = fallback_colour
    except Exception:
        colour_label = fallback_colour

    progress(0.2, desc="Identifying new redactions to add")
    print("Identifying new redactions to add")
    if filtered_ocr_results_with_words_df.empty:
        print("No new annotations to add.")
        updated_annotations_df = existing_annotations_df.copy()
    else:
        # Assuming index relationship holds for fast lookup. The index column can
        # arrive as float64 after the Gradio JSON round-trip (any missing cell in
        # the column forces float64), so coerce to nullable int and drop rows
        # that cannot be located in the base dataframe.
        filtered_ocr_results_with_words_df = filtered_ocr_results_with_words_df.copy()
        _ensure_numeric_columns(
            filtered_ocr_results_with_words_df, ["index"], integer=True
        )
        filtered_ocr_results_with_words_df = filtered_ocr_results_with_words_df.loc[
            filtered_ocr_results_with_words_df["index"].notna()
        ]
        filtered_ocr_results_with_words_df.index = filtered_ocr_results_with_words_df[
            "index"
        ].astype("int64")
        new_annotations_df = ocr_results_with_words_df_base.loc[
            filtered_ocr_results_with_words_df.index
        ].copy()

        if new_annotations_df.empty:
            print("No new annotations to add.")
            updated_annotations_df = existing_annotations_df.copy()
        else:
            page_to_image_map = _page_to_image_map(page_sizes)

            # Prepare the initial new annotations DataFrame
            new_annotations_df = new_annotations_df.assign(
                label=redaction_label,
                color=colour_label,
            ).rename(
                columns={
                    "word_x0": "xmin",
                    "word_y0": "ymin",
                    "word_x1": "xmax",
                    "word_y1": "ymax",
                    "word_text": "text",
                }
            )
            if "page" in new_annotations_df.columns:
                new_annotations_df["page"] = _coerce_page_series(
                    new_annotations_df["page"]
                )
            new_annotations_df = _ensure_numeric_columns(
                new_annotations_df, ["xmin", "ymin", "xmax", "ymax"]
            )
            new_annotations_df["image"] = new_annotations_df["page"].map(
                page_to_image_map
            )

            # Clip box to line-level bounds (all four coordinates) when available
            _eps = 1e-6
            line_cols = ["line_x0", "line_x1", "line_y0", "line_y1"]
            has_line = all(c in new_annotations_df.columns for c in line_cols)
            if has_line:
                ymax_fallback = 1.0 - _eps
                lx0 = pd.to_numeric(new_annotations_df["line_x0"], errors="coerce")
                lx1 = pd.to_numeric(new_annotations_df["line_x1"], errors="coerce")
                ly0 = pd.to_numeric(new_annotations_df["line_y0"], errors="coerce")
                ly1 = pd.to_numeric(new_annotations_df["line_y1"], errors="coerce")
                valid = (
                    lx0.notna()
                    & lx1.notna()
                    & ly0.notna()
                    & ly1.notna()
                    & (lx0 >= 0)
                    & (lx1 <= 1)
                    & (ly0 >= 0)
                    & (ly1 <= 1)
                    & (lx0 < lx1)
                    & (ly0 < ly1)
                )
                if valid.any():
                    new_annotations_df = new_annotations_df.copy()
                    ly1_safe = ly1.where(ly1 < 1).fillna(ymax_fallback)
                    new_annotations_df.loc[valid, "xmin"] = pd.to_numeric(
                        new_annotations_df.loc[valid, "xmin"], errors="coerce"
                    ).clip(lower=lx0.loc[valid])
                    new_annotations_df.loc[valid, "xmax"] = pd.to_numeric(
                        new_annotations_df.loc[valid, "xmax"], errors="coerce"
                    ).clip(upper=lx1.loc[valid])
                    new_annotations_df.loc[valid, "ymin"] = pd.to_numeric(
                        new_annotations_df.loc[valid, "ymin"], errors="coerce"
                    ).clip(lower=ly0.loc[valid])
                    new_annotations_df.loc[valid, "ymax"] = pd.to_numeric(
                        new_annotations_df.loc[valid, "ymax"], errors="coerce"
                    ).clip(upper=ly1_safe.loc[valid])
                    # Ensure valid box
                    xinv = (
                        new_annotations_df.loc[valid, "xmin"]
                        >= new_annotations_df.loc[valid, "xmax"]
                    )
                    yinv = (
                        new_annotations_df.loc[valid, "ymin"]
                        >= new_annotations_df.loc[valid, "ymax"]
                    )
                    if xinv.any():
                        idx = new_annotations_df.index[valid][xinv]
                        mid = (
                            pd.to_numeric(
                                new_annotations_df.loc[idx, "xmin"], errors="coerce"
                            )
                            + pd.to_numeric(
                                new_annotations_df.loc[idx, "xmax"], errors="coerce"
                            )
                        ) / 2
                        new_annotations_df.loc[idx, "xmin"] = (mid - _eps).clip(0, 1)
                        new_annotations_df.loc[idx, "xmax"] = (mid + _eps).clip(0, 1)
                    if yinv.any():
                        idx = new_annotations_df.index[valid][yinv]
                        mid = (
                            pd.to_numeric(
                                new_annotations_df.loc[idx, "ymin"], errors="coerce"
                            )
                            + pd.to_numeric(
                                new_annotations_df.loc[idx, "ymax"], errors="coerce"
                            )
                        ) / 2
                        new_annotations_df.loc[idx, "ymin"] = (mid - _eps).clip(0, 1)
                        new_annotations_df.loc[idx, "ymax"] = (mid + _eps).clip(0, 1)
            else:
                # No line bounds: cap ymax only so no box spans to bottom
                ymax_vals = pd.to_numeric(new_annotations_df["ymax"], errors="coerce")
                need_cap = ymax_vals >= 1.0
                if need_cap.any():
                    new_annotations_df = new_annotations_df.copy()
                    new_annotations_df.loc[need_cap, "ymax"] = ymax_vals.loc[
                        need_cap
                    ].clip(upper=1.0 - _eps)
                    ymin_vals = pd.to_numeric(
                        new_annotations_df.loc[need_cap, "ymin"], errors="coerce"
                    )
                    invalid = (
                        new_annotations_df.loc[need_cap, "ymax"].values
                        <= ymin_vals.values
                    )
                    if invalid.any():
                        idx = new_annotations_df.index[need_cap][invalid]
                        new_annotations_df.loc[idx, "ymax"] = (
                            pd.to_numeric(
                                new_annotations_df.loc[idx, "ymin"], errors="coerce"
                            )
                            + _eps
                        )

            progress(0.3, desc="Checking for adjacent annotations to merge...")
            new_annotations_df = _merge_horizontally_adjacent_boxes(new_annotations_df)

            progress(0.4, desc="Creating new redaction IDs...")
            existing_ids = (
                set(existing_annotations_df["id"].dropna())
                if "id" in existing_annotations_df.columns
                else set()
            )
            num_new_ids = len(new_annotations_df)
            new_id_list = _generate_unique_ids(num_new_ids, existing_ids)
            new_annotations_df["id"] = new_id_list

            annotation_cols = [
                "image",
                "page",
                "label",
                "color",
                "xmin",
                "ymin",
                "xmax",
                "ymax",
                "text",
                "id",
            ]
            new_annotations_df = new_annotations_df[annotation_cols]

            key_cols = ["page", "label", "xmin", "ymin", "xmax", "ymax", "text"]

            progress(0.5, desc="Checking for duplicate redactions")

            if existing_annotations_df.empty or not all(
                col in existing_annotations_df.columns for col in key_cols
            ):
                unique_new_df = new_annotations_df
            else:
                # Align dtypes without loc-assignment into StringDtype columns
                # (pandas 3 raises TypeError: Invalid value int64 for dtype 'str').
                aligned_new, aligned_existing_keys = _align_merge_key_columns(
                    new_annotations_df,
                    existing_annotations_df[key_cols].drop_duplicates(),
                    key_cols,
                )

                # Do not add duplicate redactions
                merged = pd.merge(
                    aligned_new,
                    aligned_existing_keys,
                    on=key_cols,
                    how="left",
                    indicator=True,
                )
                unique_new_df = merged[merged["_merge"] == "left_only"].drop(
                    columns=["_merge"]
                )

            print(f"Found {len(unique_new_df)} new unique annotations to add.")
            gr.Info(f"Found {len(unique_new_df)} new unique annotations to add.")
            # Filter out empty DataFrames before concatenation to avoid FutureWarning
            dfs_to_concat = [
                df for df in [existing_annotations_df, unique_new_df] if not df.empty
            ]
            if dfs_to_concat:
                updated_annotations_df = _concat_frames_without_all_na_warning(
                    dfs_to_concat, ignore_index=True
                )
            else:
                # Return empty DataFrame with expected columns matching existing_annotations_df structure
                updated_annotations_df = pd.DataFrame(
                    columns=[
                        "image",
                        "page",
                        "label",
                        "color",
                        "xmin",
                        "xmax",
                        "ymin",
                        "ymax",
                        "text",
                        "id",
                    ]
                )

    # --- Part 4: Convert final DataFrame to list-of-dicts ---
    updated_recogniser_entity_df = pd.DataFrame()
    if not updated_annotations_df.empty:
        updated_recogniser_entity_df = updated_annotations_df[
            ["page", "label", "text", "id"]
        ]

    if not page_sizes:
        print("Warning: page_sizes is empty. No pages to process.")
        return (
            [],
            existing_annotations_list,
            pd.DataFrame(),
            existing_annotations_df,
            pd.DataFrame(),
            existing_recogniser_entity_df,
        )

    # Always derive image paths from page using current page_sizes, so that
    # updated_annotations_df never has None/missing image when page is valid
    # (e.g. after copy from existing_annotations_df or concat with unique_new_df).

    all_pages_df = pd.DataFrame(page_sizes).rename(columns={"image_path": "image"})

    # Join image paths to updated_annotations_df based on page number
    # Drop image column from updated_annotations_df
    updated_annotations_df = updated_annotations_df.drop(columns=["image"])

    # set page to number
    updated_annotations_df["page"] = updated_annotations_df["page"].astype(int)
    all_pages_df["page"] = all_pages_df["page"].astype(int)

    updated_annotations_df = pd.merge(
        updated_annotations_df, all_pages_df[["page", "image"]], on="page", how="left"
    )

    if not updated_annotations_df.empty and "page" in updated_annotations_df.columns:
        missing_image = updated_annotations_df["image"].isna()
        if missing_image.any():
            n_missing = missing_image.sum()
            print(
                f"Warning: {n_missing} annotation(s) have page not in page_sizes; "
                "they will not appear in output. Dropping them from updated_annotations_df."
            )
            updated_annotations_df = updated_annotations_df.loc[~missing_image].copy()
        # Keep recogniser entity in sync with possibly trimmed annotations
        if not updated_annotations_df.empty:
            updated_recogniser_entity_df = updated_annotations_df[
                ["page", "label", "text", "id"]
            ]
        else:
            updated_recogniser_entity_df = pd.DataFrame()

    if not updated_annotations_df.empty:
        merged_df = pd.merge(
            all_pages_df[["image"]], updated_annotations_df, on="image", how="left"
        )
    else:
        merged_df = all_pages_df[["image"]]

    # 1. Get the list of image paths in the exact order they appear in page_sizes.
    #    all_pages_df was created from page_sizes, so it preserves this order.
    image_order = all_pages_df["image"].tolist()

    # 2. Convert the 'image' column to a special 'Categorical' type.
    #    This tells pandas that this column has a custom, non-alphabetical order.
    merged_df["image"] = pd.Categorical(
        merged_df["image"], categories=image_order, ordered=True
    )

    # 3. Sort the DataFrame based on this new custom order.
    merged_df = merged_df.sort_values("image")

    final_annotations_list = list()
    box_cols = ["label", "color", "xmin", "ymin", "xmax", "ymax", "text", "id"]

    # Process each (image_path, group) in parallel; preserve order via index.
    group_items = [
        (i, image_path, group)
        for i, (image_path, group) in enumerate(
            merged_df.groupby("image", sort=False, observed=False)
        )
    ]

    def _process_one_group(item):
        _i, _image_path, _group = item
        if pd.isna(_group.iloc[0].get("id")):
            _boxes = list()
        else:
            _valid_box_cols = [col for col in box_cols if col in _group.columns]
            _sorted_group = _group.sort_values(by=["ymin", "xmin"]).copy()
            # Ensure coord columns have no NaN so image_annotator preprocess_boxes doesn't raise TypeError
            for coord in ["xmin", "ymin", "xmax", "ymax"]:
                if coord in _sorted_group.columns:
                    _sorted_group[coord] = pd.to_numeric(
                        _sorted_group[coord], errors="coerce"
                    ).fillna(0.0)
            _boxes = _sorted_group[_valid_box_cols].to_dict("records")
        return (_i, {"image": _image_path, "boxes": _boxes})

    if group_items:
        n_groups = len(group_items)
        max_workers = min(MAX_WORKERS, n_groups)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            ordered_results = sorted(
                executor.map(_process_one_group, group_items), key=lambda x: x[0]
            )
        final_annotations_list = [r[1] for r in ordered_results]

    progress(1.0, desc="Completed annotation processing")

    return (
        final_annotations_list,
        existing_annotations_list,
        updated_annotations_df,
        existing_annotations_df,
        updated_recogniser_entity_df,
        existing_recogniser_entity_df,
    )


def exclude_selected_items_from_redaction(
    review_df: pd.DataFrame,
    selected_rows_df: pd.DataFrame,
    image_file_paths: List[str],
    page_sizes: List[dict],
    image_annotations_state: dict,
    recogniser_entity_dataframe_base: pd.DataFrame,
):
    """
    Remove selected items from the review dataframe from the annotation object and review dataframe.
    """

    backup_review_state = review_df
    backup_image_annotations_state = image_annotations_state
    backup_recogniser_entity_dataframe_base = recogniser_entity_dataframe_base

    if not selected_rows_df.empty and not review_df.empty:
        use_id = (
            "id" in selected_rows_df.columns
            and "id" in review_df.columns
            and not selected_rows_df["id"].isnull().all()
            and not review_df["id"].isnull().all()
        )

        selected_merge_cols = ["id"] if use_id else ["label", "page", "text"]

        # Subset and drop duplicates from selected_rows_df
        selected_subset = selected_rows_df[selected_merge_cols].drop_duplicates(
            subset=selected_merge_cols
        )

        aligned_review, aligned_selected = _align_merge_key_columns(
            review_df, selected_subset, selected_merge_cols
        )

        # Perform anti-join using merge with indicator
        merged_df = aligned_review.merge(
            aligned_selected, on=selected_merge_cols, how="left", indicator=True
        )
        out_review_df = merged_df[merged_df["_merge"] == "left_only"].drop(
            columns=["_merge"]
        )

        out_image_annotations_state = convert_review_df_to_annotation_json(
            out_review_df, image_file_paths, page_sizes
        )

        out_recogniser_entity_dataframe_base = out_review_df[
            ["page", "label", "text", "id"]
        ]

    # Either there is nothing left in the selection dataframe, or the review dataframe
    else:
        out_review_df = review_df
        out_recogniser_entity_dataframe_base = recogniser_entity_dataframe_base
        out_image_annotations_state = image_annotations_state

    return (
        out_review_df,
        out_image_annotations_state,
        out_recogniser_entity_dataframe_base,
        backup_review_state,
        backup_image_annotations_state,
        backup_recogniser_entity_dataframe_base,
    )


def replace_annotator_object_img_np_array_with_page_sizes_image_path(
    all_image_annotations: List[dict],
    page_image_annotator_object: AnnotatedImageData,
    page_sizes: List[dict],
    page: int,
    page_sizes_df: pd.DataFrame = None,
):
    """
    Check if the image value in an AnnotatedImageData dict is a placeholder or np.array. If either of these, replace the value with the file path of the image that is hopefully already loaded into the app related to this page.
    """
    page_zero_index = page - 1

    _existing_img_str = str(all_image_annotations[page_zero_index].get("image", ""))
    _current_img_str = str(page_image_annotator_object.get("image", ""))
    if (
        isinstance(all_image_annotations[page_zero_index]["image"], np.ndarray)
        or ("placeholder" in _existing_img_str)
        or ("placeholder" in _current_img_str)
        or isinstance(page_image_annotator_object.get("image"), np.ndarray)
    ):
        if page_sizes_df is None or page_sizes_df.empty:
            page_sizes_df = pd.DataFrame(page_sizes)
        if not page_sizes_df.empty and "page" in page_sizes_df.columns:
            page_sizes_df["page"] = pd.to_numeric(
                page_sizes_df["page"], errors="coerce"
            )

        matching_paths = np.array([])
        if (
            not page_sizes_df.empty
            and "page" in page_sizes_df.columns
            and "image_path" in page_sizes_df.columns
        ):
            matching_paths = page_sizes_df.loc[
                _page_equals(page_sizes_df["page"], page), "image_path"
            ].unique()

        if matching_paths.size > 0:
            image_path = matching_paths[0]
            page_image_annotator_object["image"] = image_path
            all_image_annotations[page_zero_index]["image"] = image_path
        else:
            print(f"No image path found for page {page}.")

    return page_image_annotator_object, all_image_annotations


def _needs_on_demand_page_image(image_value: object) -> bool:
    """
    Return True if the given annotator image value is a placeholder-like string or
    a missing file path. This keeps review behavior robust across placeholder naming
    conventions and avoids relying on strict prefixes.
    """
    if not isinstance(image_value, str) or not image_value:
        return False
    if "placeholder" in image_value:
        return True
    # Also treat missing local paths as needing a render, even if they don't contain
    # the placeholder token (e.g. stale paths after moving folders).
    try:
        return not os.path.exists(image_value)
    except Exception:
        return True


def _ensure_page_image_dims_in_page_sizes_df(
    page_sizes_df: pd.DataFrame, page_num_1based: int
) -> pd.DataFrame:
    """
    Ensure `image_width`/`image_height` for a page are numeric + finite if we have a real image_path.

    This is critical because downstream scaling (`multiply_coordinates_by_page_sizes`) will leave
    relative (0-1) coords unchanged if width/height are NaN/non-numeric, which the annotator then
    interprets as pixel coordinates (tiny boxes top-left).
    """
    if page_sizes_df is None or page_sizes_df.empty:
        return page_sizes_df
    if "page" not in page_sizes_df.columns:
        return page_sizes_df

    try:
        page_col = pd.to_numeric(page_sizes_df["page"], errors="coerce")
        mask = page_col == int(page_num_1based)
        if not mask.any():
            return page_sizes_df

        # Coerce width/height to numeric early (handles string "nan", etc.)
        if "image_width" in page_sizes_df.columns:
            page_sizes_df["image_width"] = pd.to_numeric(
                page_sizes_df["image_width"], errors="coerce"
            )
        if "image_height" in page_sizes_df.columns:
            page_sizes_df["image_height"] = pd.to_numeric(
                page_sizes_df["image_height"], errors="coerce"
            )

        img_path = None
        if "image_path" in page_sizes_df.columns:
            vals = page_sizes_df.loc[mask, "image_path"].dropna().astype(str)
            if not vals.empty:
                img_path = vals.iloc[0]

        if not img_path or not isinstance(img_path, str):
            return page_sizes_df
        if "placeholder" in img_path:
            return page_sizes_df
        if not os.path.exists(img_path):
            return page_sizes_df

        w = (
            float(page_sizes_df.loc[mask, "image_width"].max())
            if "image_width" in page_sizes_df.columns
            else float("nan")
        )
        h = (
            float(page_sizes_df.loc[mask, "image_height"].max())
            if "image_height" in page_sizes_df.columns
            else float("nan")
        )

        # If missing/non-finite, read dims from the actual image file.
        if not np.isfinite(w) or not np.isfinite(h) or w <= 0 or h <= 0:
            try:
                im = Image.open(img_path)
                page_sizes_df.loc[mask, "image_width"] = float(im.width)
                page_sizes_df.loc[mask, "image_height"] = float(im.height)
            except Exception:
                pass

    except Exception:
        return page_sizes_df

    return page_sizes_df


def _maybe_scale_pdf_points_boxes_to_pixels(
    boxes_df: pd.DataFrame,
    page_size_row: pd.DataFrame,
    scale_mask: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    If boxes appear to be in absolute PDF points (MediaBox space), scale them to image pixels
    for display in the annotator.

    Heuristic:
    - coords are absolute (>1), and their maxima are roughly within the MediaBox dimensions
    - and we have both mediabox dims and image dims for the page

    This addresses cases where downstream state rebuilds (e.g. bulk exclude) can leave coords
    in point units for pages that were OCR'd / detected in PDF space.

    Args:
        scale_mask: optional boolean Series aligned to ``boxes_df.index``. Only rows where
            the mask is True are eligible for the points->pixels scaling. Callers that have
            just run ``multiply_coordinates_by_page_sizes`` should pass a mask marking the
            rows that were already absolute (>1) *before* that multiplication: boxes freshly
            converted from relative (0-1) to pixels must never be rescaled, otherwise on
            high-DPI renders their pixel coords can fall within the MediaBox range and be
            wrongly treated as points, inflating the displayed box.
    """
    if (
        boxes_df is None
        or boxes_df.empty
        or page_size_row is None
        or page_size_row.empty
    ):
        return boxes_df

    required_cols = {"xmin", "xmax", "ymin", "ymax"}
    if not required_cols.issubset(boxes_df.columns):
        return boxes_df

    try:
        row = page_size_row.iloc[0]
        img_w = float(pd.to_numeric(row.get("image_width"), errors="coerce"))
        img_h = float(pd.to_numeric(row.get("image_height"), errors="coerce"))
        mb_w = float(pd.to_numeric(row.get("mediabox_width"), errors="coerce"))
        mb_h = float(pd.to_numeric(row.get("mediabox_height"), errors="coerce"))

        if not (np.isfinite(img_w) and np.isfinite(img_h) and img_w > 0 and img_h > 0):
            return boxes_df
        if not (np.isfinite(mb_w) and np.isfinite(mb_h) and mb_w > 0 and mb_h > 0):
            return boxes_df

        coords = boxes_df[["xmin", "xmax", "ymin", "ymax"]].apply(
            pd.to_numeric, errors="coerce"
        )
        if coords.isnull().all().all():
            return boxes_df

        if scale_mask is not None:
            try:
                mask = pd.Series(scale_mask).reindex(boxes_df.index).fillna(False)
                mask = mask.astype(bool)
            except Exception:
                mask = pd.Series(True, index=boxes_df.index)
        else:
            mask = pd.Series(True, index=boxes_df.index)
        candidate_coords = coords.loc[mask.to_numpy()]
        if candidate_coords.empty:
            return boxes_df

        # Determine if any eligible row appears absolute (not relative)
        any_relative = candidate_coords.le(1).any().any()
        if any_relative:
            return boxes_df

        max_x = float(
            pd.to_numeric(
                candidate_coords[["xmin", "xmax"]].max().max(), errors="coerce"
            )
        )
        max_y = float(
            pd.to_numeric(
                candidate_coords[["ymin", "ymax"]].max().max(), errors="coerce"
            )
        )
        if not (np.isfinite(max_x) and np.isfinite(max_y)):
            return boxes_df

        # If maxima fall within MediaBox range (with small slack), treat as points.
        if max_x <= (mb_w * 1.05) and max_y <= (mb_h * 1.05):
            sx = img_w / mb_w
            sy = img_h / mb_h
            out = boxes_df.copy()
            # Full-column assignment (not .loc into the column) so pandas 3 does not
            # raise when the coord column arrives as StringDtype; non-eligible rows
            # keep their original values via where().
            for col, factor in (("xmin", sx), ("xmax", sx), ("ymin", sy), ("ymax", sy)):
                numeric = pd.to_numeric(out[col], errors="coerce")
                out[col] = numeric.where(~mask, numeric * factor)
            return out

    except Exception:
        return boxes_df

    return boxes_df


def replace_placeholder_image_with_real_image(
    doc_full_file_name_textbox: str,
    current_image_path: str,
    page_sizes_df: pd.DataFrame,
    page_num_reported: int,
    input_folder: str,
):
    """If image path is still not valid, load in a new image an overwrite it. Then replace all items in the image annotation object for all pages based on the updated information."""
    if page_num_reported <= 0:
        page_num_reported = 1

    page_num_reported_zero_indexed = page_num_reported - 1

    # Compute mask once to avoid repeated boolean indexing over the full DataFrame
    if "page" not in page_sizes_df.columns:
        page_mask = pd.Series(False, index=page_sizes_df.index)
    else:
        page_col = pd.to_numeric(page_sizes_df["page"], errors="coerce")
        page_mask = page_col == page_num_reported

    if not os.path.exists(current_image_path):

        page_num, replaced_image_path, width, height = (
            process_single_page_for_image_conversion(
                doc_full_file_name_textbox,
                page_num_reported_zero_indexed,
                input_folder=input_folder,
            )
        )

        page_sizes_df.loc[page_mask, "image_width"] = width
        page_sizes_df.loc[page_mask, "image_height"] = height
        page_sizes_df.loc[page_mask, "image_path"] = replaced_image_path

    else:
        if page_mask.any():
            width_vals = (
                pd.to_numeric(
                    page_sizes_df.loc[page_mask, "image_width"], errors="coerce"
                )
                if "image_width" in page_sizes_df.columns
                else pd.Series([float("nan")])
            )
            height_vals = (
                pd.to_numeric(
                    page_sizes_df.loc[page_mask, "image_height"], errors="coerce"
                )
                if "image_height" in page_sizes_df.columns
                else pd.Series([float("nan")])
            )

            width = (
                float(width_vals.max())
                if not width_vals.isnull().all()
                else float("nan")
            )
            height = (
                float(height_vals.max())
                if not height_vals.isnull().all()
                else float("nan")
            )

            if (
                (not np.isfinite(width))
                or (not np.isfinite(height))
                or width <= 0
                or height <= 0
            ):
                image = Image.open(current_image_path)
                width = float(image.width)
                height = float(image.height)
                page_sizes_df.loc[page_mask, "image_width"] = width
                page_sizes_df.loc[page_mask, "image_height"] = height
        else:
            width = height = None

        page_sizes_df.loc[page_mask, "image_path"] = current_image_path
        replaced_image_path = current_image_path

    return replaced_image_path, page_sizes_df


def update_annotator_object_and_filter_df(
    all_image_annotations: List[AnnotatedImageData],
    gradio_annotator_current_page_number: int,
    recogniser_entities_dropdown_value: str = "ALL",
    page_dropdown_value: str = "ALL",
    page_dropdown_redaction_value: str = "1",
    text_dropdown_value: str = "ALL",
    recogniser_dataframe_base: pd.DataFrame = None,  # Simplified default
    zoom: int = 100,
    review_df: pd.DataFrame = None,  # Use None for default empty DataFrame
    page_sizes: List[dict] = list(),
    doc_full_file_name_textbox: str = "",
    input_folder: str = INPUT_FOLDER,
    refresh_filter_ui: bool = True,
    push_annotator: bool = True,
) -> Tuple[
    AnnotatedImageData,
    int,
    int,
    int,
    str,
    pd.DataFrame,
    pd.DataFrame,
    List[str],
    List[str],
    List[dict],
    List[AnnotatedImageData],
]:
    """
    Update a gradio_image_annotation_redaction object with new annotation data for the current page
    and update filter dataframes, optimizing by processing only the current page's data for display.

    Args:
        all_image_annotations (List[AnnotatedImageData]): All image annotation objects to process.
        gradio_annotator_current_page_number (int): The current page number as selected in the annotator.
        recogniser_entities_dropdown_value (str, optional): Value for the recogniser dropdown filter. Defaults to "ALL".
        page_dropdown_value (str, optional): Value for the page dropdown filter. Defaults to "ALL".
        page_dropdown_redaction_value (str, optional): Value for the redaction page dropdown filter. Defaults to "1".
        text_dropdown_value (str, optional): Value for the text dropdown filter. Defaults to "ALL".
        recogniser_dataframe_base (pd.DataFrame, optional): The base recogniser dataframe. Defaults to None.
        zoom (int, optional): Zoom level for display in the annotator. Defaults to 100.
        review_df (pd.DataFrame, optional): Review DataFrame containing annotation boxes. Defaults to None.
        page_sizes (List[dict], optional): List of dictionaries containing page size information. Defaults to empty list.
        doc_full_file_name_textbox (str, optional): Full file name shown in the textbox. Defaults to empty string.
        input_folder (str, optional): Path to the input folder. Defaults to INPUT_FOLDER.
        refresh_filter_ui (bool, optional): When False (page navigation), skip refreshing the
            sibling filter dropdowns/dataframes so their Gradio re-render cannot reflow the
            annotator and collapse visible boxes. Defaults to True.
        push_annotator (bool, optional): When False, refresh filter widgets only and return
            ``gr.skip()`` for the annotator output so a follow-up
            ``update_annotator_object_for_page_navigation`` can push boxes last (avoids layout
            reflow wiping the canvas on consecutive document redactions). Defaults to True.

    Returns:
        Tuple[
            image_annotator,
            int,
            int,
            int,
            str,
            pd.DataFrame,
            pd.DataFrame,
            List[str],
            List[str],
            List[dict],
            List[AnnotatedImageData],
        ]: Updated Gradio components and relevant page annotations.
    """

    str(zoom) + "%"

    # Handle default empty review_df and recogniser_dataframe_base
    if review_df is None or not isinstance(review_df, pd.DataFrame):
        review_df = pd.DataFrame(
            columns=[
                "image",
                "page",
                "label",
                "color",
                "xmin",
                "ymin",
                "xmax",
                "ymax",
                "text",
                "id",
            ]
        )
    if recogniser_dataframe_base is None:  # Create a simple default if None
        recogniser_dataframe_base = pd.DataFrame(
            pd.DataFrame(columns=["page", "label", "text", "id"])
        )

    # Handle empty all_image_annotations state early
    if not all_image_annotations:
        print("No all_image_annotation object found")
        # Return blank/default outputs

        blank_annotator = None
        blank_df_out_gr = pd.DataFrame(columns=["page", "label", "text", "id"])
        blank_df_modified = pd.DataFrame(columns=["page", "label", "text", "id"])

        return (
            blank_annotator,
            1,
            1,
            1,
            recogniser_entities_dropdown_value,
            blank_df_out_gr,
            blank_df_modified,
            [],
            [],
            [],
            [],
            [],
        )  # Return empty lists/defaults for other outputs

    # Validate and bound the current page number (1-based logic)
    page_num_reported = max(
        1, gradio_annotator_current_page_number
    )  # Minimum page is 1
    page_max_reported = len(all_image_annotations)
    if page_num_reported > page_max_reported:
        page_num_reported = page_max_reported

    page_num_reported_zero_indexed = page_num_reported - 1

    # --- Process page sizes DataFrame ---
    page_sizes_df = pd.DataFrame(page_sizes)
    if not page_sizes_df.empty:
        page_sizes_df["page"] = pd.to_numeric(page_sizes_df["page"], errors="coerce")
        page_sizes_df.dropna(subset=["page"], inplace=True)
        if not page_sizes_df.empty:
            page_sizes_df["page"] = page_sizes_df["page"].astype(int)
        else:
            print("Warning: Page sizes DataFrame became empty after processing.")

    # --- Handle Image Path Replacement for the Current Page ---
    if len(all_image_annotations) > page_num_reported_zero_indexed:

        page_object_to_update = all_image_annotations[page_num_reported_zero_indexed]

        # Use the helper function to replace the image path within the page object
        updated_page_object, all_image_annotations_after_img_replace = (
            replace_annotator_object_img_np_array_with_page_sizes_image_path(
                all_image_annotations,
                page_object_to_update,
                page_sizes,
                page_num_reported,
                page_sizes_df=page_sizes_df,
            )
        )

        all_image_annotations = all_image_annotations_after_img_replace

        # Now handle the actual image file path replacement using replace_placeholder_image_with_real_image
        current_image_path = updated_page_object.get(
            "image"
        )  # Get potentially updated image path

        if current_image_path and not page_sizes_df.empty:
            try:
                replaced_image_path, page_sizes_df = (
                    replace_placeholder_image_with_real_image(
                        doc_full_file_name_textbox,
                        current_image_path,
                        page_sizes_df,
                        page_num_reported,
                        input_folder=input_folder,  # Use 1-based page num
                    )
                )

                # Ensure the page_sizes entry has numeric, finite image dims for this page.
                page_sizes_df = _ensure_page_image_dims_in_page_sizes_df(
                    page_sizes_df, page_num_reported
                )

                # Update the image path in the state and review_df for the current page
                # Find the correct entry in all_image_annotations list again by index
                if len(all_image_annotations) > page_num_reported_zero_indexed:
                    all_image_annotations[page_num_reported_zero_indexed][
                        "image"
                    ] = replaced_image_path

                # Update review_df's image path for this page
                if "page" in review_df.columns and "image" in review_df.columns:
                    if not pd.api.types.is_numeric_dtype(review_df["page"]):
                        review_df["page"] = (
                            pd.to_numeric(review_df["page"], errors="coerce")
                            .fillna(-1)
                            .astype(int)
                        )
                    review_df.loc[review_df["page"] == page_num_reported, "image"] = (
                        replaced_image_path
                    )

            except Exception as e:
                print(
                    f"Error during image path replacement for page {page_num_reported}: {e}"
                )
    else:
        print(
            f"Warning: Page index {page_num_reported_zero_indexed} out of bounds for all_image_annotations list."
        )

    # Save back page_sizes_df to page_sizes list format
    if not page_sizes_df.empty:
        # Ensure numeric width/height for reliable downstream joins/scaling.
        if "image_width" in page_sizes_df.columns:
            page_sizes_df["image_width"] = pd.to_numeric(
                page_sizes_df["image_width"], errors="coerce"
            )
        if "image_height" in page_sizes_df.columns:
            page_sizes_df["image_height"] = pd.to_numeric(
                page_sizes_df["image_height"], errors="coerce"
            )
        page_sizes = page_sizes_df.to_dict(orient="records")
    else:
        page_sizes = list()  # Ensure page_sizes is a list if df is empty

    # --- Prepare data *only* for the current page for display ---
    current_page_image_annotator_object = None
    if len(all_image_annotations) > page_num_reported_zero_indexed:
        page_data_for_display = all_image_annotations[page_num_reported_zero_indexed]

        # Convert current page annotations list to DataFrame for coordinate multiplication IF needed
        # Assuming coordinate multiplication IS needed for display if state stores relative coords
        current_page_annotations_df = convert_annotation_data_to_dataframe(
            [page_data_for_display]
        )

        if not current_page_annotations_df.empty and not page_sizes_df.empty:
            # Multiply coordinates *only* for this page's DataFrame (reuse single filter)
            try:
                # One more guard: if dims are still missing but we have an image_path, populate them.
                page_sizes_df = _ensure_page_image_dims_in_page_sizes_df(
                    page_sizes_df, page_num_reported
                )
                page_size_row = page_sizes_df[
                    page_sizes_df["page"] == page_num_reported
                ]
                if not page_size_row.empty:
                    # Mark rows that are already absolute (>1) BEFORE the multiplication:
                    # only those can be PDF-point boxes. Rows freshly converted from
                    # relative (0-1) to pixels below must not be rescaled by the
                    # points heuristic, otherwise on high-DPI renders boxes near the
                    # top-left of the page (pixel coords within MediaBox range) get
                    # scaled a second time and display far too large.
                    _coord_nums = current_page_annotations_df[
                        ["xmin", "xmax", "ymin", "ymax"]
                    ].apply(pd.to_numeric, errors="coerce")
                    current_page_annotations_df = current_page_annotations_df.copy()
                    current_page_annotations_df["_pts_scale_candidate"] = (
                        _coord_nums.gt(1).any(axis=1)
                    )
                    current_page_annotations_df = multiply_coordinates_by_page_sizes(
                        current_page_annotations_df,
                        page_size_row,
                        xmin="xmin",
                        xmax="xmax",
                        ymin="ymin",
                        ymax="ymax",
                    )
                    # If coords are still absolute but in PDF points, scale them to pixels.
                    current_page_annotations_df = (
                        _maybe_scale_pdf_points_boxes_to_pixels(
                            current_page_annotations_df,
                            page_size_row,
                            scale_mask=current_page_annotations_df.get(
                                "_pts_scale_candidate"
                            ),
                        )
                    )
                    current_page_annotations_df = current_page_annotations_df.drop(
                        columns=["_pts_scale_candidate"], errors="ignore"
                    )
            except Exception as e:
                print(
                    f"Warning: Error during coordinate multiplication for page {page_num_reported}: {e}. Using original coordinates."
                )
                # If error, proceed with original coordinates or handle as needed

        if "color" not in current_page_annotations_df.columns:
            # Preserve user-defined box colours from review_df (e.g. after Apply redactions)
            if (
                review_df is not None
                and not review_df.empty
                and "color" in review_df.columns
                and "page" in review_df.columns
            ):
                review_page = pd.to_numeric(review_df["page"], errors="coerce")
                page_mask = review_page == page_num_reported
                review_page_df = review_df.loc[page_mask].copy()
                if (
                    not review_page_df.empty
                    and "id" in review_page_df.columns
                    and "id" in current_page_annotations_df.columns
                ):
                    # Match by id so colours stay with the right box
                    id_to_color = review_page_df.set_index("id")["color"].to_dict()
                    current_page_annotations_df["color"] = current_page_annotations_df[
                        "id"
                    ].map(lambda x: id_to_color.get(x, CUSTOM_BOX_COLOUR))
                elif not review_page_df.empty and len(review_page_df) == len(
                    current_page_annotations_df
                ):
                    current_page_annotations_df["color"] = review_page_df[
                        "color"
                    ].values
                else:
                    current_page_annotations_df["color"] = CUSTOM_BOX_COLOUR
            else:
                current_page_annotations_df["color"] = CUSTOM_BOX_COLOUR
        # gradio_image_annotation_redaction JS expects colour as string (e.g. .startsWith("rgba"))
        current_page_annotations_df["color"] = current_page_annotations_df[
            "color"
        ].apply(_ensure_box_colour_string)

        # Ensure coord columns have no NaN/None so image_annotator preprocess_boxes doesn't raise TypeError
        coord_cols = ["xmin", "xmax", "ymin", "ymax"]
        for col in coord_cols:
            if col in current_page_annotations_df.columns:
                current_page_annotations_df[col] = pd.to_numeric(
                    current_page_annotations_df[col], errors="coerce"
                ).fillna(0.0)

        # Convert the processed DataFrame back to the list of dicts format for the annotator
        processed_current_page_annotations_list = _annotation_records_from_review_df(
            current_page_annotations_df,
            ["xmin", "xmax", "ymin", "ymax", "label", "color", "text", "id"],
        )

        view_orientation = _normalize_view_orientation(
            page_data_for_display.get("orientation")
        )

        # Boxes stay in natural image coordinates; the annotator rotates the page
        # image from ``orientation`` only (see gradio_image_annotation_redaction docs).
        current_page_image_annotator_object: AnnotatedImageData = {
            "image": page_data_for_display.get(
                "image"
            ),  # Use the (potentially updated) image path
            "boxes": processed_current_page_annotations_list,
            "orientation": view_orientation,
        }

    # --- Update Dropdowns and Review DataFrame ---
    # Page navigation skips this: refreshing the sibling filter DataFrame/dropdowns
    # reflows the Review layout and the annotator ResizeObserver can collapse boxes.
    if refresh_filter_ui:
        try:
            (
                recogniser_entities_list,
                recogniser_dataframe_out_gr,
                recogniser_dataframe_modified,
                recogniser_entities_dropdown_value,
                text_entities_drop,
                page_entities_drop,
            ) = update_recogniser_dataframes(
                all_image_annotations,  # Pass the updated full state
                recogniser_dataframe_base,
                recogniser_entities_dropdown_value,
                text_dropdown_value,
                page_dropdown_value,
                review_df.copy(),  # Keep the copy as per original function call
                page_sizes,  # Pass updated page sizes
            )
            # Generate default colors for labels (library expects hex string or RGB tuple; tuples are converted to hex)
            [CUSTOM_BOX_COLOUR for _ in range(len(recogniser_entities_list))]

        except Exception as e:
            print(
                f"Error calling update_recogniser_dataframes: {e}. Returning empty/default filter data."
            )
            recogniser_entities_list = list()
            recogniser_dataframe_out_gr = pd.DataFrame(
                columns=["page", "label", "text", "id"]
            )
            recogniser_dataframe_modified = pd.DataFrame(
                columns=["page", "label", "text", "id"]
            )
            text_entities_drop = list()
            page_entities_drop = list()
    else:
        recogniser_entities_list = list()
        recogniser_dataframe_out_gr = None
        recogniser_dataframe_modified = None
        text_entities_drop = None
        page_entities_drop = None

    # --- Final Output Components ---
    page_number_update = (
        gr.update(value=page_num_reported, maximum=len(page_sizes)) if page_sizes else 0
    )

    ### Present image_annotator outputs
    # Handle the case where current_page_image_annotator_object couldn't be prepared
    if current_page_image_annotator_object is None:
        # This should ideally be covered by the initial empty check for all_image_annotations,
        # but as a safeguard:
        print("Warning: Could not prepare annotator object for the current page.")
        out_image_annotator = None
    else:
        if _needs_on_demand_page_image(
            current_page_image_annotator_object.get("image")
        ):
            replaced_path, page_sizes_df = replace_placeholder_image_with_real_image(
                doc_full_file_name_textbox,
                current_page_image_annotator_object.get("image", ""),
                page_sizes_df,
                gradio_annotator_current_page_number,
                input_folder,
            )
            current_page_image_annotator_object["image"] = replaced_path

            # Keep state in sync (both page_sizes and all_image_annotations).
            try:
                _page_idx0 = int(gradio_annotator_current_page_number) - 1
                if 0 <= _page_idx0 < len(all_image_annotations):
                    all_image_annotations[_page_idx0]["image"] = replaced_path
            except Exception:
                pass

            if not page_sizes_df.empty:
                page_sizes = page_sizes_df.to_dict(orient="records")

            # If boxes are still relative (0–1), multiply now that image dims exist.
            try:
                page_num = int(gradio_annotator_current_page_number)
                page_size_row = page_sizes_df[page_sizes_df["page"] == page_num]
                if not page_size_row.empty and current_page_image_annotator_object.get(
                    "boxes"
                ):
                    boxes_df = pd.DataFrame(
                        current_page_image_annotator_object["boxes"]
                    )
                    boxes_df["page"] = page_num
                    boxes_df = multiply_coordinates_by_page_sizes(
                        boxes_df,
                        page_size_row,
                        xmin="xmin",
                        xmax="xmax",
                        ymin="ymin",
                        ymax="ymax",
                    )
                    boxes_df = _maybe_scale_pdf_points_boxes_to_pixels(
                        boxes_df, page_size_row
                    )
                    # Preserve only the expected annotator keys.
                    keep_cols = [
                        "xmin",
                        "xmax",
                        "ymin",
                        "ymax",
                        "label",
                        "color",
                        "text",
                        "id",
                    ]
                    keep_cols = [c for c in keep_cols if c in boxes_df.columns]
                    current_page_image_annotator_object["boxes"] = (
                        _annotation_records_from_review_df(boxes_df, keep_cols)
                    )
            except Exception as e:
                print(
                    f"Warning: failed to re-scale boxes after on-demand render for page {gradio_annotator_current_page_number}: {e}"
                )

        out_image_annotator = current_page_image_annotator_object

    page_entities_drop_redaction_list = ["ALL"]
    all_pages_in_doc_list = [str(i) for i in range(1, len(page_sizes) + 1)]
    page_entities_drop_redaction_list.extend(all_pages_in_doc_list)

    if not push_annotator:
        out_image_annotator = gr.skip()

    if not refresh_filter_ui:
        # Keep page numbers + annotator/state only; leave filter widgets untouched.
        return (
            out_image_annotator,
            page_number_update,
            page_number_update,
            page_num_reported,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            page_sizes,
            all_image_annotations,
        )

    return (
        out_image_annotator,
        page_number_update,
        page_number_update,  # Redundant, but matches original return signature
        page_num_reported,  # Plain integer value
        recogniser_entities_dropdown_value,
        recogniser_dataframe_out_gr,
        recogniser_dataframe_modified,
        text_entities_drop,  # List of text entities for dropdown
        page_entities_drop,  # List of page numbers for dropdown
        gr.update(
            value=page_dropdown_redaction_value,
            choices=page_entities_drop_redaction_list,
            allow_custom_value=True,
            interactive=True,
        ),
        page_sizes,  # Updated page_sizes list
        all_image_annotations,
    )  # Return the updated full state


def update_annotator_object_for_page_navigation(
    all_image_annotations: List[AnnotatedImageData],
    gradio_annotator_current_page_number: int,
    recogniser_entities_dropdown_value: str = "ALL",
    page_dropdown_value: str = "ALL",
    page_dropdown_redaction_value: str = "1",
    text_dropdown_value: str = "ALL",
    recogniser_dataframe_base: pd.DataFrame = None,
    zoom: int = 100,
    review_df: pd.DataFrame = None,
    page_sizes: List[dict] = list(),
    doc_full_file_name_textbox: str = "",
    input_folder: str = INPUT_FOLDER,
):
    """Page Next/Previous: push annotator boxes without refreshing filter DataFrames."""
    return update_annotator_object_and_filter_df(
        all_image_annotations,
        gradio_annotator_current_page_number,
        recogniser_entities_dropdown_value,
        page_dropdown_value,
        page_dropdown_redaction_value,
        text_dropdown_value,
        recogniser_dataframe_base,
        zoom,
        review_df,
        page_sizes,
        doc_full_file_name_textbox,
        input_folder,
        refresh_filter_ui=False,
    )


def _skip_annotator_navigation_outputs():
    """Twelve-output tuple matching ``update_annotator_object_for_page_navigation``."""
    return tuple(gr.skip() for _ in range(12))


REVIEW_REDACTIONS_TAB_ID = 2
REVIEW_REDACTIONS_TAB_LABEL = "Review redactions"


def is_review_redactions_tab_selected(selected_tab: object) -> bool:
    """True when the main Blocks tab is Review redactions (id, index, or label)."""
    if selected_tab is None:
        return False
    if selected_tab == REVIEW_REDACTIONS_TAB_ID:
        return True
    if isinstance(selected_tab, str):
        stripped = selected_tab.strip()
        if stripped.lower() == REVIEW_REDACTIONS_TAB_LABEL.lower():
            return True
        try:
            return int(stripped) == REVIEW_REDACTIONS_TAB_ID
        except ValueError:
            return False
    try:
        return int(selected_tab) == REVIEW_REDACTIONS_TAB_ID
    except (TypeError, ValueError):
        return False


def _selected_tab_from_event(selected_or_evt: object) -> object:
    """Normalize ``tabs.select`` payload (``gr.SelectData`` or a raw tab id/label)."""
    if selected_or_evt is None:
        return None
    if isinstance(selected_or_evt, gr.SelectData):
        if selected_or_evt.value is not None:
            return selected_or_evt.value
        return selected_or_evt.index
    return selected_or_evt


def record_selected_main_tab(evt: gr.SelectData):
    """
    Record the selected main tab so timers can skip a hidden annotator canvas.

    The canvas reports zero width while Review is hidden; pushing boxes then
    leaves them unscaled and invisible.
    """
    return _selected_tab_from_event(evt)


def mark_review_redactions_tab_selected():
    """Follow-up for *Go to Review redactions* buttons (``tabs.select`` may not fire)."""
    return REVIEW_REDACTIONS_TAB_ID


def refresh_annotator_if_review_document_loaded(
    all_image_annotations: List[AnnotatedImageData],
    gradio_annotator_current_page_number: int,
    recogniser_entities_dropdown_value: str = "ALL",
    page_dropdown_value: str = "ALL",
    page_dropdown_redaction_value: str = "1",
    text_dropdown_value: str = "ALL",
    recogniser_dataframe_base: pd.DataFrame = None,
    zoom: int = 100,
    review_df: pd.DataFrame = None,
    page_sizes: List[dict] = list(),
    doc_full_file_name_textbox: str = "",
    input_folder: str = INPUT_FOLDER,
):
    """Re-push review-tab annotator boxes from state when a document is loaded."""
    if not all_image_annotations or not page_sizes:
        return _skip_annotator_navigation_outputs()
    return update_annotator_object_for_page_navigation(
        all_image_annotations,
        gradio_annotator_current_page_number,
        recogniser_entities_dropdown_value,
        page_dropdown_value,
        page_dropdown_redaction_value,
        text_dropdown_value,
        recogniser_dataframe_base,
        zoom,
        review_df,
        page_sizes,
        doc_full_file_name_textbox,
        input_folder,
    )


def persist_current_page_annotator_to_state(
    page_image_annotator_object: object,
    gradio_annotator_current_page_number: int,
    all_image_annotations: List[AnnotatedImageData],
    page_sizes: List[dict],
    previous_page: Optional[int] = None,
):
    """
    Merge live annotator edits into ``all_image_annotations`` for one page (in-memory only).

    When ``previous_page`` is omitted, the current page is updated (same-page edits).
    When set (e.g. page navigation), boxes from the canvas are stored under
    ``previous_page`` while ``gradio_annotator_current_page_number`` is the new page index.
    """
    page_num = gradio_annotator_current_page_number or 1
    if previous_page is None:
        previous_page = page_num

    if not all_image_annotations or not page_sizes:
        return all_image_annotations, previous_page, page_num

    coerced = coerce_gradio_client_annotator_payload(
        page_image_annotator_object,
        page_num,
        all_image_annotations,
        page_sizes,
    )

    incoming_boxes = coerced.get("boxes") or []
    previous_page_zero_index = previous_page - 1
    existing_boxes: List[dict] = []
    if 0 <= previous_page_zero_index < len(all_image_annotations):
        existing_boxes = list(
            (all_image_annotations[previous_page_zero_index] or {}).get("boxes") or []
        )

    # Gradio often emits change/resize with [] or zero-area boxes while the canvas is
    # mounting or the Review tab is hidden. Never replace stored redactions with that.
    if existing_boxes and _annotator_boxes_are_collapsed(incoming_boxes):
        return all_image_annotations, previous_page, page_num

    try:
        all_image_annotations, _, _ = (
            update_all_page_annotation_object_based_on_previous_page(
                coerced,
                page_num,
                previous_page,
                all_image_annotations,
                page_sizes,
            )
        )
    except Warning:
        return all_image_annotations, previous_page, page_num

    return all_image_annotations, previous_page, page_num


def _client_annotator_payload_is_usable(coerced: AnnotatedImageData) -> bool:
    """True when the live canvas returned non-collapsed boxes worth re-pushing."""
    return not _annotator_boxes_are_collapsed(coerced.get("boxes") or [])


def _annotator_value_from_client_payload(
    coerced: AnnotatedImageData,
    page_num: int,
    page_sizes: List[dict],
) -> AnnotatedImageData:
    """Build an annotator value from the live client payload (display coords + orientation)."""
    stable_image = _resolve_page_image_path(page_sizes, page_num)
    image = stable_image or _extract_annotator_image_path(coerced.get("image"))
    return {
        "image": image,
        "boxes": _sanitize_annotator_boxes_for_gradio_output(coerced.get("boxes")),
        "orientation": _normalize_view_orientation(coerced.get("orientation")),
    }


def _merge_persisted_state_into_refresh_outputs(
    refresh_outputs: tuple,
    all_image_annotations: List[AnnotatedImageData],
    client_annotator_value: Optional[AnnotatedImageData],
) -> tuple:
    """Replace annotator + state slots in a 12-output refresh tuple."""
    outputs = list(refresh_outputs)
    if client_annotator_value is not None:
        outputs[0] = client_annotator_value
    outputs[-1] = all_image_annotations
    return tuple(outputs)


def persist_annotator_canvas_and_refresh_review_ui(
    page_image_annotator_object: object,
    gradio_annotator_current_page_number: int,
    all_image_annotations: List[AnnotatedImageData],
    page_sizes: List[dict],
    recogniser_entities_dropdown_value: str = "ALL",
    page_dropdown_value: str = "ALL",
    page_dropdown_redaction_value: str = "1",
    text_dropdown_value: str = "ALL",
    recogniser_dataframe_base: pd.DataFrame = None,
    zoom: int = 100,
    review_df: pd.DataFrame = None,
    doc_full_file_name_textbox: str = "",
    input_folder: str = INPUT_FOLDER,
):
    """
    Persist the live canvas into ``all_image_annotations``, then re-push boxes for display.

    Use on Review-tab actions (filters, exports, etc.) that would otherwise refresh the
    annotator from stale state and wipe unsaved manual edits.
    """
    page_num = gradio_annotator_current_page_number or 1
    coerced = coerce_gradio_client_annotator_payload(
        page_image_annotator_object,
        page_num,
        all_image_annotations,
        page_sizes,
    )
    canvas_usable = _client_annotator_payload_is_usable(coerced)

    all_image_annotations, _, _ = persist_current_page_annotator_to_state(
        page_image_annotator_object,
        gradio_annotator_current_page_number,
        all_image_annotations,
        page_sizes,
    )
    refresh_outputs = update_annotator_object_for_page_navigation(
        all_image_annotations,
        gradio_annotator_current_page_number,
        recogniser_entities_dropdown_value,
        page_dropdown_value,
        page_dropdown_redaction_value,
        text_dropdown_value,
        recogniser_dataframe_base,
        zoom,
        review_df,
        page_sizes,
        doc_full_file_name_textbox,
        input_folder,
    )
    if not canvas_usable:
        return refresh_outputs
    client_annotator_value = _annotator_value_from_client_payload(
        coerced, page_num, page_sizes
    )
    if not client_annotator_value.get("boxes"):
        return refresh_outputs
    return _merge_persisted_state_into_refresh_outputs(
        refresh_outputs,
        all_image_annotations,
        client_annotator_value,
    )


def persist_current_page_and_refresh_annotator(
    page_image_annotator_object: AnnotatedImageData,
    gradio_annotator_current_page_number: int,
    all_image_annotations: List[AnnotatedImageData],
    page_sizes: List[dict],
    recogniser_entities_dropdown_value: str = "ALL",
    page_dropdown_value: str = "ALL",
    page_dropdown_redaction_value: str = "1",
    text_dropdown_value: str = "ALL",
    recogniser_dataframe_base: pd.DataFrame = None,
    zoom: int = 100,
    review_df: pd.DataFrame = None,
    doc_full_file_name_textbox: str = "",
    input_folder: str = INPUT_FOLDER,
):
    """
    Merge live annotator edits into ``all_image_annotations`` for the current page,
    then re-push boxes to the canvas. Matches the first step of *Save changes on
    current page to file* (in-memory persist only — no CSV/PDF export).

    When the canvas still has usable boxes, re-push that live payload (preserving view
    rotation) instead of rebuilding from canonical state, which would re-rotate coords.
    """
    if not all_image_annotations or not page_sizes:
        return _skip_annotator_navigation_outputs()

    page_num = gradio_annotator_current_page_number or 1
    coerced = coerce_gradio_client_annotator_payload(
        page_image_annotator_object,
        page_num,
        all_image_annotations,
        page_sizes,
    )
    canvas_usable = _client_annotator_payload_is_usable(coerced)

    all_image_annotations, _, _ = persist_current_page_annotator_to_state(
        page_image_annotator_object,
        gradio_annotator_current_page_number,
        all_image_annotations,
        page_sizes,
    )

    refresh_outputs = refresh_annotator_if_review_document_loaded(
        all_image_annotations,
        gradio_annotator_current_page_number,
        recogniser_entities_dropdown_value,
        page_dropdown_value,
        page_dropdown_redaction_value,
        text_dropdown_value,
        recogniser_dataframe_base,
        zoom,
        review_df,
        page_sizes,
        doc_full_file_name_textbox,
        input_folder,
    )
    if not canvas_usable:
        return refresh_outputs
    client_annotator_value = _annotator_value_from_client_payload(
        coerced, page_num, page_sizes
    )
    if not client_annotator_value.get("boxes"):
        return refresh_outputs
    return _merge_persisted_state_into_refresh_outputs(
        refresh_outputs,
        all_image_annotations,
        client_annotator_value,
    )


def persist_current_page_and_refresh_annotator_if_review_tab(
    selected_tab: object,
    page_image_annotator_object: AnnotatedImageData,
    gradio_annotator_current_page_number: int,
    all_image_annotations: List[AnnotatedImageData],
    page_sizes: List[dict],
    recogniser_entities_dropdown_value: str = "ALL",
    page_dropdown_value: str = "ALL",
    page_dropdown_redaction_value: str = "1",
    text_dropdown_value: str = "ALL",
    recogniser_dataframe_base: pd.DataFrame = None,
    zoom: int = 100,
    review_df: pd.DataFrame = None,
    doc_full_file_name_textbox: str = "",
    input_folder: str = INPUT_FOLDER,
):
    """
    Heartbeat / auto-persist: re-push annotator boxes only while Review is selected.

    Pushing the annotator while that tab is hidden (canvas ~0 size) lets
    ``setScaleFactor(~0)`` zero the drawn boxes; they then look empty on first visit.
    """
    if not is_review_redactions_tab_selected(selected_tab):
        return _skip_annotator_navigation_outputs()
    return persist_current_page_and_refresh_annotator(
        page_image_annotator_object,
        gradio_annotator_current_page_number,
        all_image_annotations,
        page_sizes,
        recogniser_entities_dropdown_value,
        page_dropdown_value,
        page_dropdown_redaction_value,
        text_dropdown_value,
        recogniser_dataframe_base,
        zoom,
        review_df,
        doc_full_file_name_textbox,
        input_folder,
    )


def refresh_annotator_after_external_layout_reflow(
    layout_reflow_trigger: bool,
    all_image_annotations: List[AnnotatedImageData],
    gradio_annotator_current_page_number: int,
    recogniser_entities_dropdown_value: str = "ALL",
    page_dropdown_value: str = "ALL",
    page_dropdown_redaction_value: str = "1",
    text_dropdown_value: str = "ALL",
    recogniser_dataframe_base: pd.DataFrame = None,
    zoom: int = 100,
    review_df: pd.DataFrame = None,
    page_sizes: List[dict] = list(),
    doc_full_file_name_textbox: str = "",
    input_folder: str = INPUT_FOLDER,
):
    """
    Re-push review-tab annotator boxes after an unrelated UI update (e.g. a session-security
    notice) reflowed the layout. No-op when ``layout_reflow_trigger`` is False or there is
    no active review document.
    """
    if not layout_reflow_trigger:
        return _skip_annotator_navigation_outputs()
    return refresh_annotator_if_review_document_loaded(
        all_image_annotations,
        gradio_annotator_current_page_number,
        recogniser_entities_dropdown_value,
        page_dropdown_value,
        page_dropdown_redaction_value,
        text_dropdown_value,
        recogniser_dataframe_base,
        zoom,
        review_df,
        page_sizes,
        doc_full_file_name_textbox,
        input_folder,
    )


def update_review_filters_after_redaction(
    all_image_annotations: List[AnnotatedImageData],
    gradio_annotator_current_page_number: int,
    recogniser_entities_dropdown_value: str = "ALL",
    page_dropdown_value: str = "ALL",
    page_dropdown_redaction_value: str = "1",
    text_dropdown_value: str = "ALL",
    recogniser_dataframe_base: pd.DataFrame = None,
    zoom: int = 100,
    review_df: pd.DataFrame = None,
    page_sizes: List[dict] = list(),
    doc_full_file_name_textbox: str = "",
    input_folder: str = INPUT_FOLDER,
):
    """After document redaction: refresh filter widgets only; push annotator in a follow-up step."""
    return update_annotator_object_and_filter_df(
        all_image_annotations,
        gradio_annotator_current_page_number,
        recogniser_entities_dropdown_value,
        page_dropdown_value,
        page_dropdown_redaction_value,
        text_dropdown_value,
        recogniser_dataframe_base,
        zoom,
        review_df,
        page_sizes,
        doc_full_file_name_textbox,
        input_folder,
        refresh_filter_ui=True,
        push_annotator=False,
    )


def _normalize_view_orientation(orientation: object) -> int:
    """Annotator view rotation: 0–3 clockwise quarter-turns from natural image orientation."""
    try:
        value = int(orientation or 0)
    except (TypeError, ValueError):
        return 0
    return value if value in (0, 1, 2, 3) else 0


def _transform_annotator_boxes_to_orientation_0(
    boxes: List[dict],
    orientation: int,
    image_width: float,
    image_height: float,
) -> None:
    """
    Convert absolute image-pixel boxes from annotator display orientation to orientation 0.

    Inverse of the client-side onRotate / server push forward transform.
    """
    if orientation not in (1, 2, 3) or not boxes:
        return
    try:
        W = float(image_width)
        H = float(image_height)
    except (TypeError, ValueError):
        return
    if not (np.isfinite(W) and np.isfinite(H)) or W <= 0 or H <= 0:
        return

    for box in boxes:
        if not isinstance(box, dict):
            continue
        try:
            xmin_d, ymin_d = float(box["xmin"]), float(box["ymin"])
            xmax_d, ymax_d = float(box["xmax"]), float(box["ymax"])
        except (KeyError, TypeError, ValueError):
            continue
        if orientation == 1:
            box["xmin"] = ymin_d
            box["xmax"] = ymax_d
            box["ymin"] = H - xmax_d
            box["ymax"] = H - xmin_d
        elif orientation == 2:
            box["xmin"] = W - xmax_d
            box["xmax"] = W - xmin_d
            box["ymin"] = H - ymax_d
            box["ymax"] = H - ymin_d
        elif orientation == 3:
            box["xmin"] = W - ymax_d
            box["xmax"] = W - ymin_d
            box["ymin"] = xmin_d
            box["ymax"] = xmax_d


def _transform_annotator_boxes_from_orientation_0(
    boxes: List[dict],
    orientation: int,
    image_width: float,
    image_height: float,
) -> None:
    """Convert orientation-0 absolute image-pixel boxes into annotator display coordinates."""
    if orientation not in (1, 2, 3) or not boxes:
        return
    try:
        W = float(image_width)
        H = float(image_height)
    except (TypeError, ValueError):
        return
    if not (np.isfinite(W) and np.isfinite(H)) or W <= 0 or H <= 0:
        return

    for box in boxes:
        if not isinstance(box, dict):
            continue
        try:
            xmin0, ymin0 = float(box["xmin"]), float(box["ymin"])
            xmax0, ymax0 = float(box["xmax"]), float(box["ymax"])
        except (KeyError, TypeError, ValueError):
            continue
        if orientation == 1:
            box["xmin"] = H - ymax0
            box["xmax"] = H - ymin0
            box["ymin"] = xmin0
            box["ymax"] = xmax0
        elif orientation == 2:
            box["xmin"] = W - xmax0
            box["xmax"] = W - xmin0
            box["ymin"] = H - ymax0
            box["ymax"] = H - ymin0
        elif orientation == 3:
            box["xmin"] = ymin0
            box["xmax"] = ymax0
            box["ymin"] = W - xmax0
            box["ymax"] = W - xmin0


def _box_coords_are_relative(box: dict) -> bool:
    """True if a box is already in the relative (0-1) system used by the review pipeline."""
    try:
        values = [
            float(box["xmin"]),
            float(box["ymin"]),
            float(box["xmax"]),
            float(box["ymax"]),
        ]
    except (KeyError, TypeError, ValueError):
        # Unusable coordinates: leave them alone rather than scaling garbage.
        return True
    return all(value <= 1 for value in values)


def _annotator_box_has_area(box: dict) -> bool:
    """True if a box has finite coords with positive width and height."""
    try:
        xmin, ymin = float(box["xmin"]), float(box["ymin"])
        xmax, ymax = float(box["xmax"]), float(box["ymax"])
    except (KeyError, TypeError, ValueError):
        return False
    if not all(np.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        return False
    return xmax > xmin and ymax > ymin


def _annotator_boxes_are_collapsed(boxes: Optional[List[dict]]) -> bool:
    """
    True when the annotator payload has no usable boxes (empty or all zero-area).

    A canvas resize can round every box to 0 via setScaleFactor. Gradio can also
    briefly return an empty box list on page turns while the canvas remounts. Either
    case must not wipe existing page redactions.
    """
    if not boxes:
        return True
    return not any(
        _annotator_box_has_area(box) for box in boxes if isinstance(box, dict)
    )


def _resolve_page_image_path(page_sizes: List[dict], page: int) -> Optional[str]:
    """Return image_path for a 1-based page from page_sizes, if present."""
    for row in page_sizes or []:
        try:
            if int(row.get("page")) == int(page):
                path = row.get("image_path")
                if path:
                    return str(path)
        except (AttributeError, TypeError, ValueError):
            continue
    index = page - 1
    if page_sizes and 0 <= index < len(page_sizes):
        path = (page_sizes[index] or {}).get("image_path")
        if path:
            return str(path)
    return None


def _resolve_page_image_dims(
    page_sizes: List[dict],
    page: int,
    image_width: Optional[float] = None,
    image_height: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Image pixel dimensions for a 1-based page, preferring dims already on the annotator object."""
    if image_width and image_height:
        return image_width, image_height

    for row in page_sizes or []:
        try:
            if int(row.get("page")) == int(page):
                return row.get("image_width"), row.get("image_height")
        except (AttributeError, TypeError, ValueError):
            continue

    index = page - 1
    if page_sizes and 0 <= index < len(page_sizes):
        row = page_sizes[index] or {}
        return row.get("image_width"), row.get("image_height")

    return image_width, image_height


def _extract_annotator_image_path(image_value: object) -> Optional[str]:
    """Return a filesystem path string from an annotator image field."""
    if isinstance(image_value, str):
        return image_value.strip() or None
    if isinstance(image_value, dict):
        for key in ("path", "name", "file_path", "url"):
            value = image_value.get(key)
            if value:
                return str(value).strip()
    path_attr = getattr(image_value, "path", None) or getattr(image_value, "name", None)
    if path_attr:
        return str(path_attr).strip()
    return None


def _is_ephemeral_or_missing_annotator_image_path(path: Optional[str]) -> bool:
    """True when the annotator image path should not be opened (Gradio tmp / missing)."""
    if not path:
        return True
    norm = os.path.normpath(path).replace("\\", "/").lower()
    if "gradio_tmp" in norm or "/tmp/gradio/" in norm:
        return True
    # Only check file presence for paths under allowed roots (not arbitrary user paths).
    return _validated_allowed_file_path(path) is None


def _apply_gradio_client_box_scale_factors(boxes: Optional[List[dict]]) -> None:
    """
    Mirror ``gradio_image_annotation_redaction`` ``preprocess_boxes`` for handlers that use
    ``preprocess=False``.

    The annotator stores box edges in a canvas-scaled coordinate system and attaches a per-box
    ``scaleFactor``. Gradio's component preprocess divides those values out to recover absolute
    image pixels; without that step every box is saved too small (shifted up/left on re-display).

    Always strip ``scaleFactor`` afterwards. If it is left on boxes that are later stored as
    relative (0–1) coords, a subsequent coerce would divide again (``round(0.2/0.5) -> 0``)
    and collapse the box.
    """
    if not boxes:
        return
    for box in boxes:
        if not isinstance(box, dict):
            continue
        try:
            scale_factor = float(box.get("scaleFactor", 1) or 1)
        except (TypeError, ValueError):
            scale_factor = 1.0
        if not (np.isfinite(scale_factor) and scale_factor > 0):
            scale_factor = 1.0
        # Relative boxes must not be divided again (leftover scaleFactor from a prior save).
        if scale_factor != 1.0 and not _box_coords_are_relative(box):
            for key in ("xmin", "ymin", "xmax", "ymax"):
                if key not in box:
                    continue
                try:
                    box[key] = round(float(box[key]) / scale_factor)
                except (TypeError, ValueError):
                    continue
        box.pop("scaleFactor", None)


def coerce_gradio_client_annotator_payload(
    payload: object,
    current_page: int,
    all_image_annotations: List[AnnotatedImageData],
    page_sizes: List[dict],
) -> AnnotatedImageData:
    """
    Normalize raw Gradio client annotator JSON (``preprocess=False``) before server handlers.

    The browser often keeps ``/tmp/gradio_tmp/...`` image paths that are deleted on ECS or
    after container restarts. Prefer stable ``page_sizes`` / session state paths while
    keeping box edits from the client payload.
    """
    if not isinstance(payload, dict):
        payload = {}

    boxes = payload.get("boxes")
    if not isinstance(boxes, list):
        boxes = []
    else:
        boxes = [dict(box) if isinstance(box, dict) else box for box in boxes]
        _apply_gradio_client_box_scale_factors(boxes)

    page_num = 1
    try:
        page_num = int(current_page or 1)
    except (TypeError, ValueError):
        page_num = 1

    client_image = _extract_annotator_image_path(payload.get("image"))
    stable_image = _resolve_page_image_path(page_sizes, page_num)

    state_image = None
    page_index = page_num - 1
    if all_image_annotations and 0 <= page_index < len(all_image_annotations):
        state_image = _extract_annotator_image_path(
            (all_image_annotations[page_index] or {}).get("image")
        )

    chosen_image = client_image
    if _is_ephemeral_or_missing_annotator_image_path(chosen_image):
        for candidate in (stable_image, state_image, client_image):
            if candidate and not _is_ephemeral_or_missing_annotator_image_path(
                candidate
            ):
                chosen_image = candidate
                break
        else:
            chosen_image = stable_image or state_image or client_image

    result: AnnotatedImageData = {
        "boxes": boxes,
        "image": chosen_image,
        "orientation": payload.get("orientation", 0),
    }
    for key in ("image_width", "image_height"):
        if key in payload:
            result[key] = payload[key]
    return result


def update_all_page_annotation_object_from_gradio_client(
    page_image_annotator_object: object,
    current_page: int,
    previous_page: int,
    all_image_annotations: List[AnnotatedImageData],
    page_sizes: List[dict] = list(),
    clear_all: bool = False,
):
    """``update_all_page_annotation_object_based_on_previous_page`` for raw client annotator JSON."""
    coerced = coerce_gradio_client_annotator_payload(
        page_image_annotator_object,
        current_page,
        all_image_annotations,
        page_sizes,
    )
    return update_all_page_annotation_object_based_on_previous_page(
        coerced,
        current_page,
        previous_page,
        all_image_annotations,
        page_sizes,
        clear_all,
    )


def _convert_annotator_boxes_to_relative(
    boxes: List[dict],
    image_width: Optional[float],
    image_height: Optional[float],
) -> None:
    """
    Convert absolute image-pixel boxes from the annotator into relative (0-1) coordinates
    in place. Boxes already in relative space are left untouched.

    The annotator is sent, and returns, absolute image pixels: its backend
    ``preprocess_boxes`` divides out the canvas scale factor before Gradio hands the
    value back. The rest of the review pipeline stores boxes relative to the page, so
    without this conversion pixel values are treated as relative and later clipped to
    1.0, which collapses each box to zero height.
    """
    if not boxes:
        return

    try:
        width = float(image_width)
        height = float(image_height)
    except (TypeError, ValueError):
        return

    if not (np.isfinite(width) and np.isfinite(height)) or width <= 0 or height <= 0:
        print(
            "Warning: no usable image dimensions; leaving annotator boxes unconverted."
        )
        return

    for box in boxes:
        if _box_coords_are_relative(box):
            continue
        try:
            box["xmin"] = min(max(float(box["xmin"]) / width, 0.0), 1.0)
            box["xmax"] = min(max(float(box["xmax"]) / width, 0.0), 1.0)
            box["ymin"] = min(max(float(box["ymin"]) / height, 0.0), 1.0)
            box["ymax"] = min(max(float(box["ymax"]) / height, 0.0), 1.0)
        except (KeyError, TypeError, ValueError):
            continue


def update_all_page_annotation_object_based_on_previous_page(
    page_image_annotator_object: AnnotatedImageData,
    current_page: int,
    previous_page: int,
    all_image_annotations: List[AnnotatedImageData],
    page_sizes: List[dict] = list(),
    clear_all: bool = False,
):
    """
    Overwrite image annotations on the page we are moving from with modifications.

    Converts annotator output coordinates to relative (0-1) before storing, so that
    manually added boxes (which the annotator returns in absolute image pixels) are
    stored consistently with existing boxes. Without this, new boxes would be
    misplaced on the next display (shifted and scaled incorrectly).
    """

    if not page_image_annotator_object:
        page_image_annotator_object = {"boxes": [], "image": None, "orientation": 0}

    if current_page > len(page_sizes):
        raise Warning("Selected page is higher than last page number")
    elif current_page <= 0:
        raise Warning("Selected page is lower than first page")

    # annotate_previous_page is initialised to 0; treat unset/invalid as page 1 so we
    # never write to index -1 (last page) on the first navigation.
    try:
        previous_page = int(previous_page)
    except (TypeError, ValueError):
        previous_page = 0
    if previous_page < 1:
        previous_page = 1
    if previous_page > len(all_image_annotations):
        previous_page = max(1, len(all_image_annotations))

    previous_page_zero_index = previous_page - 1

    if not current_page:
        current_page = 1

    # Derive image_height, image_width from image shape; orientation from object
    img = page_image_annotator_object.get("image")
    image_height = page_image_annotator_object.get("image_height")
    image_width = page_image_annotator_object.get("image_width")
    if isinstance(img, np.ndarray) and img.size > 0:
        # shape is (height, width, channels)
        image_height = int(img.shape[0])
        image_width = int(img.shape[1])
        page_image_annotator_object["image_height"] = image_height
        page_image_annotator_object["image_width"] = image_width
    orientation = _normalize_view_orientation(
        page_image_annotator_object.get("orientation")
    )
    view_orientation = orientation

    # Transform box coordinates from current orientation back to orientation 0.
    page_width, page_height = _resolve_page_image_dims(
        page_sizes, previous_page, image_width, image_height
    )
    if orientation in (1, 2, 3) and page_width and page_height:
        _transform_annotator_boxes_to_orientation_0(
            page_image_annotator_object.get("boxes") or [],
            orientation,
            page_width,
            page_height,
        )
        page_image_annotator_object["orientation"] = 0

    # Boxes arrive from the annotator in absolute image pixels; the review pipeline
    # stores them relative to the page. Keep a pre-conversion copy so a bad dim
    # (which would clip every edge to 1.0) can be rolled back.
    incoming_boxes_raw = list(page_image_annotator_object.get("boxes") or [])
    boxes_before_convert = [
        dict(box) for box in incoming_boxes_raw if isinstance(box, dict)
    ]
    if clear_all is False:
        page_width, page_height = _resolve_page_image_dims(
            page_sizes, previous_page, image_width, image_height
        )
        _convert_annotator_boxes_to_relative(
            page_image_annotator_object.get("boxes") or [],
            page_width,
            page_height,
        )
        converted = page_image_annotator_object.get("boxes") or []
        if (
            boxes_before_convert
            and not _annotator_boxes_are_collapsed(boxes_before_convert)
            and _annotator_boxes_are_collapsed(converted)
        ):
            print(
                "Warning: coordinate conversion collapsed annotator boxes for page "
                f"{previous_page}; keeping pre-conversion coordinates."
            )
            page_image_annotator_object["boxes"] = boxes_before_convert

    # This replaces the numpy array image object with the image file path
    page_image_annotator_object, all_image_annotations = (
        replace_annotator_object_img_np_array_with_page_sizes_image_path(
            all_image_annotations,
            page_image_annotator_object,
            page_sizes,
            previous_page,
        )
    )

    # Always prefer the stable page_sizes path so review_df page extraction (_N.png)
    # keeps working even when Gradio returns a temp cache path.
    stable_image_path = _resolve_page_image_path(page_sizes, previous_page)
    if stable_image_path:
        page_image_annotator_object["image"] = stable_image_path

    if clear_all is False:
        incoming_boxes = page_image_annotator_object.get("boxes") or []
        existing_page = {}
        existing_boxes = []
        existing_view_orientation = 0
        if 0 <= previous_page_zero_index < len(all_image_annotations):
            existing_page = dict(all_image_annotations[previous_page_zero_index] or {})
            existing_boxes = list(existing_page.get("boxes") or [])
            existing_view_orientation = _normalize_view_orientation(
                existing_page.get("orientation")
            )

        # Guard: empty/zero-area annotator payloads (common on page turns / resize)
        # must not wipe real redactions already stored for this page.
        if existing_boxes and _annotator_boxes_are_collapsed(incoming_boxes):
            boxes_to_store = existing_boxes
            if view_orientation == 0 and existing_view_orientation != 0:
                orientation_to_store = existing_view_orientation
            else:
                orientation_to_store = view_orientation
        else:
            boxes_to_store = incoming_boxes
            orientation_to_store = view_orientation

        # Drop client-only keys so a later coerce cannot re-apply scaleFactor to
        # already-relative stored coordinates (which collapses boxes to ~0).
        # Stamp each box with this page's 1-based index. Newly drawn boxes from the
        # annotator historically omitted ``page`` and shifted ``boxMinSize`` into that
        # slot (often ``1``), so convert_annotation_data_to_dataframe attributed them
        # to page 1 regardless of which page was being edited.
        cleaned_boxes: List[dict] = []
        for box in boxes_to_store:
            if not isinstance(box, dict):
                continue
            clean = dict(box)
            clean.pop("scaleFactor", None)
            clean["page"] = previous_page
            cleaned_boxes.append(clean)
        boxes_to_store = cleaned_boxes

        # Update the existing page dict in place so we keep any extra keys and never
        # replace the whole list entry with a Gradio-only payload.
        updated_page = existing_page if existing_page else {}
        updated_page["boxes"] = boxes_to_store
        if stable_image_path:
            updated_page["image"] = stable_image_path
        elif page_image_annotator_object.get("image") is not None:
            updated_page["image"] = page_image_annotator_object.get("image")
        updated_page["orientation"] = orientation_to_store

        if 0 <= previous_page_zero_index < len(all_image_annotations):
            all_image_annotations[previous_page_zero_index] = updated_page
    else:
        if 0 <= previous_page_zero_index < len(all_image_annotations):
            all_image_annotations[previous_page_zero_index]["boxes"] = list()

    return all_image_annotations, current_page, current_page


def _load_one_page_image_for_redact(
    i: int,
    all_image_annotations: List[AnnotatedImageData],
    page_to_image_path: Dict[int, str],
    input_folder: str,
    file_name_with_ext: str,
) -> Tuple[int, object, bool]:
    """
    Load (and optionally save) the image for page i. Safe to run in a thread.
    Returns (page_index, image, should_close). Caller must close image if should_close.
    """
    image_loc = all_image_annotations[i]["image"]
    should_close = False
    image = None
    if isinstance(image_loc, np.ndarray):
        image = Image.fromarray(image_loc.astype("uint8"))
        should_close = True
    elif isinstance(image_loc, Image.Image):
        image = image_loc
    elif isinstance(image_loc, str):
        path = image_loc
        if not os.path.exists(path):
            path = page_to_image_path.get(i + 1, path)
        try:
            image = Image.open(path)
            should_close = True
        except Exception:
            image = None
    if image is not None and hasattr(image, "save"):
        expected_path = os.path.join(input_folder, f"{file_name_with_ext}_{i}.png")
        if not os.path.exists(expected_path):
            try:
                image.save(expected_path)
            except Exception:
                pass
    return (i, image, should_close)


def apply_redactions_to_review_df_and_files(
    page_image_annotator_object: AnnotatedImageData,
    file_paths: List[str],
    doc: Document,
    all_image_annotations: List[AnnotatedImageData],
    current_page: int,
    review_file_state: pd.DataFrame,
    output_folder: str = OUTPUT_FOLDER,
    save_pdf: bool = True,
    page_sizes: List[dict] = list(),
    input_folder: str = INPUT_FOLDER,
    COMPRESS_REDACTED_PDF: bool = COMPRESS_REDACTED_PDF,
    progress=gr.Progress(track_tqdm=True),
):
    """
    Applies the modified redaction annotations from the UI to the PyMuPDF document
    and exports the updated review files, including the redacted PDF and associated logs.

    Args:
        page_image_annotator_object (AnnotatedImageData): The annotation data for the current page,
                                                          potentially including user modifications.
        file_paths (List[str]): A list of file paths associated with the document, typically
                                including the original PDF and any generated image paths.
        doc (Document): The PyMuPDF Document object representing the PDF file.
        all_image_annotations (List[AnnotatedImageData]): A list containing annotation data
                                                          for all pages of the document.
        current_page (int): The 1-based index of the page currently being processed or viewed.
        review_file_state (pd.DataFrame): A Pandas DataFrame holding the current state of
                                          redaction reviews, reflecting user selections.
        output_folder (str, optional): The directory where output files (redacted PDFs,
                                       log files) will be saved. Defaults to OUTPUT_FOLDER.
        save_pdf (bool, optional): If True, the redacted PDF will be saved. Defaults to True.
        page_sizes (List[dict], optional): A list of dictionaries, each containing size
                                           information (e.g., width, height) for a page.
                                           Defaults to an empty list.
        input_folder (str, optional): The directory where input files are located and where
                                     page images should be saved. Defaults to INPUT_FOLDER.
        COMPRESS_REDACTED_PDF (bool, optional): If True, the output PDF will be compressed.
                                                Defaults to COMPRESS_REDACTED_PDF.
        progress (gr.Progress, optional): Gradio progress object for tracking task progress.
                                          Defaults to gr.Progress(track_tqdm=True).

    Memory notes:
        - With RETURN_PDF_FOR_REVIEW, two full PyMuPDF documents are held by default while
          applying redactions; set env TWO_PASS_REVIEW_PDF_LOW_MEMORY=True to process the
          final and review PDFs in two sequential passes (lower peak RAM, ~2x apply work).
        - Parallel review-CSV build holds chunk DataFrames until concat; del partial_dfs
          after concat reduces peak slightly.

    Returns:
        Tuple[Document, List[AnnotatedImageData], List[str], List[str], pd.DataFrame]:
            - doc: The updated PyMuPDF Document object (potentially redacted).
            - all_image_annotations: The updated list of all image annotations.
            - output_files: A list of paths to the generated output files (e.g., redacted PDF).
            - output_log_files: A list of paths to any generated log files.
            - review_df: The final Pandas DataFrame representing the review state.
    """

    output_files = list()
    output_log_files = list()
    review_df = review_file_state

    # Always use the provided input_folder parameter
    # This ensures images are created in the specified input folder, not in example_data

    page_image_annotator_object = all_image_annotations[current_page - 1]

    # This replaces the numpy array image object with the image file path
    page_image_annotator_object, all_image_annotations = (
        replace_annotator_object_img_np_array_with_page_sizes_image_path(
            all_image_annotations, page_image_annotator_object, page_sizes, current_page
        )
    )
    page_image_annotator_object["image"] = all_image_annotations[current_page - 1][
        "image"
    ]

    if not page_image_annotator_object:
        print("No image annotations object found for page")
        return doc, all_image_annotations, output_files, output_log_files, review_df

    if isinstance(file_paths, str):
        file_paths = [file_paths]

    # Remove empty/blank entries that give meaningless file_extension = ""
    file_paths = [fp for fp in file_paths if fp and fp.strip()]

    # If file_paths is still empty, try to recover the source path from the
    # PyMuPDF Document that was passed in (pdf_doc_state). This handles the
    # common case where doc_full_file_name_textbox is blank because the Review
    # tab was populated programmatically (not via a user upload).
    if not file_paths and hasattr(doc, "name") and doc.name:
        recovered = doc.name
        if os.path.isfile(recovered):
            print(
                f"file_paths was empty; recovering source path from doc.name: {recovered}"
            )
            file_paths = [recovered]

    if not file_paths:
        print("No valid file paths found. Cannot apply redactions.")
        return doc, all_image_annotations, output_files, output_log_files, review_df

    def _run_apply_redactions_loop(file_paths_to_process):
        _out_files = []
        _out_log_files = []
        _review_df = review_file_state
        for file_path in file_paths_to_process:
            pdf_doc = None
            review_pdf_doc = None
            number_of_pages = 0
            _tmp_pdf_path = None
            _profile_page_times = []
            _profile_image_times = []
            file_name_without_ext = get_file_name_without_type(file_path)
            file_name_with_ext = os.path.basename(file_path)
            use_two_pass_pdf = False

            file_extension = os.path.splitext(file_path)[1].lower()

            # If the UI passed only a review CSV (e.g. after duplicate-pages flow),
            # resolve the corresponding PDF so we can save the redacted output.
            if (
                save_pdf is True
                and file_extension == ".csv"
                and "_review_file" in (file_name_without_ext or "")
            ):
                pdf_basename = file_name_with_ext.replace("_review_file.csv", "")
                review_dir = os.path.dirname(file_path)
                if not review_dir:
                    review_dir = output_folder or "."
                candidates = [
                    os.path.join(review_dir, pdf_basename),
                ]
                if output_folder:
                    candidates.append(
                        (output_folder + pdf_basename)
                        if output_folder.endswith(("/", os.sep))
                        else os.path.join(output_folder, pdf_basename)
                    )
                if input_folder:
                    candidates.append(
                        (input_folder + pdf_basename)
                        if input_folder.endswith(("/", os.sep))
                        else os.path.join(input_folder, pdf_basename)
                    )
                for candidate in candidates:
                    if candidate and os.path.isfile(candidate):
                        file_path = candidate
                        file_name_without_ext = get_file_name_without_type(file_path)
                        file_name_with_ext = os.path.basename(file_path)
                        file_extension = os.path.splitext(file_path)[1].lower()
                        break

            # Build page_sizes_df and lookups once per file (reused for PDF redaction and review CSV)
            _t0_page_sizes = time.perf_counter() if PROFILE_REDACTION_APPLY else None
            page_sizes_df = pd.DataFrame(page_sizes) if page_sizes else pd.DataFrame()
            page_to_image_path = {}
            page_to_image_dimensions = {}
            if not page_sizes_df.empty:
                if "page" in page_sizes_df.columns:
                    page_sizes_df = page_sizes_df.copy()
                    page_sizes_df[["page"]] = page_sizes_df[["page"]].apply(
                        pd.to_numeric, errors="coerce"
                    )
                if "image_width" in page_sizes_df.columns:
                    page_sizes_df[["image_width"]] = page_sizes_df[
                        ["image_width"]
                    ].apply(pd.to_numeric, errors="coerce")
                if "image_height" in page_sizes_df.columns:
                    page_sizes_df[["image_height"]] = page_sizes_df[
                        ["image_height"]
                    ].apply(pd.to_numeric, errors="coerce")
                if (
                    "image_path" in page_sizes_df.columns
                    and "page" in page_sizes_df.columns
                ):
                    sub = page_sizes_df[["page", "image_path"]].drop_duplicates("page")
                    for p, path in zip(sub["page"], sub["image_path"]):
                        if pd.notna(p):
                            page_to_image_path[int(p)] = path
                if (
                    "page" in page_sizes_df.columns
                    and "image_width" in page_sizes_df.columns
                    and "image_height" in page_sizes_df.columns
                ):
                    sub = page_sizes_df[
                        ["page", "image_width", "image_height"]
                    ].drop_duplicates("page")
                    for _, row in sub.iterrows():
                        p = row["page"]
                        if pd.notna(p):
                            w, h = row["image_width"], row["image_height"]
                            if pd.notna(w) and pd.notna(h):
                                page_to_image_dimensions[int(p)] = {
                                    "image_width": float(w),
                                    "image_height": float(h),
                                }
            if PROFILE_REDACTION_APPLY:
                _t_page_sizes = time.perf_counter() - _t0_page_sizes
            else:
                _t_page_sizes = 0.0

            if save_pdf is True:
                # If working with image docs
                if (is_pdf(file_path) is False) & (file_extension != ".csv"):
                    image = Image.open(file_path)

                    draw = ImageDraw.Draw(image)

                    output_image_path = (
                        output_folder + file_name_without_ext + "_redacted.png"
                    )
                    # Review-pipeline boxes are stored as relative (0-1) coords
                    # (see update_all_page_annotation_object_based_on_previous_page).
                    # Initial redaction draws absolute pixels; apply must scale here
                    # or PIL gets sub-pixel rectangles and the PNG looks unredacted.
                    img_w, img_h = image.size
                    for img_annotation_box in page_image_annotator_object["boxes"]:
                        try:
                            xmin = float(img_annotation_box["xmin"])
                            ymin = float(img_annotation_box["ymin"])
                            xmax = float(img_annotation_box["xmax"])
                            ymax = float(img_annotation_box["ymax"])
                        except (KeyError, TypeError, ValueError):
                            continue

                        if _box_coords_are_relative(img_annotation_box):
                            xmin *= img_w
                            xmax *= img_w
                            ymin *= img_h
                            ymax *= img_h

                        coords = [xmin, ymin, xmax, ymax]

                        # Match the PDF output path: when USE_GUI_BOX_COLOURS_FOR_OUTPUTS
                        # is False, every box is drawn with CUSTOM_BOX_COLOUR (manually
                        # added boxes otherwise keep the annotator's default black).
                        if USE_GUI_BOX_COLOURS_FOR_OUTPUTS:
                            fill = img_annotation_box.get("color", CUSTOM_BOX_COLOUR)
                        else:
                            fill = CUSTOM_BOX_COLOUR

                        # Parse color: may be (r,g,b) tuple/list or string like "(128, 128, 128)" / "[128 128 128]"
                        if not isinstance(fill, tuple):
                            if isinstance(fill, list) and len(fill) == 3:
                                fill = tuple(fill)
                            elif isinstance(fill, str):
                                from tools.secure_regex_utils import (
                                    safe_extract_rgb_values,
                                )

                                parsed = safe_extract_rgb_values(fill.strip())
                                if parsed is not None:
                                    fill = parsed
                                else:
                                    # Try bracket+space format e.g. "[128 128 128]"
                                    match = re.match(
                                        r"\[\s*(\d{1,3})\s+(\d{1,3})\s+(\d{1,3})\s*\]",
                                        fill.strip(),
                                    )
                                    if match:
                                        r, g, b = (
                                            int(match.group(1)),
                                            int(match.group(2)),
                                            int(match.group(3)),
                                        )
                                        if (
                                            0 <= r <= 255
                                            and 0 <= g <= 255
                                            and 0 <= b <= 255
                                        ):
                                            fill = (r, g, b)
                                        else:
                                            fill = CUSTOM_BOX_COLOUR
                                    else:
                                        fill = CUSTOM_BOX_COLOUR
                            else:
                                try:
                                    fill = tuple(fill)
                                except Exception:
                                    fill = CUSTOM_BOX_COLOUR

                        # Ensure fill is a valid RGB tuple with integer values 0-255
                        # Handle both list and tuple formats, and convert float values to proper RGB
                        if isinstance(fill, (list, tuple)) and len(fill) == 3:
                            # Convert to tuple if it's a list
                            if isinstance(fill, list):
                                fill = tuple(fill)

                            # Check if all elements are valid RGB values
                            valid_rgb = True
                            converted_fill = []

                            for c in fill:
                                if isinstance(c, (int, float)):
                                    # If it's a float between 0-1, convert to 0-255 range
                                    if isinstance(c, float) and 0 <= c <= 1:
                                        converted_fill.append(int(c * 255))
                                    # If it's already an integer 0-255, use as is
                                    elif isinstance(c, int) and 0 <= c <= 255:
                                        converted_fill.append(c)
                                    # If it's a float > 1, assume it's already in 0-255 range
                                    elif isinstance(c, float) and c > 1:
                                        converted_fill.append(int(c))
                                    else:
                                        valid_rgb = False
                                        break
                                else:
                                    valid_rgb = False
                                    break

                            if valid_rgb:
                                fill = tuple(converted_fill)
                            else:
                                print(
                                    f"Invalid color values: {fill}. Defaulting to CUSTOM_BOX_COLOUR."
                                )
                                fill = CUSTOM_BOX_COLOUR
                        else:
                            print(
                                f"Invalid fill format: {fill}. Defaulting to CUSTOM_BOX_COLOUR."
                            )
                            fill = CUSTOM_BOX_COLOUR

                            # Ensure the image is in RGB mode
                        if image.mode not in ("RGB", "RGBA"):
                            image = image.convert("RGB")

                        draw = ImageDraw.Draw(image)

                        draw.rectangle(coords, fill=fill)

                    image.save(output_image_path)
                    _out_files.append(output_image_path)

                    # For image under review, also produce _redacted.pdf and _redactions_for_review.pdf (same as PDF route)
                    if doc is not None and getattr(doc, "page_count", 0) >= 1:
                        try:
                            _tmp_pdf_path = os.path.join(
                                output_folder,
                                file_name_without_ext + "_temp_apply.pdf",
                            )
                            doc.save(_tmp_pdf_path)
                            pdf_doc = pymupdf.open(_tmp_pdf_path)
                            review_pdf_doc = (
                                pymupdf.open(_tmp_pdf_path)
                                if RETURN_PDF_FOR_REVIEW
                                else None
                            )
                            number_of_pages = pdf_doc.page_count
                        except Exception as e:
                            print(f"Failed to create PDFs from image doc: {e}")
                            pdf_doc = None
                            review_pdf_doc = None
                            _tmp_pdf_path = None
                    else:
                        # Fallback: doc not available (e.g. pdf_doc_state is list() or None after initial redaction).
                        # Create one-page PDF from the image file so we still produce both PDFs.
                        try:
                            _tmp_pdf_path = os.path.join(
                                output_folder,
                                file_name_without_ext + "_temp_apply.pdf",
                            )
                            img_pdf = pymupdf.open()
                            img_page = img_pdf.new_page(
                                width=image.width, height=image.height
                            )
                            img_page.insert_image(img_page.rect, filename=file_path)
                            img_pdf.save(_tmp_pdf_path)
                            img_pdf.close()
                            pdf_doc = pymupdf.open(_tmp_pdf_path)
                            review_pdf_doc = (
                                pymupdf.open(_tmp_pdf_path)
                                if RETURN_PDF_FOR_REVIEW
                                else None
                            )
                            number_of_pages = pdf_doc.page_count
                        except Exception as e:
                            print(f"Failed to create PDFs from image file: {e}")
                            pdf_doc = None
                            review_pdf_doc = None
                            _tmp_pdf_path = None

                elif file_extension == ".csv":
                    pdf_doc = list()

                # If working with pdfs
                elif is_pdf(file_path) is True:
                    orig_pdf_file_path = file_path
                    _out_files.append(orig_pdf_file_path)
                    if TWO_PASS_REVIEW_PDF_LOW_MEMORY and RETURN_PDF_FOR_REVIEW:
                        use_two_pass_pdf = True
                        pdf_doc = None
                        review_pdf_doc = None
                        number_of_pages = 0
                    else:
                        pdf_doc = pymupdf.open(file_path)
                        number_of_pages = pdf_doc.page_count
                        if RETURN_PDF_FOR_REVIEW:
                            review_pdf_doc = pymupdf.open(file_path)
                        else:
                            review_pdf_doc = None

                else:
                    print("File type not recognised.")

                # Two-pass PDF: one Document in memory at a time (lower peak RAM).
                if use_two_pass_pdf:
                    for is_final_pass in (True, False):
                        pass_desc = (
                            "Saving final redacted pages"
                            if is_final_pass
                            else "Saving review PDF pages"
                        )
                        pdf_doc = pymupdf.open(file_path)
                        number_of_pages = pdf_doc.page_count
                        _page_iter = (
                            progress.tqdm(
                                range(0, number_of_pages),
                                desc=pass_desc,
                                unit="pages",
                            )
                            if progress is not None
                            else range(0, number_of_pages)
                        )
                        for i in _page_iter:
                            page_annotations = (
                                all_image_annotations[i]
                                if i < len(all_image_annotations)
                                else {}
                            )
                            page_boxes = (
                                page_annotations.get("boxes")
                                if isinstance(page_annotations, dict)
                                else []
                            )
                            has_boxes = bool(page_boxes and len(page_boxes) > 0)
                            image = None
                            image_should_close = False
                            if has_boxes:
                                if PROFILE_REDACTION_APPLY:
                                    _t_img0 = time.perf_counter()
                                try:
                                    _, image, image_should_close = (
                                        _load_one_page_image_for_redact(
                                            i,
                                            all_image_annotations,
                                            page_to_image_path,
                                            input_folder,
                                            file_name_with_ext,
                                        )
                                    )
                                except Exception:
                                    image, image_should_close = None, False
                                if image is None:
                                    image_should_close = False
                                if PROFILE_REDACTION_APPLY:
                                    _profile_image_times.append(
                                        time.perf_counter() - _t_img0
                                    )
                            elif PROFILE_REDACTION_APPLY:
                                _profile_image_times.append(0.0)
                            pymupdf_page = pdf_doc.load_page(i)
                            current_cropbox = pymupdf_page.cropbox
                            pymupdf_page.set_cropbox(pymupdf_page.mediabox)
                            annots_to_remove = [
                                a
                                for a in pymupdf_page.annots()
                                if a.type[0] == pymupdf.PDF_ANNOT_REDACT
                            ]
                            for annot in annots_to_remove:
                                pymupdf_page.delete_annot(annot)
                            dims = page_to_image_dimensions.get(i + 1)
                            if has_boxes:
                                if PROFILE_REDACTION_APPLY:
                                    _t_redact0 = time.perf_counter()
                                pymupdf_page = redact_page_with_pymupdf(
                                    page=pymupdf_page,
                                    page_annotations=all_image_annotations[i],
                                    image=image,
                                    original_cropbox=current_cropbox,
                                    page_sizes_df=page_sizes_df,
                                    return_pdf_for_review=not is_final_pass,
                                    return_pdf_end_of_redaction=False,
                                    input_folder=input_folder,
                                    image_dimensions_override=dims,
                                    review_page=None,
                                )
                                if PROFILE_REDACTION_APPLY:
                                    _profile_page_times.append(
                                        time.perf_counter() - _t_redact0
                                    )
                            else:
                                set_cropbox_safely(pymupdf_page, current_cropbox)
                                pymupdf_page.clean_contents()
                                if PROFILE_REDACTION_APPLY:
                                    _profile_page_times.append(0.0)
                            if image_should_close and image is not None:
                                try:
                                    image.close()
                                except Exception:
                                    pass
                            image = None
                        out_pdf = (
                            output_folder
                            + file_name_without_ext
                            + (
                                "_redacted.pdf"
                                if is_final_pass
                                else "_redactions_for_review.pdf"
                            )
                        )
                        save_pdf_with_or_without_compression(
                            pdf_doc, out_pdf, COMPRESS_REDACTED_PDF
                        )
                        _out_files.append(out_pdf)
                        pdf_doc.close()
                        pdf_doc = None
                        if number_of_pages >= 30:
                            gc.collect()
                    review_pdf_doc = None
                    progress(0.9, "Saving output files")

                # Run page loop for both PDF and image (when doc was converted to temp PDF)
                elif (
                    pdf_doc is not None
                    and hasattr(pdf_doc, "page_count")
                    and not isinstance(pdf_doc, list)
                    and number_of_pages > 0
                ):
                    # page_sizes_df and page_to_image_path / page_to_image_dimensions
                    # already built once per file above

                    # Load images on demand per page (avoids holding all N images in memory).
                    # PyMuPDF is not thread-safe for document modification, so redaction stays sequential.
                    _page_iter = (
                        progress.tqdm(
                            range(0, number_of_pages),
                            desc="Saving redacted pages to file",
                            unit="pages",
                        )
                        if progress is not None
                        else range(0, number_of_pages)
                    )
                    for i in _page_iter:
                        page_annotations = (
                            all_image_annotations[i]
                            if i < len(all_image_annotations)
                            else {}
                        )
                        page_boxes = (
                            page_annotations.get("boxes")
                            if isinstance(page_annotations, dict)
                            else []
                        )
                        has_boxes = bool(page_boxes and len(page_boxes) > 0)

                        # Load image only when page has redaction boxes (avoids I/O for blank pages).
                        image = None
                        image_should_close = False
                        if has_boxes:
                            if PROFILE_REDACTION_APPLY:
                                _t_img0 = time.perf_counter()
                            try:
                                _, image, image_should_close = (
                                    _load_one_page_image_for_redact(
                                        i,
                                        all_image_annotations,
                                        page_to_image_path,
                                        input_folder,
                                        file_name_with_ext,
                                    )
                                )
                            except Exception:
                                image, image_should_close = None, False
                            if image is None:
                                image_should_close = False
                            if PROFILE_REDACTION_APPLY:
                                _profile_image_times.append(
                                    time.perf_counter() - _t_img0
                                )
                        elif PROFILE_REDACTION_APPLY:
                            _profile_image_times.append(0.0)

                        pymupdf_page = pdf_doc.load_page(i)
                        current_cropbox = pymupdf_page.cropbox
                        pymupdf_page.set_cropbox(pymupdf_page.mediabox)

                        # Remove existing redaction annotations (collect first to avoid iterator issues)
                        annots_to_remove = [
                            a
                            for a in pymupdf_page.annots()
                            if a.type[0] == pymupdf.PDF_ANNOT_REDACT
                        ]
                        for annot in annots_to_remove:
                            pymupdf_page.delete_annot(annot)

                        # Precomputed dimensions for this page (avoids .loc in redact_page_with_pymupdf)
                        dims = page_to_image_dimensions.get(i + 1)

                        review_pymupdf_page = None
                        if RETURN_PDF_FOR_REVIEW and review_pdf_doc:
                            review_pymupdf_page = review_pdf_doc.load_page(i)
                            review_pymupdf_page.set_cropbox(
                                review_pymupdf_page.mediabox
                            )
                            review_annots_to_remove = [
                                a
                                for a in review_pymupdf_page.annots()
                                if a.type[0] == pymupdf.PDF_ANNOT_REDACT
                            ]
                            for annot in review_annots_to_remove:
                                review_pymupdf_page.delete_annot(annot)

                        # Single pass: apply redactions to both final and (if requested) review page.
                        if has_boxes:
                            if PROFILE_REDACTION_APPLY:
                                _t_redact0 = time.perf_counter()
                            pymupdf_page = redact_page_with_pymupdf(
                                page=pymupdf_page,
                                page_annotations=all_image_annotations[i],
                                image=image,
                                original_cropbox=current_cropbox,
                                page_sizes_df=page_sizes_df,
                                return_pdf_for_review=bool(review_pymupdf_page is None),
                                return_pdf_end_of_redaction=False,
                                input_folder=input_folder,
                                image_dimensions_override=dims,
                                review_page=review_pymupdf_page,
                            )
                            if PROFILE_REDACTION_APPLY:
                                _profile_page_times.append(
                                    time.perf_counter() - _t_redact0
                                )
                        else:
                            set_cropbox_safely(pymupdf_page, current_cropbox)
                            pymupdf_page.clean_contents()
                            if review_pymupdf_page is not None:
                                set_cropbox_safely(review_pymupdf_page, current_cropbox)
                                review_pymupdf_page.clean_contents()
                            if PROFILE_REDACTION_APPLY:
                                _profile_page_times.append(0.0)

                        # Close image immediately to free memory before next page
                        if image_should_close and image is not None:
                            try:
                                image.close()
                            except Exception:
                                pass
                        image = None

                if not use_two_pass_pdf:
                    progress(0.9, "Saving output files")

                    if pdf_doc:
                        # Save final redacted PDF
                        out_pdf_file_path = (
                            output_folder + file_name_without_ext + "_redacted.pdf"
                        )
                        save_pdf_with_or_without_compression(
                            pdf_doc, out_pdf_file_path, COMPRESS_REDACTED_PDF
                        )
                        _out_files.append(out_pdf_file_path)
                        pdf_doc.close()
                        pdf_doc = None
                        if number_of_pages >= 30:
                            gc.collect()

                        # Save review PDF if RETURN_PDF_FOR_REVIEW is True

                        if RETURN_PDF_FOR_REVIEW and review_pdf_doc:
                            output_file_name = (
                                file_name_without_ext + "_redactions_for_review.pdf"
                            )
                            out_review_pdf_file_path = output_folder + output_file_name
                            print("Saving PDF file for review:", output_file_name)
                            save_pdf_with_or_without_compression(
                                review_pdf_doc,
                                out_review_pdf_file_path,
                                COMPRESS_REDACTED_PDF,
                            )
                            _out_files.append(out_review_pdf_file_path)
                            review_pdf_doc.close()
                            review_pdf_doc = None
                            if number_of_pages >= 30:
                                gc.collect()

                        # Remove temp PDF used for image->PDF route
                        if _tmp_pdf_path and os.path.isfile(_tmp_pdf_path):
                            try:
                                os.remove(_tmp_pdf_path)
                            except Exception:
                                pass

                    else:
                        print("PDF input not found. Outputs not saved to PDF.")

            # If save_pdf is not true, then add the original pdf to the output files
            else:
                if is_pdf(file_path) is True:
                    orig_pdf_file_path = file_path
                    _out_files.append(orig_pdf_file_path)

            _t_review_csv = 0.0
            try:
                if PROFILE_REDACTION_APPLY:
                    _t_review0 = time.perf_counter()
                if (
                    ENABLE_REVIEW_CSV_PARALLELISM
                    and len(all_image_annotations) >= REVIEW_CSV_PARALLEL_MIN_PAGES
                ):
                    chunk_size = REVIEW_CSV_PAGES_PER_CHUNK
                    chunks = [
                        all_image_annotations[i : i + chunk_size]
                        for i in range(0, len(all_image_annotations), chunk_size)
                    ]
                    with ThreadPoolExecutor(
                        max_workers=min(MAX_WORKERS, len(chunks))
                    ) as executor:
                        partial_dfs = list(
                            executor.map(convert_annotation_data_to_dataframe, chunks)
                        )
                    combined = _concat_frames_without_all_na_warning(
                        partial_dfs, ignore_index=True
                    )
                    del partial_dfs
                    _review_df = convert_annotation_json_to_review_df(
                        all_image_annotations,
                        review_file_state.copy(),
                        page_sizes=page_sizes,
                        prebuilt_df=combined,
                    )
                else:
                    _review_df = convert_annotation_json_to_review_df(
                        all_image_annotations,
                        review_file_state.copy(),
                        page_sizes=page_sizes,
                    )

                out_review_file_file_path = (
                    output_folder + file_name_with_ext + "_review_file.csv"
                )
                review_cols = [
                    "image",
                    "page",
                    "label",
                    "color",
                    "xmin",
                    "ymin",
                    "xmax",
                    "ymax",
                    "text",
                    "id",
                ]

                if USE_POLARS_FOR_REVIEW and not _review_df.empty:
                    coord_cols = ["xmin", "xmax", "ymin", "ymax"]
                    cols_to_convert = coord_cols + ["page"]
                    temp_pd = _review_df.copy()
                    for col in cols_to_convert:
                        if col in temp_pd.columns:
                            temp_pd[col] = pd.to_numeric(temp_pd[col], errors="coerce")
                    for col in temp_pd.columns:
                        if col not in cols_to_convert and temp_pd[col].dtype == object:
                            temp_pd[col] = temp_pd[col].astype(str)
                    pl_df = pl.from_pandas(temp_pd)
                    pl_df = divide_coordinates_by_page_sizes_pl(pl_df, page_sizes_df)
                    pl_df = pl_df.select([c for c in review_cols if c in pl_df.columns])
                    pl_df.write_csv(out_review_file_file_path)
                    _review_df = pl_df.to_pandas()
                    if "page" in _review_df.columns and not _review_df.empty:
                        _review_df["page"] = pd.to_numeric(
                            _review_df["page"], errors="coerce"
                        )
                        _review_df["page"] = _review_df["page"].astype("Int64")
                    for c in coord_cols:
                        if c in _review_df.columns:
                            _review_df[c] = _review_df[c].astype(float)
                else:
                    _review_df = divide_coordinates_by_page_sizes(
                        _review_df, page_sizes_df
                    )
                    _review_df = _review_df[review_cols]
                    _review_df.to_csv(out_review_file_file_path, index=None)

                _out_files.append(out_review_file_file_path)
                if PROFILE_REDACTION_APPLY:
                    _t_review_csv = time.perf_counter() - _t_review0

            except Exception as e:
                print(
                    "In apply redactions function, could not save annotations to csv file:",
                    e,
                )
            if PROFILE_REDACTION_APPLY:
                _total_page = sum(_profile_page_times)
                _total_img = sum(_profile_image_times)
                print(
                    "[PROFILE_REDACTION_APPLY] file=%s | page_sizes=%.3fs | image_load_total=%.3fs | redact_pages_total=%.3fs | review_csv=%.3fs"
                    % (
                        file_name_with_ext or file_path,
                        _t_page_sizes,
                        _total_img,
                        _total_page,
                        _t_review_csv,
                    )
                )

        return (_out_files, _out_log_files, _review_df)

    if ENABLE_PARALLEL_FILES_APPLY_REDACTIONS and len(file_paths) > 1:
        with ThreadPoolExecutor(
            max_workers=min(MAX_WORKERS, len(file_paths))
        ) as executor:
            futures = [
                executor.submit(_run_apply_redactions_loop, [fp]) for fp in file_paths
            ]
            for fut in as_completed(futures):
                o_f, o_l, rev_df = fut.result()
                output_files.extend(o_f)
                output_log_files.extend(o_l)
                review_df = rev_df
    else:
        o_f, o_l, review_df = _run_apply_redactions_loop(file_paths)
        output_files.extend(o_f)
        output_log_files.extend(o_l)

    # Page navigation / silent save passes save_pdf=False. Refreshing the Gradio File
    # widget then reflows the Review tab and the annotator's ResizeObserver can call
    # setScaleFactor(~0), which zeroes every visible box ~0.5s after they appear.
    # Also skip log file output refresh for the same reason.
    # Still return review_df so "Save current page" and similar silent saves refresh the table.
    if not save_pdf:
        return doc, all_image_annotations, gr.skip(), gr.skip(), review_df

    return doc, all_image_annotations, output_files, output_log_files, review_df


def apply_redactions_to_review_df_and_files_for_review_ui(
    file_paths: List[str],
    doc: Document,
    all_image_annotations: List[AnnotatedImageData],
    current_page: int,
    review_file_state: pd.DataFrame,
    output_folder: str = OUTPUT_FOLDER,
    save_pdf: bool = True,
    page_sizes: List[dict] = list(),
    input_folder: str = INPUT_FOLDER,
    COMPRESS_REDACTED_PDF: bool = COMPRESS_REDACTED_PDF,
    progress=gr.Progress(track_tqdm=True),
):
    """
    Review-tab apply without an ``image_annotator`` input (avoids Gradio preprocess on
    stale ``/tmp/gradio_tmp`` page images). Uses ``all_image_annotations`` state.
    """
    return apply_redactions_to_review_df_and_files(
        None,
        file_paths,
        doc,
        all_image_annotations,
        current_page,
        review_file_state,
        output_folder,
        save_pdf,
        page_sizes,
        input_folder,
        COMPRESS_REDACTED_PDF,
        progress,
    )


def get_boxes_json(annotations: AnnotatedImageData):
    return annotations["boxes"]


def update_all_entity_df_dropdowns(
    df: pd.DataFrame,
    label_dropdown_value: str,
    page_dropdown_value: str,
    text_dropdown_value: str,
):
    """
    Update all dropdowns based on rows that exist in a dataframe
    """

    if isinstance(label_dropdown_value, str):
        label_dropdown_value = [label_dropdown_value]
    if isinstance(page_dropdown_value, str):
        page_dropdown_value = [page_dropdown_value]
    if isinstance(text_dropdown_value, str):
        text_dropdown_value = [text_dropdown_value]

    # Guard against empty lists (e.g. from Gradio when nothing is selected)
    if not label_dropdown_value:
        label_dropdown_value = ["ALL"]
    if not text_dropdown_value:
        text_dropdown_value = ["ALL"]
    if not page_dropdown_value:
        page_dropdown_value = ["1"]

    filtered_df = df.copy()

    if not label_dropdown_value[0]:
        label_dropdown_value[0] = "ALL"
    if not text_dropdown_value[0]:
        text_dropdown_value[0] = "ALL"
    if not page_dropdown_value[0]:
        page_dropdown_value[0] = "1"

    recogniser_entities_for_drop = update_dropdown_list_based_on_dataframe(
        filtered_df, "label"
    )
    text_entities_for_drop = update_dropdown_list_based_on_dataframe(
        filtered_df, "text"
    )
    page_entities_for_drop = update_dropdown_list_based_on_dataframe(
        filtered_df, "page"
    )

    return (
        gr.update(
            value=label_dropdown_value[0],
            choices=recogniser_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
        gr.update(
            value=text_dropdown_value[0],
            choices=text_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
        gr.update(
            value=page_dropdown_value[0],
            choices=page_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
    )


def update_entities_df_recogniser_entities(
    choice: str, df: pd.DataFrame, page_dropdown_value: str, text_dropdown_value: str
):
    """
    Update the rows in a dataframe depending on the user choice from a dropdown
    """

    if isinstance(choice, str):
        choice = [choice]
    if isinstance(page_dropdown_value, str):
        page_dropdown_value = [page_dropdown_value]
    if isinstance(text_dropdown_value, str):
        text_dropdown_value = [text_dropdown_value]

    filtered_df = df.copy()

    # Apply filtering based on dropdown selections
    if "ALL" not in page_dropdown_value:
        filtered_df = filtered_df[
            filtered_df["page"].astype(str).isin(page_dropdown_value)
        ]

    if "ALL" not in text_dropdown_value:
        filtered_df = filtered_df[
            filtered_df["text"].astype(str).isin(text_dropdown_value)
        ]

    if "ALL" not in choice:
        filtered_df = filtered_df[filtered_df["label"].astype(str).isin(choice)]

    if not choice[0]:
        choice[0] = "ALL"
    if not text_dropdown_value[0]:
        text_dropdown_value[0] = "ALL"
    if not page_dropdown_value[0]:
        page_dropdown_value[0] = "1"

    # recogniser_entities_for_drop = update_dropdown_list_based_on_dataframe(
    #     filtered_df, "label"
    # )
    # gr.Dropdown(
    #     value=choice[0],
    #     choices=recogniser_entities_for_drop,
    #     allow_custom_value=True,
    #     interactive=True,
    # )

    text_entities_for_drop = update_dropdown_list_based_on_dataframe(
        filtered_df, "text"
    )
    page_entities_for_drop = update_dropdown_list_based_on_dataframe(
        filtered_df, "page"
    )

    return (
        filtered_df,
        gr.update(
            value=text_dropdown_value[0],
            choices=text_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
        gr.update(
            value=page_dropdown_value[0],
            choices=page_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
    )


def update_entities_df_page(
    choice: str, df: pd.DataFrame, label_dropdown_value: str, text_dropdown_value: str
):
    """
    Update the rows in a dataframe depending on the user choice from a dropdown
    """
    if isinstance(choice, str):
        choice = [choice]
    elif not isinstance(choice, list):
        choice = [str(choice)]
    if isinstance(label_dropdown_value, str):
        label_dropdown_value = [label_dropdown_value]
    elif not isinstance(label_dropdown_value, list):
        label_dropdown_value = [str(label_dropdown_value)]
    if isinstance(text_dropdown_value, str):
        text_dropdown_value = [text_dropdown_value]
    elif not isinstance(text_dropdown_value, list):
        text_dropdown_value = [str(text_dropdown_value)]

    filtered_df = df.copy()

    # Apply filtering based on dropdown selections
    if "ALL" not in text_dropdown_value:
        filtered_df = filtered_df[
            filtered_df["text"].astype(str).isin(text_dropdown_value)
        ]

    if "ALL" not in label_dropdown_value:
        filtered_df = filtered_df[
            filtered_df["label"].astype(str).isin(label_dropdown_value)
        ]

    if "ALL" not in choice:
        filtered_df = filtered_df[filtered_df["page"].astype(str).isin(choice)]

    recogniser_entities_for_drop = update_dropdown_list_based_on_dataframe(
        filtered_df, "label"
    )
    text_entities_for_drop = update_dropdown_list_based_on_dataframe(
        filtered_df, "text"
    )

    return (
        filtered_df,
        gr.update(
            value=label_dropdown_value[0],
            choices=recogniser_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
        gr.update(
            value=text_dropdown_value[0],
            choices=text_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
    )


def update_redact_choice_df_from_page_dropdown(choice: str, df: pd.DataFrame):
    """
    Update the rows in a dataframe depending on the user choice from a dropdown
    """
    if isinstance(choice, str):
        choice = [choice]
    elif not isinstance(choice, list):
        choice = [str(choice)]

    if "index" not in df.columns:
        df["index"] = df.index

    filtered_df = df[
        [
            "page",
            "line",
            "word_text",
            "index",
        ]
    ].copy()

    # Apply filtering based on dropdown selections
    if "ALL" not in choice:
        filtered_df = filtered_df.loc[filtered_df["page"].astype(str).isin(choice)]

    # page_entities_for_drop = update_dropdown_list_based_on_dataframe(
    #     filtered_df, "page"
    # )
    # gr.Dropdown(
    #     value=choice[0],
    #     choices=page_entities_for_drop,
    #     allow_custom_value=True,
    #     interactive=True,
    # )

    return filtered_df


def update_entities_df_text(
    choice: str, df: pd.DataFrame, label_dropdown_value: str, page_dropdown_value: str
):
    """
    Update the rows in a dataframe depending on the user choice from a dropdown
    """
    if isinstance(choice, str):
        choice = [choice]
    if isinstance(label_dropdown_value, str):
        label_dropdown_value = [label_dropdown_value]
    if isinstance(page_dropdown_value, str):
        page_dropdown_value = [page_dropdown_value]

    filtered_df = df.copy()

    # Apply filtering based on dropdown selections
    if "ALL" not in page_dropdown_value:
        filtered_df = filtered_df[
            filtered_df["page"].astype(str).isin(page_dropdown_value)
        ]

    if "ALL" not in label_dropdown_value:
        filtered_df = filtered_df[
            filtered_df["label"].astype(str).isin(label_dropdown_value)
        ]

    if "ALL" not in choice:
        filtered_df = filtered_df[filtered_df["text"].astype(str).isin(choice)]

    recogniser_entities_for_drop = update_dropdown_list_based_on_dataframe(
        filtered_df, "label"
    )
    page_entities_for_drop = update_dropdown_list_based_on_dataframe(
        filtered_df, "page"
    )

    return (
        filtered_df,
        gr.update(
            value=label_dropdown_value[0],
            choices=recogniser_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
        gr.update(
            value=page_dropdown_value[0],
            choices=page_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
    )


def reset_dropdowns(df: pd.DataFrame):
    """
    Return Gradio dropdown objects with value 'ALL'.
    """
    recogniser_entities_for_drop = update_dropdown_list_based_on_dataframe(df, "label")
    text_entities_for_drop = update_dropdown_list_based_on_dataframe(df, "text")
    page_entities_for_drop = update_dropdown_list_based_on_dataframe(df, "page")

    return (
        gr.update(
            value="ALL",
            choices=recogniser_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
        gr.update(
            value="ALL",
            choices=text_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
        gr.update(
            value="ALL",
            choices=page_entities_for_drop,
            allow_custom_value=True,
            interactive=True,
        ),
    )


def increase_bottom_page_count_based_on_top(page_number: int):
    return int(page_number)


def df_select_callback_dataframe_row_ocr_with_words(
    df: pd.DataFrame, evt: gr.SelectData
):

    # Cells can arrive as floats (float64 column after the Gradio JSON
    # round-trip) or None/NaN for missing values; coerce safely.
    row_value_page = _coerce_select_cell_int(evt.row_value[0])  # page number value
    row_value_line = _coerce_select_cell_int(evt.row_value[1])  # line number value
    row_value_text = evt.row_value[2]  # word text value

    row_value_index = _coerce_select_cell_int(evt.row_value[3])  # index value

    row_value_df = pd.DataFrame(
        data={
            "page": [row_value_page],
            "line": [row_value_line],
            "word_text": [row_value_text],
            "index": [row_value_index],
        }
    )
    row_value_df = _ensure_numeric_columns(
        row_value_df, ["page", "line", "index"], integer=True
    )

    return row_value_df, row_value_text


def df_select_callback_dataframe_row(df: pd.DataFrame, evt: gr.SelectData):

    row_value_page = _coerce_select_cell_int(evt.row_value[0])  # page number value
    row_value_label = evt.row_value[1]  # This is the label number value
    row_value_text = evt.row_value[2]  # This is the text number value
    row_value_id = evt.row_value[3]  # This is the text number value

    row_value_df = pd.DataFrame(
        data={
            "page": [row_value_page],
            "label": [row_value_label],
            "text": [row_value_text],
            "id": [row_value_id],
        }
    )
    row_value_df = _ensure_numeric_columns(row_value_df, ["page"], integer=True)

    return row_value_df, row_value_text


def df_select_callback_textract_api(df: pd.DataFrame, evt: gr.SelectData):

    row_value_job_id = evt.row_value[0]  # This is the page number value
    # row_value_label = evt.row_value[1] # This is the label number value
    row_value_job_type = evt.row_value[2]  # This is the text number value

    row_value_df = pd.DataFrame(
        data={"job_id": [row_value_job_id], "label": [row_value_job_type]}
    )

    return row_value_job_id, row_value_job_type, row_value_df


def df_select_callback_cost(df: pd.DataFrame, evt: gr.SelectData):

    row_value_code = evt.row_value[0]  # This is the value for cost code
    # row_value_label = evt.row_value[1] # This is the label number value

    # row_value_df = pd.DataFrame(data={"page":[row_value_code], "label":[row_value_label]})

    return row_value_code


def df_select_callback_ocr(df: pd.DataFrame, evt: gr.SelectData):

    # This feeds the gr.Number page component directly, so a missing page
    # falls back to page 1 rather than pd.NA (which gr.Number cannot round).
    row_value_page = _coerce_select_cell_int(evt.row_value[0], default=1)
    row_value_text = evt.row_value[1]  # This is the text contents

    row_value_df = pd.DataFrame(
        data={"page": [row_value_page], "text": [row_value_text]}
    )

    return row_value_page, row_value_df


# When a user selects a row in the duplicate results table
def store_duplicate_selection(evt: gr.SelectData):
    if not evt.empty:
        selected_index = evt.index[0]
    else:
        selected_index = None

    return selected_index


def get_all_rows_with_same_text(df: pd.DataFrame, text: str):
    """
    Get all rows with the same text as the selected row
    """
    if text:
        # Get all rows with the same text as the selected row
        return df.loc[df["text"] == text]
    else:
        return pd.DataFrame(columns=["page", "label", "text", "id"])


def get_all_rows_with_same_text_redact(df: pd.DataFrame, text: str):
    """
    Get all rows with the same text as the selected row for redaction tasks
    """
    if "index" not in df.columns:
        df["index"] = df.index

    if text and not df.empty:
        # Get all rows with the same text as the selected row
        return df.loc[df["word_text"] == text]
    else:
        return pd.DataFrame(
            columns=[
                "page",
                "line",
                "label",
                "word_text",
                "word_x0",
                "word_y0",
                "word_x1",
                "word_y1",
                "index",
            ]
        )


def update_selected_review_df_row_colour(
    redaction_row_selection: pd.DataFrame,
    review_df: pd.DataFrame,
    previous_id: str = "",
    previous_colour: str = "(0, 0, 0)",
    colour: str = "(1, 0, 255)",
) -> tuple[pd.DataFrame, str, str]:
    """
    Update the colour of a single redaction box based on the values in a selection row
    (Optimized Version)
    """

    # Ensure 'color' column exists, default to previous_colour if previous_id is provided
    if "color" not in review_df.columns:
        review_df["color"] = previous_colour if previous_id else "(0, 0, 0)"

    # Ensure 'id' column exists
    if "id" not in review_df.columns:
        # Assuming fill_missing_ids is a defined function that returns a DataFrame
        # It's more efficient if this is handled outside if possible,
        # or optimized internally.
        print("Warning: 'id' column not found. Calling fill_missing_ids.")
        review_df = fill_missing_ids(
            review_df
        )  # Keep this if necessary, but note it can be slow

    # --- Optimization 1 & 2: Reset existing highlight colours using vectorized assignment ---
    # Reset the color of the previously highlighted row
    if previous_id and previous_id in review_df["id"].values:
        review_df.loc[review_df["id"] == previous_id, "color"] = previous_colour

    # Reset the color of any row that currently has the highlight colour (handle cases where previous_id might not have been tracked correctly)
    # Convert to string for comparison only if the dtype might be mixed or not purely string
    # If 'color' is consistently string, the .astype(str) might be avoidable.
    # Assuming color is consistently string format like '(R, G, B)'
    review_df.loc[review_df["color"] == colour, "color"] = "(0, 0, 0)"

    if not redaction_row_selection.empty and not review_df.empty:
        use_id = (
            "id" in redaction_row_selection.columns
            and "id" in review_df.columns
            and not redaction_row_selection["id"].isnull().all()
            and not review_df["id"].isnull().all()
        )

        selected_merge_cols = ["id"] if use_id else ["label", "page", "text"]

        # --- Optimization 3: Use inner merge directly ---
        # Merge to find rows in review_df that match redaction_row_selection
        aligned_review, aligned_selection = _align_merge_key_columns(
            review_df,
            redaction_row_selection[selected_merge_cols],
            selected_merge_cols,
        )
        merged_reviews = aligned_review.merge(
            aligned_selection,
            on=selected_merge_cols,
            how="inner",  # Use inner join as we only care about matches
        )

        if not merged_reviews.empty:
            # Assuming we only expect one match for highlighting a single row
            # If multiple matches are possible and you want to highlight all,
            # the logic for previous_id and previous_colour needs adjustment.
            new_previous_colour = str(merged_reviews["color"].iloc[0])
            new_previous_id = merged_reviews["id"].iloc[0]

            # --- Optimization 1 & 2: Update color of the matched row using vectorized assignment ---

            if use_id:
                # Faster update if using unique 'id' as merge key
                review_df.loc[review_df["id"].isin(merged_reviews["id"]), "color"] = (
                    colour
                )
            else:
                # Keys already aligned (str page vs int page); update the aligned copy.
                def create_merge_key(df, cols):
                    return df[cols].astype(str).agg("_".join, axis=1)

                review_df_key = create_merge_key(aligned_review, selected_merge_cols)
                merged_reviews_key = create_merge_key(
                    merged_reviews, selected_merge_cols
                )

                aligned_review.loc[review_df_key.isin(merged_reviews_key), "color"] = (
                    colour
                )
                review_df = aligned_review

            previous_colour = new_previous_colour
            previous_id = new_previous_id
        else:
            # No rows matched the selection
            print("No reviews found matching selection criteria")

            previous_colour = (
                "(0, 0, 0)"  # Reset previous_colour as no row was highlighted
            )
            previous_id = ""  # Reset previous_id

    else:
        # If selection is empty, reset any existing highlights
        review_df.loc[review_df["color"] == colour, "color"] = "(0, 0, 0)"
        previous_colour = "(0, 0, 0)"
        previous_id = ""

    # Ensure column order is maintained if necessary, though pandas generally preserves order
    # Creating a new DataFrame here might involve copying data, consider if this is strictly needed.
    if set(
        [
            "image",
            "page",
            "label",
            "color",
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "text",
            "id",
        ]
    ).issubset(review_df.columns):
        review_df = review_df[
            [
                "image",
                "page",
                "label",
                "color",
                "xmin",
                "ymin",
                "xmax",
                "ymax",
                "text",
                "id",
            ]
        ]
    else:
        print(
            "Warning: Not all expected columns are present in review_df for reordering."
        )

    return review_df, previous_id, previous_colour


def _update_one_page_boxes_color(
    page_idx: int,
    image_obj: dict,
    selection_set: set,
    colour: tuple,
) -> Tuple[int, dict]:
    """Process one page's boxes for color update; safe to run in a thread."""
    out = {
        "image": image_obj.get("image"),
        "boxes": [
            {
                **box,
                "color": (
                    colour
                    if (page_idx, box["label"]) in selection_set
                    else box["color"]
                ),
            }
            for box in image_obj.get("boxes", [])
        ],
    }
    return (page_idx, out)


def update_boxes_color(
    images: list, redaction_row_selection: pd.DataFrame, colour: tuple = (0, 255, 0)
):
    """
    Update the color of bounding boxes in the images list based on redaction_row_selection.

    Parameters:
    - images (list): List of dictionaries containing image paths and box metadata.
    - redaction_row_selection (pd.DataFrame): DataFrame with 'page', 'label', and optionally 'text' columns.
    - colour (tuple): RGB tuple for the new color.

    Returns:
    - Updated list with modified colors.
    """
    selection_set = set(
        zip(redaction_row_selection["page"], redaction_row_selection["label"])
    )
    if not images:
        return images

    max_workers = min(MAX_WORKERS, len(images))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(
            executor.map(
                lambda i_obj: _update_one_page_boxes_color(
                    i_obj[0], i_obj[1], selection_set, colour
                ),
                [(idx, img) for idx, img in enumerate(images)],
            )
        )
    ordered = sorted(results, key=lambda x: x[0])
    return [out for _, out in ordered]


def update_other_annotator_number_from_current(page_number_first_counter: int):
    return page_number_first_counter


def convert_image_coords_to_adobe(
    pdf_page_width: float,
    pdf_page_height: float,
    image_width: float,
    image_height: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
):
    """
    Converts coordinates from image space to Adobe PDF space.

    Parameters:
    - pdf_page_width: Width of the PDF page
    - pdf_page_height: Height of the PDF page
    - image_width: Width of the source image
    - image_height: Height of the source image
    - x1, y1, x2, y2: Coordinates in image space
    - page_sizes: List of dicts containing sizes of page as pymupdf page or PIL image

    Returns:
    - Tuple of converted coordinates (x1, y1, x2, y2) in Adobe PDF space
    """

    # Calculate scaling factors
    scale_width = pdf_page_width / image_width
    scale_height = pdf_page_height / image_height

    # Convert coordinates
    pdf_x1 = x1 * scale_width
    pdf_x2 = x2 * scale_width

    # Convert Y coordinates (flip vertical axis)
    # Adobe coordinates start from bottom-left
    pdf_y1 = pdf_page_height - (y1 * scale_height)
    pdf_y2 = pdf_page_height - (y2 * scale_height)

    # Make sure y1 is always less than y2 for Adobe's coordinate system
    if pdf_y1 > pdf_y2:
        pdf_y1, pdf_y2 = pdf_y2, pdf_y1

    return pdf_x1, pdf_y1, pdf_x2, pdf_y2


def convert_pymupdf_coords_to_adobe(
    x1: float, y1: float, x2: float, y2: float, pdf_page_height: float
):
    """
    Converts coordinates from PyMuPDF (pymupdf) space to Adobe PDF space.

    Parameters:
    - x1, y1, x2, y2: Coordinates in PyMuPDF space
    - pdf_page_height: Total height of the PDF page

    Returns:
    - Tuple of converted coordinates (x1, y1, x2, y2) in Adobe PDF space
    """

    # PyMuPDF uses (0,0) at the bottom-left, while Adobe uses (0,0) at the top-left
    adobe_y1 = pdf_page_height - y2  # Convert top coordinate
    adobe_y2 = pdf_page_height - y1  # Convert bottom coordinate

    return x1, adobe_y1, x2, adobe_y2


def _build_one_redact_element(
    row_dict: dict, pdf_page_height: float, date_str: str
) -> Element:
    """Build a single redact XML element from a row; safe to run in a thread."""
    redact_annot = Element("redact")
    redact_annot.set("opacity", "0.500000")
    redact_annot.set("interior-color", "#000000")
    redact_annot.set("date", date_str)
    redact_annot.set("name", str(uuid.uuid4()))
    page_python_format = int(row_dict["page"]) - 1
    redact_annot.set("page", str(page_python_format))
    redact_annot.set("mimetype", "Form")

    x1_pdf = row_dict["xmin"]
    y1_pdf = row_dict["ymin"]
    x2_pdf = row_dict["xmax"]
    y2_pdf = row_dict["ymax"]
    adobe_x1, adobe_y1, adobe_x2, adobe_y2 = convert_pymupdf_coords_to_adobe(
        x1_pdf, y1_pdf, x2_pdf, y2_pdf, pdf_page_height
    )
    redact_annot.set(
        "rect", f"{adobe_x1:.6f},{adobe_y1:.6f},{adobe_x2:.6f},{adobe_y2:.6f}"
    )
    redact_annot.set("subject", str(row_dict["label"]))
    redact_annot.set("title", str(row_dict.get("label", "Unknown")))

    contents_richtext = SubElement(redact_annot, "contents-richtext")
    body_attrs = {
        "xmlns": "http://www.w3.org/1999/xhtml",
        "{http://www.xfa.org/schema/xfa-data/1.0/}APIVersion": "Acrobat:25.1.0",
        "{http://www.xfa.org/schema/xfa-data/1.0/}spec": "2.0.2",
    }
    body = SubElement(contents_richtext, "body", attrib=body_attrs)
    p_element = SubElement(body, "p", dir="ltr")
    span_attrs = {
        "dir": "ltr",
        "style": "font-size:10.0pt;text-align:left;color:#000000;font-weight:normal;font-style:normal",
    }
    span_element = SubElement(p_element, "span", attrib=span_attrs)
    span_element.text = str(row_dict.get("text", "")).strip()

    pdf_ops_for_black_fill_and_outline = [
        "1 w",
        "0 g",
        "0 G",
        "1 0 0 1 0 0 cm",
        f"{adobe_x1:.2f} {adobe_y1:.2f} m",
        f"{adobe_x2:.2f} {adobe_y1:.2f} l",
        f"{adobe_x2:.2f} {adobe_y2:.2f} l",
        f"{adobe_x1:.2f} {adobe_y2:.2f} l",
        "h",
        "B",
    ]
    data_content_string = "\n".join(pdf_ops_for_black_fill_and_outline) + "\n"
    data_element = SubElement(redact_annot, "data")
    data_element.set("MODE", "filtered")
    data_element.set("encoding", "ascii")
    data_element.set("length", str(len(data_content_string.encode("ascii"))))
    data_element.text = data_content_string
    return redact_annot


def create_xfdf(
    review_file_df: pd.DataFrame,
    pdf_path: str,
    pymupdf_doc: object,
    image_paths: List[str] = list(),
    document_cropboxes: List = list(),
    page_sizes: List[dict] = list(),
):
    """
    Create an xfdf file from a review csv file and a pdf
    """
    xfdf_root = Element(
        "xfdf", xmlns="http://ns.adobe.com/xfdf/", **{"xml:space": "preserve"}
    )
    annots = SubElement(xfdf_root, "annots")

    if page_sizes:
        page_sizes_df = pd.DataFrame(page_sizes)
        if not page_sizes_df.empty and "mediabox_width" not in review_file_df.columns:
            if "page" in review_file_df.columns and "page" in page_sizes_df.columns:
                review_file_df["page"] = _coerce_page_series(review_file_df["page"])
                page_sizes_df["page"] = _coerce_page_series(page_sizes_df["page"])
            review_file_df = review_file_df.merge(page_sizes_df, how="left", on="page")
        if "xmin" in review_file_df.columns and review_file_df["xmin"].max() <= 1:
            if (
                "mediabox_width" in review_file_df.columns
                and "mediabox_height" in review_file_df.columns
            ):
                review_file_df["xmin"] = (
                    review_file_df["xmin"] * review_file_df["mediabox_width"]
                )
                review_file_df["xmax"] = (
                    review_file_df["xmax"] * review_file_df["mediabox_width"]
                )
                review_file_df["ymin"] = (
                    review_file_df["ymin"] * review_file_df["mediabox_height"]
                )
                review_file_df["ymax"] = (
                    review_file_df["ymax"] * review_file_df["mediabox_height"]
                )
        elif "image_width" in review_file_df.columns and not page_sizes_df.empty:
            review_file_df = multiply_coordinates_by_page_sizes(
                review_file_df,
                page_sizes_df,
                xmin="xmin",
                xmax="xmax",
                ymin="ymin",
                ymax="ymax",
            )

    # Sequential pass: load each unique page once, set cropbox, store height (PyMuPDF is not thread-safe).
    page_heights = {}
    for page_num_reported in review_file_df["page"].astype(int).unique():
        page_python_format = int(page_num_reported) - 1  # to 0-based
        pymupdf_page = pymupdf_doc.load_page(page_python_format)
        if document_cropboxes and page_python_format < len(document_cropboxes):
            from tools.secure_regex_utils import safe_extract_numbers

            match = safe_extract_numbers(document_cropboxes[page_python_format])
            if match and len(match) == 4:
                rect_values = list(map(float, match))
                pymupdf_page.set_cropbox(Rect(*rect_values))
        page_heights[page_python_format] = pymupdf_page.mediabox.height

    now = datetime.now(timezone(timedelta(hours=1)))
    date_str = (
        now.strftime("D:%Y%m%d%H%M%S")
        + now.strftime("%z")[:3]
        + "'"
        + now.strftime("%z")[3:]
        + "'"
    )

    # Build redact elements in parallel (no PyMuPDF in workers).
    rows_with_heights = []
    for idx, row in review_file_df.iterrows():
        page_python_format = int(row["page"]) - 1
        rows_with_heights.append(
            (idx, row.to_dict(), page_heights.get(page_python_format, 0.0))
        )

    if rows_with_heights:
        max_workers = min(MAX_WORKERS, len(rows_with_heights))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(
                executor.map(
                    lambda item: (
                        item[0],
                        _build_one_redact_element(item[1], item[2], date_str),
                    ),
                    rows_with_heights,
                )
            )
        for _, elem in sorted(results, key=lambda x: x[0]):
            annots.append(elem)

    rough_string = tostring(xfdf_root, encoding="unicode", method="xml")
    reparsed = defused_minidom.parseString(rough_string)
    return reparsed.toxml()  # .toprettyxml(indent="  ")


def convert_df_to_xfdf(
    input_files: List[str],
    pdf_doc: Document,
    image_paths: List[str],
    output_folder: str = OUTPUT_FOLDER,
    document_cropboxes: List = list(),
    page_sizes: List[dict] = list(),
):
    """
    Load in files to convert a review file into an Adobe comment file format
    """
    output_paths = list()
    pdf_name = ""
    file_path_name = ""

    if isinstance(input_files, str):
        file_paths_list = [input_files]
    else:
        file_paths_list = input_files

    # Sort the file paths so that the pdfs come first
    file_paths_list = sorted(
        file_paths_list,
        key=lambda x: (
            os.path.splitext(x)[1] != ".pdf",
            os.path.splitext(x)[1] != ".json",
        ),
    )

    for file in file_paths_list:

        if isinstance(file, str):
            file_path = file
        else:
            file_path = file.name

        file_path_name = get_file_name_without_type(file_path)
        file_path_end = detect_file_type(file_path)

        if file_path_end == "pdf":
            pdf_name = os.path.basename(file_path)

        if file_path_end == "csv" and "review_file" in file_path_name:
            # If no pdf name, just get the name of the file path
            if not pdf_name:
                pdf_name = file_path_name
            # Read CSV file
            review_file_df = pd.read_csv(file_path)

            # Replace NaN in review file with an empty string
            if "text" in review_file_df.columns:
                review_file_df["text"] = review_file_df["text"].fillna("")
            if "label" in review_file_df.columns:
                review_file_df["label"] = review_file_df["label"].fillna("")

            xfdf_content = create_xfdf(
                review_file_df,
                pdf_name,
                pdf_doc,
                image_paths,
                document_cropboxes,
                page_sizes,
            )

            # Split output_folder (trusted base) from filename (untrusted)
            secure_file_write(
                output_folder,
                file_path_name + "_adobe.xfdf",
                xfdf_content,
                encoding="utf-8",
            )

            # Reconstruct the full path for logging purposes
            output_path = output_folder + file_path_name + "_adobe.xfdf"

            output_paths.append(output_path)

    return output_paths


### Convert xfdf coordinates back to image for app


def convert_adobe_coords_to_image(
    pdf_page_width: float,
    pdf_page_height: float,
    image_width: float,
    image_height: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
):
    """
    Converts coordinates from Adobe PDF space to image space.

    Parameters:
    - pdf_page_width: Width of the PDF page
    - pdf_page_height: Height of the PDF page
    - image_width: Width of the source image
    - image_height: Height of the source image
    - x1, y1, x2, y2: Coordinates in Adobe PDF space

    Returns:
    - Tuple of converted coordinates (x1, y1, x2, y2) in image space
    """

    # Calculate scaling factors
    scale_width = image_width / pdf_page_width
    scale_height = image_height / pdf_page_height

    # Convert coordinates
    image_x1 = x1 * scale_width
    image_x2 = x2 * scale_width

    # Convert Y coordinates (flip vertical axis)
    # Adobe coordinates start from bottom-left
    image_y1 = (pdf_page_height - y1) * scale_height
    image_y2 = (pdf_page_height - y2) * scale_height

    # Make sure y1 is always less than y2 for image's coordinate system
    if image_y1 > image_y2:
        image_y1, image_y2 = image_y2, image_y1

    return image_x1, image_y1, image_x2, image_y2


def parse_xfdf(xfdf_path: str):
    """
    Parse the XFDF file and extract redaction annotations.

    Parameters:
    - xfdf_path: Path to the XFDF file

    Returns:
    - List of dictionaries containing redaction information
    """
    # Assuming xfdf_path is a file path. If you are passing the XML string,
    # you would use defused_etree.fromstring(xfdf_string) instead of .parse()
    tree = defused_etree.parse(xfdf_path)
    root = tree.getroot()

    # Define the namespace
    namespace = {"xfdf": "http://ns.adobe.com/xfdf/"}

    redactions = list()

    # Find all redact elements using the namespace
    for redact in root.findall(".//xfdf:redact", namespaces=namespace):

        # Extract text from contents-richtext if it exists
        text_content = ""

        # *** THE FIX IS HERE ***
        # Use the namespace to find the contents-richtext element
        contents_richtext = redact.find(
            ".//xfdf:contents-richtext", namespaces=namespace
        )

        if contents_richtext is not None:
            # Get all text content from the HTML structure
            # The children of contents-richtext (body, p, span) have a different namespace
            # but itertext() cleverly handles that for us.
            text_content = "".join(contents_richtext.itertext()).strip()

        # Fallback to contents attribute if no richtext content
        if not text_content:
            text_content = redact.get("contents", "")

        redaction_info = {
            "image": "",  # Image will be filled in later
            "page": int(redact.get("page")) + 1,  # Convert to 1-based index
            "xmin": float(redact.get("rect").split(",")[0]),
            "ymin": float(redact.get("rect").split(",")[1]),
            "xmax": float(redact.get("rect").split(",")[2]),
            "ymax": float(redact.get("rect").split(",")[3]),
            "label": redact.get("title"),
            "text": text_content,  # Use the extracted text content
            "color": redact.get(
                "border-color", "(0, 0, 0)"
            ),  # Default to black if not specified
        }
        redactions.append(redaction_info)

    return redactions


def convert_xfdf_to_dataframe(
    file_paths_list: List[str],
    pymupdf_doc: Document,
    image_paths: List[str],
    output_folder: str = OUTPUT_FOLDER,
    input_folder: str = INPUT_FOLDER,
):
    """
    Convert redaction annotations from XFDF and associated images into a DataFrame.

    Parameters:
    - xfdf_path: Path to the XFDF file
    - pdf_doc: PyMuPDF document object
    - image_paths: List of PIL Image objects corresponding to PDF pages
    - output_folder: Output folder for file save
    - input_folder: Input folder for image creation

    Returns:
    - DataFrame containing redaction information
    """
    output_paths = list()
    df = pd.DataFrame()
    pdf_name = ""
    pdf_path = ""

    # Sort the file paths so that the pdfs come first
    file_paths_list = sorted(
        file_paths_list,
        key=lambda x: (
            os.path.splitext(x)[1] != ".pdf",
            os.path.splitext(x)[1] != ".json",
        ),
    )

    for file in file_paths_list:

        if isinstance(file, str):
            file_path = file
        else:
            file_path = file.name

        file_path_name = get_file_name_without_type(file_path)
        file_path_end = detect_file_type(file_path)

        if file_path_end == "pdf":
            pdf_name = os.path.basename(file_path)
            pdf_path = file_path

            # Add pdf to outputs
            output_paths.append(file_path)

        if file_path_end == "xfdf":

            if not pdf_name:
                message = "Original PDF needed to convert from .xfdf format"
                print(message)
                raise ValueError(message)
            xfdf_path = file

            file_path_name = get_file_name_without_type(xfdf_path)

            # Parse the XFDF file
            redactions = parse_xfdf(xfdf_path)

            # Create a DataFrame from the redaction information
            df = pd.DataFrame(redactions)

            df.fillna("", inplace=True)  # Replace NaN with an empty string

            for _, row in df.iterrows():
                page_python_format = int(row["page"]) - 1

                pymupdf_page = pymupdf_doc.load_page(page_python_format)

                pdf_page_height = pymupdf_page.rect.height
                pdf_page_width = pymupdf_page.rect.width

                image_path = image_paths[page_python_format]

                if isinstance(image_path, str):
                    try:
                        image = Image.open(image_path)
                    except Exception:
                        page_num, out_path, width, height = (
                            process_single_page_for_image_conversion(
                                pdf_path, page_python_format, input_folder=input_folder
                            )
                        )

                        image = Image.open(out_path)

                image_page_width, image_page_height = image.size

                # Convert to image coordinates
                image_x1, image_y1, image_x2, image_y2 = convert_adobe_coords_to_image(
                    pdf_page_width,
                    pdf_page_height,
                    image_page_width,
                    image_page_height,
                    row["xmin"],
                    row["ymin"],
                    row["xmax"],
                    row["ymax"],
                )

                df.loc[_, ["xmin", "ymin", "xmax", "ymax"]] = [
                    image_x1,
                    image_y1,
                    image_x2,
                    image_y2,
                ]

                # Optionally, you can add the image path or other relevant information
                df.loc[_, "image"] = image_path

    out_file_path = output_folder + file_path_name + "_review_file.csv"
    df.to_csv(out_file_path, index=None)

    output_paths.append(out_file_path)

    gr.Info(
        f"Review file saved to {out_file_path}. Now click on '1. Upload original pdf' to view the pdf with the annotations."
    )

    return output_paths


# --- Review tab: export single-page redaction overlay (debug / documentation) ---

REVIEW_OVERLAY_PATTERNS = ("solid", "dashed", "dotted")


def _sorted_unique_labels_from_review_df(review_df: pd.DataFrame) -> List[str]:
    if review_df is None or review_df.empty or "label" not in review_df.columns:
        return []
    try:
        s = (
            review_df["label"]
            .dropna()
            .astype(str)
            .str.strip()
            .loc[lambda x: x.str.len() > 0]
            .unique()
            .tolist()
        )
        return sorted(s)
    except Exception:
        return []


def build_label_to_pattern_map(
    review_df: pd.DataFrame, fallback_labels: List[str]
) -> Dict[str, str]:
    """
    Map each label string to a line pattern (solid / dashed / dotted).
    Uses sorted unique labels from ``review_df`` when available so the mapping is
    stable across pages; otherwise falls back to sorted ``fallback_labels``.
    """
    labels = _sorted_unique_labels_from_review_df(review_df)
    if not labels:
        labels = sorted(set(fallback_labels))
    out: Dict[str, str] = {}
    for i, lab in enumerate(labels):
        out[lab] = REVIEW_OVERLAY_PATTERNS[i % len(REVIEW_OVERLAY_PATTERNS)]
    return out


def _annotation_box_to_bgr(box: dict) -> Tuple[int, int, int]:
    rgb01 = define_box_colour(True, {"color": box.get("color")}, CUSTOM_BOX_COLOUR)
    return (
        int(rgb01[2] * 255),
        int(rgb01[1] * 255),
        int(rgb01[0] * 255),
    )


def _norm_box_to_pixel_coords(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    w: int,
    h: int,
) -> Tuple[int, int, int, int]:
    x1 = int(np.clip(round(float(xmin) * w), 0, max(0, w - 1)))
    x2 = int(np.clip(round(float(xmax) * w), 0, max(0, w - 1)))
    y1 = int(np.clip(round(float(ymin) * h), 0, max(0, h - 1)))
    y2 = int(np.clip(round(float(ymax) * h), 0, max(0, h - 1)))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1) if w > 1 else x1
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1) if h > 1 else y1
    return x1, y1, x2, y2


def _box_coords_to_pixel_rect(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    w: int,
    h: int,
) -> Tuple[int, int, int, int]:
    """
    Map box corners to pixel integers on a ``w`` x ``h`` underlay.

    ``gradio_image_annotation_redaction`` returns **absolute pixel** coordinates in the
    backend; review CSV / OCR data use **normalized 0–1** coordinates. If the
    largest corner value is <= 1, treat as normalized; otherwise as pixels.
    """
    try:
        fx = float(xmin)
        fy = float(ymin)
        fxb = float(xmax)
        fyb = float(ymax)
    except (TypeError, ValueError):
        return 0, 0, max(0, w - 1), max(0, h - 1)

    max_c = max(fx, fy, fxb, fyb)
    if max_c <= 1.0001:
        return _norm_box_to_pixel_coords(fx, fy, fxb, fyb, w, h)

    x1 = int(np.clip(round(fx), 0, max(0, w - 1)))
    x2 = int(np.clip(round(fxb), 0, max(0, w - 1)))
    y1 = int(np.clip(round(fy), 0, max(0, h - 1)))
    y2 = int(np.clip(round(fyb), 0, max(0, h - 1)))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1) if w > 1 else x1
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1) if h > 1 else y1
    return x1, y1, x2, y2


def _load_underlay_rgb_from_annotator(
    page_annotator: AnnotatedImageData,
) -> Optional[np.ndarray]:
    """Return RGB uint8 HxWx3 or None."""
    img_val = page_annotator.get("image")
    if img_val is None:
        return None
    if isinstance(img_val, np.ndarray) and img_val.size > 0:
        arr = img_val.astype(np.uint8)
        if arr.ndim == 2:
            return np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            return arr[:, :, :3]
        return None
    if isinstance(img_val, str) and img_val:
        try:
            safe_path = _validated_allowed_file_path(img_val)
            if not safe_path:
                return None
            im = Image.open(safe_path)
            return np.asarray(im.convert("RGB"))
        except Exception:
            return None
    if isinstance(img_val, Image.Image):
        try:
            return np.asarray(img_val.convert("RGB"))
        except Exception:
            return None
    return None


def _draw_review_overlay_label_abbrevs(
    image_bgr: np.ndarray,
    placements: List[Tuple[str, int, int, int, int, Tuple[int, int, int]]],
    abbrev_chars: int,
) -> None:
    """
    Draw the first ``abbrev_chars`` characters of each label centred above the box top edge.
    Uses the same outline colour as the box (BGR tuple per placement). Modifies ``image_bgr`` in place.
    Font size follows ``REVIEW_OVERLAY_LABEL_FONT_PX`` from config (0 = scale from image width).
    """
    if abbrev_chars <= 0 or not placements:
        return
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_im)
    if REVIEW_OVERLAY_LABEL_FONT_PX > 0:
        font_px = max(6, min(96, int(REVIEW_OVERLAY_LABEL_FONT_PX)))
    else:
        font_px = max(11, min(16, w // 90))
    font_path = get_ocr_visualisation_font_path()
    try:
        font = (
            ImageFont.truetype(font_path, font_px)
            if font_path
            else ImageFont.load_default()
        )
    except OSError:
        font = ImageFont.load_default()

    for lab, x1, y1, x2, y2, bgr in placements:
        abbrev = (lab or "")[:abbrev_chars]
        if not abbrev.strip():
            continue
        fill_rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
        cx = (x1 + x2) // 2
        bbox = draw.textbbox((0, 0), abbrev, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = int(np.clip(cx - tw // 2, 0, max(0, w - tw)))
        # Clear gap so label baseline/text bottom does not sit on the box top edge
        gap_above_box = max(8, font_px // 2 + 4)
        ty = int(np.clip(y1 - th - gap_above_box, 0, max(0, h - th)))
        stroke_w = max(1, font_px // 10)
        try:
            draw.text(
                (tx, ty),
                abbrev,
                font=font,
                fill=fill_rgb,
                stroke_width=stroke_w,
                stroke_fill=(255, 255, 255),
            )
        except TypeError:
            draw.text((tx, ty), abbrev, font=font, fill=fill_rgb)

    out_rgb = np.asarray(pil_im)
    image_bgr[:] = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def _resize_bgr_to_max_pixels(image_bgr: np.ndarray, max_pixels: int) -> np.ndarray:
    """Downscale if ``width * height`` exceeds ``max_pixels`` (aspect preserved). ``max_pixels`` 0 = no resize."""
    if max_pixels <= 0:
        return image_bgr
    h, w = image_bgr.shape[:2]
    if w * h <= max_pixels:
        return image_bgr
    scale = math.sqrt(max_pixels / float(w * h))
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    return cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def _write_review_overlay_jpeg(
    image_bgr: np.ndarray, path: str, max_file_bytes: int, *, base_dir: str
) -> None:
    """Write JPEG, lowering quality until file size is at or below ``max_file_bytes`` (cf. OCR page visualisations)."""
    try:
        base_path = Path(base_dir).expanduser().resolve(strict=False)
        out_path = Path(path).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid output path: {path}") from exc
    # Defense-in-depth: ensure we only touch paths within the configured output root.
    try:
        out_path.relative_to(base_path)
    except ValueError as exc:
        raise ValueError(f"Unsafe output path rejected: {out_path}") from exc
    if not validate_path_safety(str(out_path), base_path=str(base_path)):
        raise ValueError(f"Unsafe output path rejected: {out_path}")
    quality = 95
    while quality >= 10:
        cv2.imwrite(
            str(out_path),
            image_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        try:
            if out_path.is_file() and out_path.stat().st_size <= max_file_bytes:
                return
        except OSError:
            pass
        quality -= 5
    cv2.imwrite(
        str(out_path),
        image_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), 10],
    )


def visualise_review_redaction_boxes(
    page_annotator: Optional[AnnotatedImageData],
    review_df: Optional[pd.DataFrame] = None,
    output_folder: str = OUTPUT_FOLDER,
    page_number: int = 1,
    doc_base_name: str = "review",
    outline_thickness: int = 2,
    label_abbrev_chars: Optional[int] = None,
) -> Optional[str]:
    """
    Draw hollow redaction boxes on the page image and add a top-right legend.

    Box coordinates may be **normalized 0–1** (review CSV / OCR) or **absolute
    pixels** in the same space as the underlay (Gradio ``image_annotator``).
    JPEG is written under ``output_folder/redaction_overlay/`` (scaled per
    ``REVIEW_OVERLAY_MAX_PIXELS``, compressed toward ``REVIEW_OVERLAY_MAX_FILE_BYTES``).

    ``label_abbrev_chars``: override for how many leading characters of each label to
    paint above the box; ``None`` uses ``REVIEW_OVERLAY_LABEL_ABBREV_CHARS`` from config (0 = off).
    """
    if not page_annotator or not isinstance(page_annotator, dict):
        return None

    boxes = page_annotator.get("boxes") or []
    if not boxes:
        return None

    rgb = _load_underlay_rgb_from_annotator(page_annotator)
    if rgb is None:
        return None

    h, w = rgb.shape[:2]
    if h < 2 or w < 2:
        return None

    image_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    fallback_labels = [
        str(b.get("label") or "Redaction").strip() or "Redaction" for b in boxes
    ]
    if review_df is None or not isinstance(review_df, pd.DataFrame):
        review_df = pd.DataFrame()
    pattern_map = build_label_to_pattern_map(review_df, fallback_labels)

    placements: List[Tuple[str, int, int, int, int, Tuple[int, int, int]]] = []

    for box in boxes:
        if not isinstance(box, dict):
            continue
        try:
            xmin = float(box.get("xmin", 0))
            ymin = float(box.get("ymin", 0))
            xmax = float(box.get("xmax", 0))
            ymax = float(box.get("ymax", 0))
        except (TypeError, ValueError):
            continue
        lab = str(box.get("label") or "Redaction").strip() or "Redaction"
        pat = pattern_map.get(lab, "solid")
        bgr = _annotation_box_to_bgr(box)
        x1, y1, x2, y2 = _box_coords_to_pixel_rect(xmin, ymin, xmax, ymax, w, h)
        placements.append((lab, x1, y1, x2, y2, bgr))
        draw_rectangle_outline_pattern(
            image_bgr,
            x1,
            y1,
            x2,
            y2,
            bgr,
            outline_thickness,
            pat,
        )

    abbrev_n = (
        label_abbrev_chars
        if label_abbrev_chars is not None
        else REVIEW_OVERLAY_LABEL_ABBREV_CHARS
    )
    if abbrev_n and abbrev_n > 0:
        _draw_review_overlay_label_abbrevs(image_bgr, placements, abbrev_n)

    unique_labels = sorted(
        {str(b.get("label") or "Redaction").strip() or "Redaction" for b in boxes}
    )
    legend_rows: List[Tuple[Tuple[int, int, int], str, str]] = []
    for lab in unique_labels:
        first = next(
            (
                b
                for b in boxes
                if (str(b.get("label") or "Redaction").strip() or "Redaction") == lab
            ),
            None,
        )
        if first is None:
            continue
        legend_rows.append(
            (_annotation_box_to_bgr(first), pattern_map.get(lab, "solid"), lab)
        )

    add_redaction_label_legend(image_bgr, legend_rows, title="Redaction labels")

    image_bgr = _resize_bgr_to_max_pixels(image_bgr, REVIEW_OVERLAY_MAX_PIXELS)

    base = get_file_name_without_type(os.path.basename(str(doc_base_name)))
    if not base or not str(base).strip():
        base = "review"
    safe_base = sanitize_filename(str(base))
    out_fn = f"{safe_base}_page{int(page_number)}_redaction_overlay.jpg"
    try:
        out_dir = os.path.normpath(str(output_folder))
        if not validate_folder_containment(out_dir, OUTPUT_FOLDER):
            out_dir = OUTPUT_FOLDER
        out_path = secure_path_join(out_dir, "redaction_overlay", out_fn)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _write_review_overlay_jpeg(
            image_bgr,
            str(out_path),
            REVIEW_OVERLAY_MAX_FILE_BYTES,
            base_dir=str(out_dir),
        )
        return str(out_path)
    except Exception:
        return None


def _review_df_boxes_for_page(review_df: pd.DataFrame, page_num: int) -> list:
    """Build annotator-style box dicts from review CSV rows for one page."""
    if review_df is None or not isinstance(review_df, pd.DataFrame) or review_df.empty:
        return []
    if "page" not in review_df.columns:
        return []
    page_series = pd.to_numeric(review_df["page"], errors="coerce")
    page_df = review_df.loc[page_series == int(page_num)]
    if page_df.empty:
        return []
    boxes: list = []
    for _, row in page_df.iterrows():
        try:
            boxes.append(
                {
                    "label": row.get("label", "Redaction"),
                    "color": row.get("color", "(0, 0, 0)"),
                    "xmin": float(row["xmin"]),
                    "ymin": float(row["ymin"]),
                    "xmax": float(row["xmax"]),
                    "ymax": float(row["ymax"]),
                }
            )
        except (TypeError, ValueError, KeyError):
            continue
    return boxes


def build_review_redaction_export_annotator(
    client_annotator: object,
    annotate_current_page: float,
    all_image_annotations: List[AnnotatedImageData],
    page_sizes: List[dict],
    review_df: Optional[pd.DataFrame] = None,
) -> AnnotatedImageData:
    """
    Build a stable annotator payload for redaction overlay export.

    Prefer session ``all_image_annotations`` (image path + boxes) over the live
    Gradio client payload, which may reference ephemeral ``gradio_tmp`` paths or
    omit boxes after layout reflow.
    """
    coerced = coerce_gradio_client_annotator_payload(
        client_annotator,
        annotate_current_page,
        all_image_annotations,
        page_sizes,
    )
    try:
        page_num = max(1, int(annotate_current_page or 1))
    except (TypeError, ValueError):
        page_num = 1
    page_idx = page_num - 1

    boxes = coerced.get("boxes") or []
    if all_image_annotations and 0 <= page_idx < len(all_image_annotations):
        state_page = all_image_annotations[page_idx] or {}
        state_boxes = state_page.get("boxes")
        if isinstance(state_boxes, list) and state_boxes:
            boxes = state_boxes
        client_image = _extract_annotator_image_path(coerced.get("image"))
        if _is_ephemeral_or_missing_annotator_image_path(client_image):
            state_image = _extract_annotator_image_path(state_page.get("image"))
            if state_image and not _is_ephemeral_or_missing_annotator_image_path(
                state_image
            ):
                coerced["image"] = state_image

    if not boxes:
        boxes = _review_df_boxes_for_page(review_df, page_num)

    coerced["boxes"] = boxes
    return coerced


def export_review_redaction_overlay_for_gradio(
    page_annotator: Optional[AnnotatedImageData],
    annotate_current_page: float,
    review_df: pd.DataFrame,
    doc_full_file_name_textbox: str,
    output_folder_textbox: str,
) -> Optional[str]:
    """
    Gradio handler: write overlay PNG and return the file path for download.
    Shows a short ``gr.Info`` when export cannot complete.

    Uses ``output_folder_textbox`` when non-empty; otherwise falls back to
    ``OUTPUT_FOLDER`` from config.
    """
    if page_annotator is None or not isinstance(page_annotator, dict):
        gr.Info("No annotator data loaded.", duration=5)
        return None
    try:
        page_num = max(1, int(annotate_current_page or 1))
    except (TypeError, ValueError):
        page_num = 1
    doc_name = doc_full_file_name_textbox or "review"
    out_dir = (
        output_folder_textbox.strip()
        if isinstance(output_folder_textbox, str) and output_folder_textbox.strip()
        else OUTPUT_FOLDER
    )
    path = visualise_review_redaction_boxes(
        page_annotator,
        review_df=review_df,
        output_folder=out_dir,
        page_number=page_num,
        doc_base_name=doc_name,
    )
    if path:
        return path
    boxes = page_annotator.get("boxes") or []
    if not boxes:
        gr.Info("No redaction boxes on the current page to export.", duration=6)
    elif _load_underlay_rgb_from_annotator(page_annotator) is None:
        gr.Info("Could not load the page image (path missing or invalid).", duration=6)
    else:
        gr.Info("Could not save the redaction overlay image.", duration=6)
    return None


def export_review_page_ocr_visualisation_for_gradio(
    page_annotator: Optional[AnnotatedImageData],
    annotate_current_page: float,
    all_page_line_level_ocr_results_with_words: list,
    all_page_line_level_ocr_results_with_words_df_base: Optional[pd.DataFrame],
    doc_full_file_name_textbox: str,
    output_folder_textbox: str,
) -> Optional[str]:
    """
    Gradio handler: write an OCR visualisation image for the **current page** and return
    the file path for download.

    Uses ``visualise_ocr_words_bounding_boxes`` with a fixed subfolder
    ``review_ocr_visualisations`` under the chosen output folder.
    """
    if page_annotator is None or not isinstance(page_annotator, dict):
        gr.Info("No annotator data loaded.", duration=5)
        return None
    try:
        page_num = max(1, int(annotate_current_page or 1))
    except (TypeError, ValueError):
        page_num = 1

    requested_out_dir = (
        output_folder_textbox.strip()
        if isinstance(output_folder_textbox, str) and output_folder_textbox.strip()
        else OUTPUT_FOLDER
    )
    out_dir = os.path.normpath(str(requested_out_dir))
    try:
        if not validate_folder_containment(out_dir, OUTPUT_FOLDER):
            gr.Info(
                "Invalid output folder requested; using default output folder.",
                duration=6,
            )
            out_dir = OUTPUT_FOLDER
    except Exception:
        gr.Info(
            "Invalid output folder requested; using default output folder.",
            duration=6,
        )
        out_dir = OUTPUT_FOLDER

    def _results_from_df(df: pd.DataFrame, page_num_1based: int) -> Optional[dict]:
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return None
        if "page" not in df.columns:
            return None
        # page column can be str or int
        try:
            page_mask = df["page"].astype(str) == str(int(page_num_1based))
        except Exception:
            page_mask = df["page"] == page_num_1based
        page_df = df.loc[page_mask].copy()
        if page_df.empty:
            return None

        # Expected word-level columns produced by `word_level_ocr_output_to_dataframe`
        # (tools/file_conversion.py): word_x0/y0/x1/y1, word_text, word_conf, line.
        required_any = {"word_x0", "word_y0", "word_x1", "word_y1", "word_text", "line"}
        if not required_any.issubset(set(page_df.columns)):
            return None

        # Sort for stable output
        sort_cols = [
            c for c in ["line", "word_y0", "word_x0", "index"] if c in page_df.columns
        ]
        if sort_cols:
            page_df = page_df.sort_values(sort_cols, kind="mergesort")

        results: dict = {}
        for line_no, g in page_df.groupby("line", sort=True):
            try:
                line_int = int(line_no)
            except Exception:
                continue
            words = []
            for _, row in g.iterrows():
                try:
                    bb = [
                        float(row["word_x0"]),
                        float(row["word_y0"]),
                        float(row["word_x1"]),
                        float(row["word_y1"]),
                    ]
                except Exception:
                    continue
                txt = str(row.get("word_text", "") or "")
                if not txt.strip():
                    continue
                try:
                    conf = float(row.get("word_conf", row.get("conf", 100.0)))
                except Exception:
                    conf = 100.0
                words.append({"text": txt, "bounding_box": bb, "conf": conf})
            if not words:
                continue
            # line bbox from word bboxes
            x0 = min(w["bounding_box"][0] for w in words)
            y0 = min(w["bounding_box"][1] for w in words)
            x1 = max(w["bounding_box"][2] for w in words)
            y1 = max(w["bounding_box"][3] for w in words)
            line_text = " ".join(w["text"] for w in words)
            results[f"text_line_{line_int}"] = {
                "line": line_int,
                "text": line_text,
                "bounding_box": [x0, y0, x1, y1],
                "words": words,
                "conf": sum(w.get("conf", 100.0) for w in words) / max(1, len(words)),
            }
        return results or None

    # Prefer the dataframe-derived coordinates when available (these are already normalised
    # to the coordinate space used by the app for review/annotation).
    results: Optional[dict] = None
    if isinstance(all_page_line_level_ocr_results_with_words_df_base, pd.DataFrame):
        results = _results_from_df(
            all_page_line_level_ocr_results_with_words_df_base, page_num
        )

    # Fall back to legacy list-of-dicts structure.
    if results is None:
        ocr_for_page: Optional[dict] = None
        if isinstance(all_page_line_level_ocr_results_with_words, list):
            for entry in all_page_line_level_ocr_results_with_words:
                if not isinstance(entry, dict):
                    continue
                try:
                    if int(entry.get("page") or 0) == int(page_num):
                        ocr_for_page = entry
                        break
                except Exception:
                    continue
        if not ocr_for_page or not isinstance(ocr_for_page, dict):
            gr.Info("No OCR-with-words data available for this page.", duration=6)
            return None
        results = ocr_for_page.get("results")
        if not isinstance(results, dict) or not results:
            gr.Info("No OCR-with-words results found for this page.", duration=6)
            return None

    underlay_rgb = _load_underlay_rgb_from_annotator(page_annotator)
    if underlay_rgb is None:
        gr.Info("Could not load the page image (path missing or invalid).", duration=6)
        return None

    base = get_file_name_without_type(os.path.basename(str(doc_full_file_name_textbox)))
    if not base or not str(base).strip():
        base = "review"
    safe_base = sanitize_filename(str(base))
    image_name = f"{safe_base}_{int(page_num)}.png"

    try:
        log_paths: List[str] = []
        log_paths = visualise_ocr_words_bounding_boxes(
            Image.fromarray(underlay_rgb),
            results,
            image_name=image_name,
            page_number=int(page_num),
            output_folder=out_dir,
            visualisation_folder="review_ocr_visualisations",
            add_legend=True,
            log_files_output_paths=log_paths,
        )
        if log_paths:
            return str(log_paths[-1])
    except Exception:
        gr.Info("Could not save the OCR visualisation image.", duration=6)
        return None

    gr.Info("Could not save the OCR visualisation image.", duration=6)
    return None


def page_redaction_review_image(
    page_annotator: Optional[AnnotatedImageData],
    annotate_current_page: float,
    review_df: pd.DataFrame,
    doc_full_file_name_textbox: str,
    output_folder_textbox: str,
) -> Optional[str]:
    """Short-name Gradio handler; wraps `export_review_redaction_overlay_for_gradio`."""
    return export_review_redaction_overlay_for_gradio(
        page_annotator=page_annotator,
        annotate_current_page=annotate_current_page,
        review_df=review_df,
        doc_full_file_name_textbox=doc_full_file_name_textbox,
        output_folder_textbox=output_folder_textbox,
    )


def page_ocr_review_image(
    page_annotator: Optional[AnnotatedImageData],
    annotate_current_page: float,
    all_page_line_level_ocr_results_with_words: list,
    all_page_line_level_ocr_results_with_words_df_base: Optional[pd.DataFrame],
    doc_full_file_name_textbox: str,
    output_folder_textbox: str,
) -> Optional[str]:
    """Short-name Gradio handler; wraps `export_review_page_ocr_visualisation_for_gradio`."""
    return export_review_page_ocr_visualisation_for_gradio(
        page_annotator=page_annotator,
        annotate_current_page=annotate_current_page,
        all_page_line_level_ocr_results_with_words=all_page_line_level_ocr_results_with_words,
        all_page_line_level_ocr_results_with_words_df_base=all_page_line_level_ocr_results_with_words_df_base,
        doc_full_file_name_textbox=doc_full_file_name_textbox,
        output_folder_textbox=output_folder_textbox,
    )


def _warn_and_halt_review_df_validation(msg: str) -> None:
    """
    Show a GUI warning and halt chained Gradio events.

    We display`gr.Error` to stop the event chain.
    """

    print(f"[review_file_df validation] {msg}")
    raise gr.Error(msg)


def get_review_file_df_validation_errors(
    review_file_df: pd.DataFrame,
) -> str | None:
    """
    Return a human-readable validation error message, or ``None`` if valid.

    Shared by the Gradio UI validator and headless ``/review_apply`` / agent apply.
    """

    if review_file_df is None or not isinstance(review_file_df, pd.DataFrame):
        return "Review file table is missing or not a DataFrame."

    required_cols = ["label", "text", "color", "xmin", "ymin", "xmax", "ymax"]
    missing = [c for c in required_cols if c not in review_file_df.columns]
    if missing:
        return f"Review file table is missing required columns: {missing}"

    # ---- label checks ----
    label_series = review_file_df["label"]
    bad_label_rows: list[int] = []
    bad_label_reasons: dict[int, str] = {}

    # Conservative blacklist for potentially dangerous injection-like content.
    forbidden_substrings = [
        "<",
        ">",
        "script",
        "javascript:",
        "onerror=",
        "onload=",
        "</",
    ]

    for i, v in label_series.items():
        if pd.isna(v):
            bad_label_rows.append(i)
            bad_label_reasons[i] = "label is null"
            continue
        s = str(v)
        if len(s) >= 50:
            bad_label_rows.append(i)
            bad_label_reasons[i] = f"label length {len(s)} >= 50"
            continue
        s_lower = s.lower()
        if any(sub in s_lower for sub in forbidden_substrings):
            bad_label_rows.append(i)
            bad_label_reasons[i] = "label contains potentially dangerous text"
            continue
        # Block obvious control characters (newlines/tabs are usually accidental in table edits).
        if re.search(r"[\r\n\t]", s):
            bad_label_rows.append(i)
            bad_label_reasons[i] = "label contains control characters"

    if bad_label_rows:
        sample = ", ".join(
            [
                f"row {r}: {bad_label_reasons.get(r, 'invalid')}"
                for r in bad_label_rows[:8]
            ]
        )
        msg = (
            "Invalid values found in column 'label'. "
            "Labels must be < 50 chars and must not contain script-like content. "
            f"Examples: {sample}"
        )
        return msg

    # ---- text checks ----
    text_series = review_file_df["text"]
    bad_text_rows: list[int] = []
    bad_text_reasons: dict[int, str] = {}

    for i, v in text_series.items():
        if pd.isna(v):
            # Treat null text as valid (some redaction boxes might not have text).
            continue
        s = str(v)
        if len(s) > 1000:
            bad_text_rows.append(i)
            bad_text_reasons[i] = f"text length {len(s)} > 1000"
            continue
        s_lower = s.lower()
        if any(sub in s_lower for sub in forbidden_substrings):
            bad_text_rows.append(i)
            bad_text_reasons[i] = "text contains potentially dangerous text"

    if bad_text_rows:
        sample = ", ".join(
            [
                f"row {r}: {bad_text_reasons.get(r, 'invalid')}"
                for r in bad_text_rows[:8]
            ]
        )
        msg = (
            "Invalid values found in column 'text'. "
            "Text must be <= 1000 chars and must not contain script-like content. "
            f"Examples: {sample}"
        )
        return msg

    # ---- color checks ----
    color_series = review_file_df["color"]
    bad_color_rows: list[int] = []
    bad_color_reasons: dict[int, str] = {}

    for i, v in color_series.items():
        if pd.isna(v):
            bad_color_rows.append(i)
            bad_color_reasons[i] = "color is null"
            continue
        parsed = None
        if isinstance(v, (tuple, list, np.ndarray)):
            parsed = tuple(v) if not isinstance(v, tuple) else v
        else:
            s = str(v).strip()
            try:
                parsed = ast.literal_eval(s)
            except Exception:
                bad_color_rows.append(i)
                bad_color_reasons[i] = (
                    "color is not a valid tuple/list (or tuple string)"
                )
                continue

        if not isinstance(parsed, (tuple, list)) or len(parsed) != 3:
            bad_color_rows.append(i)
            bad_color_reasons[i] = "color must be a 3-number tuple"
            continue

        ok = True
        for part in parsed:
            try:
                n = int(part)
            except Exception:
                ok = False
                break
            if n < 0 or n > 255:
                ok = False
                break

        if not ok:
            bad_color_rows.append(i)
            bad_color_reasons[i] = "color values must be integers between 0 and 255"

    if bad_color_rows:
        sample = ", ".join(
            [
                f"row {r}: {bad_color_reasons.get(r, 'invalid')}"
                for r in bad_color_rows[:8]
            ]
        )
        msg = (
            "Invalid values found in column 'color'. "
            "Expected a tuple/list like (12, 34, 56) (or the string '(12, 34, 56)') with each value 0–255. "
            f"Examples: {sample}"
        )
        return msg

    # ---- bounding box checks ----
    bbox_cols = ["xmin", "ymin", "xmax", "ymax"]
    bbox_numeric = review_file_df[bbox_cols].apply(pd.to_numeric, errors="coerce")

    bad_bbox_rows: list[int] = []
    bad_bbox_reasons: dict[int, str] = {}

    for i, row in bbox_numeric.iterrows():
        if row.isna().any():
            bad_bbox_rows.append(i)
            bad_bbox_reasons[i] = "bbox values must all be numeric"
            continue
        xmin, ymin, xmax, ymax = row["xmin"], row["ymin"], row["xmax"], row["ymax"]
        if not (
            0 <= xmin <= 1 and 0 <= xmax <= 1 and 0 <= ymin <= 1 and 0 <= ymax <= 1
        ):
            bad_bbox_rows.append(i)
            bad_bbox_reasons[i] = "bbox values must be between 0 and 1"
            continue
        if xmin > xmax:
            bad_bbox_rows.append(i)
            bad_bbox_reasons[i] = "xmin cannot be greater than xmax"
            continue
        if ymin > ymax:
            bad_bbox_rows.append(i)
            bad_bbox_reasons[i] = "ymin cannot be greater than ymax"
            continue

    if bad_bbox_rows:
        sample = ", ".join(
            [
                f"row {r}: {bad_bbox_reasons.get(r, 'invalid')}"
                for r in bad_bbox_rows[:8]
            ]
        )
        msg = (
            "Invalid bounding box values found in columns xmin/ymin/xmax/ymax. "
            "Values must be numeric, within 0–1, and satisfy xmin<=xmax and ymin<=ymax. "
            f"Examples: {sample}"
        )
        return msg

    return None


def validate_review_file_df(review_file_df: pd.DataFrame) -> None:
    """
    Validate `review_file_df` shape/values before applying manual updates.

    If invalid, shows a GUI warning and halts chained Gradio events.
    """
    msg = get_review_file_df_validation_errors(review_file_df)
    if msg:
        _warn_and_halt_review_df_validation(msg)


def validate_review_file_df_headless(review_file_df: pd.DataFrame) -> None:
    """Validate review CSV data for headless apply; raises ``ValueError`` on failure."""
    msg = get_review_file_df_validation_errors(review_file_df)
    if msg:
        raise ValueError(msg)
