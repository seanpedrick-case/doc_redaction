"""Append-only CSV log of agent eval runs (one row per run).

Layout follows the topic-modeller ``eval_run_summary.csv`` pattern: run metadata,
timestamps, pass/score columns, then ``output_files`` / ``intermediate_files``.
"""

from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from run_agent_regression import GateSummary, _ensure_agent_imports

_RUN_DIR_STAMP = re.compile(r"^run_(\d{8})_(\d{6})$")
_BENCH_DIR_STAMP = re.compile(r"^bench_\d{8}_\d{6}(?:_[0-9a-f]+)?$")

SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "document_name",
    "task_instructions_preview",
    "orchestrator",
    "model_name",
    "agent_orchestrator",
    "agent_model_name",
    "agent_llm_input_tokens",
    "agent_llm_output_tokens",
    "vlm_total_input_tokens",
    "vlm_total_output_tokens",
    "llm_total_input_tokens",
    "llm_total_output_tokens",
    "ocr_method",
    "pii_method",
    "pii_llm_model",
    "chosen_local_ocr_model",
    "chosen_ocr_model",
    "hybrid_textract_bedrock_vlm",
    "hybrid_ocr_confidence_threshold",
    "encourage_vlm_faces",
    "encourage_vlm_signatures",
    "gold_case_path",
    "eval_turn_kind",
    "follow_up_steer_count",
    "run_source",
    "repeat",
    "benchmark_suite_id",
    "git_commit",
    "model_quant",
    "model_temperature",
    "app_version",
    "run_timestamp_utc",
    "summary_appended_at_utc",
    "workflow_incomplete",
    "overall_pass",
    "policy_strict_pass",
    "policy_strict_score",
    "policy_strict_skipped",
    "tool_correctness_pass",
    "tool_correctness_score",
    "tool_correctness_skipped",
    "task_completion_pass",
    "task_completion_score",
    "task_completion_skipped",
    "pass_strict_from_gate",
    "pass_threshold_gold_f1",
    "pass_threshold_ocr_f1",
    "pass_threshold_gold_iou",
    "gold_geometry_f1",
    "gold_geometry_recall",
    "gold_geometry_precision",
    "gold_geometry_skipped",
    "ocr_gold_f1",
    "ocr_gold_recall",
    "ocr_gold_precision",
    "ocr_gold_skipped",
    "ocr_gold_f1_iou75",
    "ocr_gold_recall_iou75",
    "ocr_gold_precision_iou75",
    "ocr_gold_iou75_skipped",
    "ocr_gold_f1_cov90",
    "ocr_gold_recall_cov90",
    "ocr_gold_precision_cov90",
    "ocr_gold_cov90_skipped",
    "ocr_gold_f1_ink90",
    "ocr_gold_recall_ink90",
    "ocr_gold_precision_ink90",
    "ocr_gold_ink90_skipped",
    "policy_extraction_must_redact_f1",
    "policy_extraction_deny_list_f1",
    "run_dir",
    "eval_summary_file",
    "output_files",
    "intermediate_files",
)


def agent_eval_run_summary_csv_enabled() -> bool:
    """
    Default **on** when ``AGENT_EVAL_DEEPEVAL_TRACING=1`` (opt out with ``AGENT_EVAL_RUN_SUMMARY_CSV=0``).

    Set ``AGENT_EVAL_RUN_SUMMARY_CSV=1`` without tracing to log regression CLI runs only.
    """
    raw = (os.environ.get("AGENT_EVAL_RUN_SUMMARY_CSV") or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    try:
        from app_evals.arize_monitoring import agent_eval_deepeval_tracing_enabled
    except ImportError:
        from arize_monitoring import agent_eval_deepeval_tracing_enabled

    try:
        from app_eval_env import app_eval_run_summary_csv_enabled as app_csv
    except ImportError:
        app_csv = None
    if app_csv is not None and app_csv():
        return True
    return agent_eval_deepeval_tracing_enabled()


USAGE_TOKEN_FIELDS: tuple[str, ...] = (
    "vlm_total_input_tokens",
    "vlm_total_output_tokens",
    "llm_total_input_tokens",
    "llm_total_output_tokens",
)


def _usage_log_candidates() -> list[Path]:
    """Candidate usage-log CSV paths (tools.config first, then common fallbacks)."""
    candidates: list[Path] = []
    try:
        from tools.config import USAGE_LOG_FILE_NAME, USAGE_LOGS_FOLDER

        candidates.append(Path(str(USAGE_LOGS_FOLDER)) / str(USAGE_LOG_FILE_NAME))
    except Exception:
        pass
    repo_root, _, _ = _ensure_agent_imports()
    candidates.append(repo_root / "usage" / "usage_log.csv")
    candidates.append(repo_root / "output" / "usage" / "usage_log.csv")
    candidates.append(repo_root / "output" / "usage_log.csv")
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(rp)
    return unique


def latest_usage_tokens_for_doc(pdf_name: str) -> dict[str, Any]:
    """Latest usage-log token totals for a redact run of *pdf_name*.

    Mirrors the main app's ``usage_log.csv`` VLM/LLM token columns into the
    benchmark summary. Returns a dict with any of :data:`USAGE_TOKEN_FIELDS`.
    """
    name = (pdf_name or "").strip()
    if not name:
        return {}
    for log_path in _usage_log_candidates():
        if not log_path.is_file():
            continue
        try:
            with log_path.open(encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
        except (OSError, csv.Error):
            continue
        for row in reversed(rows):
            doc = str(row.get("doc_full_file_name_textbox") or "")
            task = str(row.get("task") or "")
            if doc == name or doc.endswith(name) or name.endswith(doc):
                if "redact" not in task.casefold():
                    continue
                out: dict[str, Any] = {}
                for field in USAGE_TOKEN_FIELDS:
                    raw = str(row.get(field) or "").strip()
                    if raw:
                        try:
                            out[field] = int(float(raw))
                        except ValueError:
                            out[field] = raw
                return out
    return {}


def default_summary_csv_path() -> Path:
    custom = (os.environ.get("AGENT_EVAL_RUN_SUMMARY_CSV_PATH") or "").strip()
    _, _, eval_dir = _ensure_agent_imports()
    if custom:
        path = Path(custom)
        if not path.is_absolute():
            repo_root, _, _ = _ensure_agent_imports()
            path = (repo_root / custom).resolve()
        return path
    return (eval_dir / "outputs" / "eval_run_summary.csv").resolve()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _benchmark_csv_metadata() -> dict[str, str]:
    """Optional suite/git columns set by ``run_benchmark_suite.py``."""
    return {
        "benchmark_suite_id": (os.environ.get("BENCHMARK_SUITE_ID") or "").strip(),
        "git_commit": (os.environ.get("BENCHMARK_GIT_COMMIT") or "").strip(),
        # Local (llama.cpp) model serving details set by run_benchmark_suite.py
        # (--model-quant / --model-temperature): quant file or :QUANT tag and
        # the server's --temp. Blank for runs that did not record them.
        "model_quant": (os.environ.get("BENCHMARK_MODEL_QUANT") or "").strip(),
        "model_temperature": (
            os.environ.get("BENCHMARK_MODEL_TEMPERATURE") or ""
        ).strip(),
        # 1-based repetition index when the benchmark runs each case --repeat N
        # times; unset (older rows) reads as 1.
        "repeat": (os.environ.get("BENCHMARK_REPEAT_INDEX") or "1").strip() or "1",
    }


#: Pass/fail threshold columns recorded on every row so the pass criteria can be
#: re-derived from the CSV alone (see ``_pass_threshold_columns``).
PASS_THRESHOLD_COLUMNS: tuple[str, ...] = (
    "pass_threshold_gold_f1",
    "pass_threshold_ocr_f1",
    "pass_threshold_gold_iou",
)


def _pass_threshold_columns() -> dict[str, str]:
    """Effective pass thresholds used for this run.

    ``AGENT_EVAL_MIN_GOLD_F1`` / ``AGENT_EVAL_MIN_OCR_F1`` gate the gold geometry
    and OCR gold F1 pass flags (empty = no threshold configured, pass=None
    semantics); ``AGENT_EVAL_GOLD_IOU_THRESHOLD`` is the box-match IoU used inside
    the geometry F1 (code default 0.85). ``policy_strict_pass`` is boolean
    (all gold must_redact found, nothing over-redacted) and has no numeric
    threshold.
    """
    return {
        "pass_threshold_gold_f1": (
            os.environ.get("AGENT_EVAL_MIN_GOLD_F1") or ""
        ).strip(),
        "pass_threshold_ocr_f1": (
            os.environ.get("AGENT_EVAL_MIN_OCR_F1") or ""
        ).strip(),
        "pass_threshold_gold_iou": (
            os.environ.get("AGENT_EVAL_GOLD_IOU_THRESHOLD") or ""
        ).strip()
        or "0.85",
    }


def _ambient_hybrid_ocr_env() -> dict[str, str]:
    """Effective HYBRID_TEXTRACT_BEDROCK_VLM / HYBRID_OCR_CONFIDENCE_THRESHOLD.

    Prefers the parsed values from ``tools.config`` (which loads the app config
    env file and writes defaults into ``os.environ``); falls back to raw
    ``os.environ`` so standalone eval CLI runs still record the values.
    """
    try:
        from tools.config import (
            HYBRID_OCR_CONFIDENCE_THRESHOLD,
            HYBRID_TEXTRACT_BEDROCK_VLM,
        )

        vlm_flag = _coerce_bool_csv(HYBRID_TEXTRACT_BEDROCK_VLM)
        threshold = str(HYBRID_OCR_CONFIDENCE_THRESHOLD).strip()
    except Exception:
        vlm_flag = _coerce_bool_csv(os.environ.get("HYBRID_TEXTRACT_BEDROCK_VLM"))
        threshold = (os.environ.get("HYBRID_OCR_CONFIDENCE_THRESHOLD") or "").strip()
    return {
        "hybrid_textract_bedrock_vlm": vlm_flag,
        "hybrid_ocr_confidence_threshold": threshold,
    }


def _run_hybrid_ocr_env(run_dir: Path) -> dict[str, str] | None:
    """Per-run HYBRID_TEXTRACT_BEDROCK_VLM stamp captured at run time.

    Checks ``gradio_run_meta.json`` / ``app_run_meta.json`` (written by the
    post-run eval) and the manifest's ``run_hybrid_*`` overlay. Returns None
    when the run predates per-run stamping, so callers fall back to the ambient
    env value (which only reflects the env at CSV rebuild time).
    """
    for filename, flag_key, thr_key in (
        (
            "gradio_run_meta.json",
            "hybrid_textract_bedrock_vlm",
            "hybrid_ocr_confidence_threshold",
        ),
        (
            "app_run_meta.json",
            "hybrid_textract_bedrock_vlm",
            "hybrid_ocr_confidence_threshold",
        ),
        (
            "manifest.json",
            "run_hybrid_textract_bedrock_vlm",
            "run_hybrid_ocr_confidence_threshold",
        ),
    ):
        data = _read_run_json(run_dir, filename)
        if data is None:
            continue
        if flag_key in data:
            return {
                "hybrid_textract_bedrock_vlm": _coerce_bool_csv(data.get(flag_key)),
                "hybrid_ocr_confidence_threshold": str(data.get(thr_key) or "").strip(),
            }
    return None


def _hybrid_ocr_env_columns(run_dir: Path | None = None) -> dict[str, str]:
    """HYBRID_TEXTRACT_BEDROCK_VLM columns, per-run stamp first, ambient env second."""
    if run_dir is not None:
        stamped = _run_hybrid_ocr_env(run_dir)
        if stamped is not None:
            return stamped
    return _ambient_hybrid_ocr_env()


def app_version_from_pyproject() -> str:
    """App version from the base repo ``pyproject.toml`` (``[project] version``)."""
    try:
        repo_root, _, _ = _ensure_agent_imports()
        pyproject = repo_root / "pyproject.toml"
        if not pyproject.is_file():
            return ""
        text = pyproject.read_text(encoding="utf-8")
        try:
            import tomllib

            data = tomllib.loads(text)
            version = (data.get("project") or {}).get("version")
            return str(version).strip() if version else ""
        except ImportError:
            # Python 3.10 has no tomllib; parse the [project] version line.
            in_project = False
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("["):
                    in_project = stripped == "[project]"
                    continue
                if in_project and stripped.startswith("version"):
                    _, _, val = stripped.partition("=")
                    return val.strip().strip('"').strip("'")
            return ""
    except Exception:
        return ""


def _run_timestamp_from_dir(run_dir: Path) -> str:
    name = run_dir.name
    m = _RUN_DIR_STAMP.match(name)
    if m:
        d, t = m.group(1), m.group(2)
        return f"{d[0:4]}-{d[4:6]}-{d[6:8]}T{t[0:2]}:{t[2:4]}:{t[4:6]}Z"
    if name.startswith("gradio_") or "_" in name:
        parts = name.rsplit("_", 2)
        if len(parts) >= 3 and len(parts[-2]) == 8 and parts[-1].isdigit():
            d, t = parts[-2], parts[-1]
            if len(t) == 6:
                return f"{d[0:4]}-{d[4:6]}-{d[6:8]}T{t[0:2]}:{t[2:4]}:{t[4:6]}Z"
    try:
        return datetime.fromtimestamp(
            run_dir.stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    except OSError:
        return _utc_now_iso()


def _model_label() -> str:
    provider = (os.environ.get("AGENT_DEFAULT_PROVIDER") or "").strip()
    model = (
        (os.environ.get("AGENT_DEFAULT_MODEL") or "").strip()
        or (os.environ.get("AGENT_LLAMA_MODEL_ID") or "").strip()
        or (os.environ.get("DEEPEVAL_OPENAI_MODEL_NAME") or "").strip()
        or (os.environ.get("OPENAI_MODEL_NAME") or "").strip()
    )
    if provider and model:
        return f"{provider}/{model}"
    return model or provider or ""


def _coerce_bool_csv(val: Any) -> str:
    if val is True:
        return "true"
    if val is False:
        return "false"
    if isinstance(val, str) and val.strip().lower() in {"true", "1", "yes"}:
        return "true"
    if isinstance(val, str) and val.strip().lower() in {"false", "0", "no"}:
        return "false"
    return ""


def _first_bool_csv(*values: Any) -> str:
    for val in values:
        text = _coerce_bool_csv(val)
        if text:
            return text
    return ""


def _first_non_empty_str(*values: Any) -> str:
    for val in values:
        if val is None:
            continue
        text = str(val).strip()
        if text:
            return text
    return ""


def run_stack_from_dir(run_dir: Path) -> dict[str, str]:
    """
    Resolve orchestrator, model, OCR, and PII for a run from persisted artifacts.

    Prefers ``gradio_run_meta.json`` (actual Gradio task settings), then
    ``eval_summary.json``, then ``manifest.json`` (gold case defaults / overlays).
    """
    run_dir = run_dir.resolve()
    meta = _read_run_json(run_dir, "gradio_run_meta.json") or {}
    app_meta = _read_run_json(run_dir, "app_run_meta.json") or {}
    turn_meta = _read_run_json(run_dir, "turn_meta.json") or {}
    summary = _read_run_json(run_dir, "eval_summary.json") or {}
    manifest = _read_run_json(run_dir, "manifest.json") or {}

    # turn_meta.json records how THIS run actually executed (regression /
    # benchmark); the gold manifest's orchestrator/model_name describe how the
    # gold fixtures were produced, so they rank last.
    orchestrator = _first_non_empty_str(
        meta.get("orchestrator"),
        turn_meta.get("orchestrator"),
        summary.get("orchestrator"),
        manifest.get("run_orchestrator"),
        manifest.get("orchestrator"),
    )
    model_name = _first_non_empty_str(
        meta.get("model_name"),
        turn_meta.get("model"),
        summary.get("model_name"),
        manifest.get("run_model_name"),
        manifest.get("agent_model"),
        manifest.get("model_name"),
    )
    ocr_method = _first_non_empty_str(
        meta.get("ocr_method"),
        app_meta.get("ocr_method"),
        summary.get("ocr_method"),
        manifest.get("run_ocr_method"),
        manifest.get("ocr_method"),
    )
    pii_method = _first_non_empty_str(
        meta.get("pii_method"),
        app_meta.get("pii_method"),
        summary.get("pii_method"),
        manifest.get("run_pii_method"),
        manifest.get("pii_method"),
    )
    pii_llm_model = _first_non_empty_str(
        meta.get("pii_llm_model"),
        app_meta.get("pii_llm_model"),
        summary.get("pii_llm_model"),
        manifest.get("run_pii_llm_model"),
        manifest.get("pii_llm_model"),
        meta.get("llm_model_choice"),
        app_meta.get("llm_model_choice"),
        meta.get("inference_server_pii_model"),
        app_meta.get("inference_server_pii_model"),
    )
    chosen_local_ocr_model = _first_non_empty_str(
        meta.get("chosen_local_ocr_model"),
        app_meta.get("chosen_local_ocr_model"),
        summary.get("chosen_local_ocr_model"),
        manifest.get("run_chosen_local_ocr_model"),
        manifest.get("chosen_local_ocr_model"),
    )
    chosen_ocr_model = _first_non_empty_str(
        meta.get("chosen_ocr_model"),
        app_meta.get("chosen_ocr_model"),
        summary.get("chosen_ocr_model"),
        manifest.get("run_chosen_ocr_model"),
        manifest.get("chosen_ocr_model"),
        meta.get("inference_server_vlm_model"),
        app_meta.get("inference_server_vlm_model"),
        meta.get("vlm_model_choice"),
        app_meta.get("vlm_model_choice"),
    )
    encourage_vlm_faces = _first_bool_csv(
        meta.get("encourage_vlm_faces"),
        summary.get("encourage_vlm_faces"),
        manifest.get("encourage_vlm_faces"),
    )
    encourage_vlm_signatures = _first_bool_csv(
        meta.get("encourage_vlm_signatures"),
        summary.get("encourage_vlm_signatures"),
        manifest.get("encourage_vlm_signatures"),
    )
    return {
        "orchestrator": orchestrator,
        "model_name": model_name,
        "ocr_method": ocr_method,
        "pii_method": pii_method,
        "pii_llm_model": pii_llm_model,
        "chosen_local_ocr_model": chosen_local_ocr_model,
        "chosen_ocr_model": chosen_ocr_model,
        "encourage_vlm_faces": encourage_vlm_faces,
        "encourage_vlm_signatures": encourage_vlm_signatures,
    }


_NON_AGENT_RUN_SOURCES = {"main_app", "rescore", "app_gradio"}


def _is_agent_source_row(row: dict[str, Any], run_dir: Path) -> bool:
    """
    True when the row describes an agentic (orchestrator) run.

    ``main_app`` / ``rescore`` rows only count as agentic when a
    ``gradio_run_meta.json`` (written by the agent post-run eval) is present;
    otherwise agent env vars must not leak into the row.
    """
    src = str(row.get("run_source") or "").strip().lower()
    if src in _NON_AGENT_RUN_SOURCES:
        return (run_dir / "gradio_run_meta.json").is_file()
    return True


def _apply_run_stack_to_row(row: dict[str, Any], *, run_dir: Path) -> None:
    stack = run_stack_from_dir(run_dir)
    agent_run = _is_agent_source_row(row, run_dir)

    # Agent orchestrator/framework + orchestrator LLM. For non-agentic runs
    # (e.g. run_source=main_app with only app_run_meta.json) these stay empty
    # instead of falling back to the ambient AGENT_* env vars, which describe
    # the orchestrator agent, not the main-app run.
    orchestrator = stack["orchestrator"] or (
        (os.environ.get("AGENT_ORCHESTRATOR") or "").strip() if agent_run else ""
    )
    model_name = stack["model_name"] or (_model_label() if agent_run else "")

    if orchestrator:
        row["orchestrator"] = orchestrator
    elif not agent_run:
        row["orchestrator"] = ""
    if model_name:
        row["model_name"] = model_name
    elif not agent_run:
        row["model_name"] = ""

    row["agent_orchestrator"] = orchestrator
    row["agent_model_name"] = model_name

    row["ocr_method"] = stack["ocr_method"]
    row["pii_method"] = stack["pii_method"]
    row["pii_llm_model"] = stack["pii_llm_model"]
    row["chosen_local_ocr_model"] = stack["chosen_local_ocr_model"]
    row["chosen_ocr_model"] = stack["chosen_ocr_model"]
    row["encourage_vlm_faces"] = stack["encourage_vlm_faces"]
    row["encourage_vlm_signatures"] = stack["encourage_vlm_signatures"]


def _metric_field(metrics: list[dict[str, Any]], name: str, field: str) -> Any:
    for m in metrics:
        if m.get("name") == name:
            return m.get(field)
    return ""


def _read_run_json(run_dir: Path, filename: str) -> dict[str, Any] | None:
    path = run_dir / filename
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _is_truthy_metric(val: Any) -> bool:
    if val is True:
        return True
    if isinstance(val, str) and val.strip().lower() in {"true", "1", "yes"}:
        return True
    return False


def _fill_deterministic_tier_columns(
    row: dict[str, Any],
    *,
    run_dir: Path,
    metrics: list[dict[str, Any]],
) -> None:
    """Populate gold geometry, OCR gold, and policy extraction columns."""
    geo = _read_run_json(run_dir, "gold_geometry.json")
    if geo is not None and geo.get("skipped"):
        row["gold_geometry_skipped"] = True
    elif geo is not None:
        row["gold_geometry_f1"] = geo.get("f1", "")
        row["gold_geometry_recall"] = geo.get("recall", "")
        row["gold_geometry_precision"] = geo.get("precision", "")
        row["gold_geometry_skipped"] = False
    elif _is_truthy_metric(_metric_field(metrics, "gold_geometry", "skipped")):
        row["gold_geometry_skipped"] = True
    else:
        score = _metric_field(metrics, "gold_geometry", "score")
        if score != "" and score is not None:
            row["gold_geometry_f1"] = score
            row["gold_geometry_skipped"] = False
        else:
            row["gold_geometry_skipped"] = True

    ocr = _read_run_json(run_dir, "ocr_gold.json")
    if ocr is not None:
        if ocr.get("skipped"):
            row["ocr_gold_skipped"] = True
        else:
            row["ocr_gold_f1"] = ocr.get("f1", "")
            row["ocr_gold_recall"] = ocr.get("recall", "")
            row["ocr_gold_precision"] = ocr.get("precision", "")
            row["ocr_gold_skipped"] = False
    elif _is_truthy_metric(_metric_field(metrics, "ocr_gold", "skipped")):
        row["ocr_gold_skipped"] = True
    else:
        score = _metric_field(metrics, "ocr_gold", "score")
        if score != "" and score is not None:
            row["ocr_gold_f1"] = score
            row["ocr_gold_skipped"] = False
        else:
            row["ocr_gold_skipped"] = True

    ocr_iou75 = _read_run_json(run_dir, "ocr_gold_iou75.json")
    if ocr_iou75 is not None:
        if ocr_iou75.get("skipped"):
            row["ocr_gold_iou75_skipped"] = True
        else:
            row["ocr_gold_f1_iou75"] = ocr_iou75.get("f1", "")
            row["ocr_gold_recall_iou75"] = ocr_iou75.get("recall", "")
            row["ocr_gold_precision_iou75"] = ocr_iou75.get("precision", "")
            row["ocr_gold_iou75_skipped"] = False
    elif _is_truthy_metric(_metric_field(metrics, "ocr_gold", "skipped")):
        # No ocr_gold_iou75.json (pre-refresh run): mirror the text-only skip
        # flag but leave the iou75 scores blank rather than copying text-only
        # values into a position-aware column.
        row["ocr_gold_iou75_skipped"] = True

    ocr_cov90 = _read_run_json(run_dir, "ocr_gold_cov90.json")
    if ocr_cov90 is not None:
        if ocr_cov90.get("skipped"):
            row["ocr_gold_cov90_skipped"] = True
        else:
            row["ocr_gold_f1_cov90"] = ocr_cov90.get("f1", "")
            row["ocr_gold_recall_cov90"] = ocr_cov90.get("recall", "")
            row["ocr_gold_precision_cov90"] = ocr_cov90.get("precision", "")
            row["ocr_gold_cov90_skipped"] = False
    elif _is_truthy_metric(_metric_field(metrics, "ocr_gold", "skipped")) or (
        ocr is not None and ocr.get("skipped")
    ):
        # No ocr_gold_cov90.json (pre-refresh run): mirror the text-only skip
        # flag but leave the cov90 scores blank.
        row["ocr_gold_cov90_skipped"] = True

    ocr_ink90 = _read_run_json(run_dir, "ocr_gold_ink90.json")
    if ocr_ink90 is not None:
        if ocr_ink90.get("skipped"):
            row["ocr_gold_ink90_skipped"] = True
        else:
            row["ocr_gold_f1_ink90"] = ocr_ink90.get("f1", "")
            row["ocr_gold_recall_ink90"] = ocr_ink90.get("recall", "")
            row["ocr_gold_precision_ink90"] = ocr_ink90.get("precision", "")
            row["ocr_gold_ink90_skipped"] = False
    elif _is_truthy_metric(_metric_field(metrics, "ocr_gold", "skipped")) or (
        ocr is not None and ocr.get("skipped")
    ):
        # No ocr_gold_ink90.json (pre-refresh run): mirror the text-only skip
        # flag but leave the ink90 scores blank.
        row["ocr_gold_ink90_skipped"] = True

    ext = _read_run_json(run_dir, "policy_extraction.json")
    if ext is not None:
        must = ext.get("must_redact") or {}
        row["policy_extraction_must_redact_f1"] = must.get("f1", "")
        deny = ext.get("deny_list")
        if isinstance(deny, dict):
            row["policy_extraction_deny_list_f1"] = deny.get("f1", "")
    else:
        score = _metric_field(metrics, "policy_extraction", "score")
        if score != "" and score is not None:
            row["policy_extraction_must_redact_f1"] = score


def _read_pass_strict_from_gate(run_dir: Path) -> str:
    gate_path = run_dir / "policy_gate.json"
    if not gate_path.is_file():
        return ""
    try:
        data = json.loads(gate_path.read_text(encoding="utf-8"))
        val = data.get("pass_strict")
        if val is None:
            return ""
        return "true" if val else "false"
    except (OSError, json.JSONDecodeError, TypeError):
        return ""


def _list_run_files(run_dir: Path) -> tuple[str, str]:
    if not run_dir.is_dir():
        return "", ""
    names = sorted(p.name for p in run_dir.iterdir() if p.is_file())
    primary = []
    intermediate = []
    for name in names:
        if name == "eval_summary.json":
            primary.append(name)
        elif name in {"redacted.pdf", "agent_review_file.csv"}:
            primary.append(name)
        else:
            intermediate.append(name)
    return ", ".join(primary), " ".join(intermediate)


def _migrate_csv_header(csv_path: Path, columns: list[str]) -> None:
    """Rewrite the header to *columns* when the file predates added columns.

    Older rows are mapped by their original header names, so column alignment
    stays correct for ``csv.DictReader`` consumers (e.g. the suite summary CSV).
    """
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        old_header = next(reader, None)
        old_rows = list(reader)
    if old_header is None or old_header == columns:
        return
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for old in old_rows:
            # Rows already written with the new column set map positionally by
            # the new header; older rows map by the header they were written with.
            if len(old) == len(columns):
                record = dict(zip(columns, old))
            else:
                record = dict(zip(old_header, old))
            writer.writerow([record.get(c, "") for c in columns])


def _append_row(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(SUMMARY_CSV_COLUMNS)
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        _migrate_csv_header(csv_path, columns)
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in columns})


def _run_source_from_rebuild_run(summary: dict[str, Any], run_dir: Path) -> str:
    """Infer CSV ``run_source`` when rebuilding from ``eval_summary.json`` on disk."""
    etk = str(summary.get("eval_turn_kind") or "").strip().lower()
    if etk == "app_redact":
        return "main_app"
    run_dir = run_dir.resolve()
    has_app = (run_dir / "app_run_meta.json").is_file()
    has_agent = (run_dir / "gradio_run_meta.json").is_file()
    if has_app and not has_agent:
        return "main_app"
    return "agent_gradio"


def append_eval_run_summary_row(
    *,
    summary: dict[str, Any],
    run_dir: Path,
    task_instructions: str = "",
    run_id: str | None = None,
    run_source: str = "agent_gradio",
    repeat: int | None = None,
    csv_paths: list[Path] | None = None,
    extra_csv_paths: list[Path] | None = None,
    skip_enabled_check: bool = False,
) -> Path | None:
    """Append one row from a Gradio ``eval_summary.json`` payload."""
    if not skip_enabled_check and not agent_eval_run_summary_csv_enabled():
        return None

    run_dir = run_dir.resolve()
    metrics = summary.get("metrics") or []
    if not isinstance(metrics, list):
        metrics = []

    eval_summary_file = run_dir / "eval_summary.json"
    output_files, intermediate_files = _list_run_files(run_dir)

    row: dict[str, Any] = {
        "run_id": run_id or run_dir.name,
        "document_name": summary.get("document_name") or "",
        "task_instructions_preview": (task_instructions or "")[:500],
        "orchestrator": (os.environ.get("AGENT_ORCHESTRATOR") or "").strip(),
        "model_name": _model_label(),
        "agent_llm_input_tokens": summary.get("agent_llm_input_tokens", ""),
        "agent_llm_output_tokens": summary.get("agent_llm_output_tokens", ""),
        "vlm_total_input_tokens": summary.get("vlm_total_input_tokens", ""),
        "vlm_total_output_tokens": summary.get("vlm_total_output_tokens", ""),
        "llm_total_input_tokens": summary.get("llm_total_input_tokens", ""),
        "llm_total_output_tokens": summary.get("llm_total_output_tokens", ""),
        "gold_case_path": summary.get("gold_case") or summary.get("fixture") or "",
        "eval_turn_kind": summary.get("eval_turn_kind") or "",
        "follow_up_steer_count": summary.get("follow_up_steer_count", ""),
        "run_source": run_source,
        **_benchmark_csv_metadata(),
        **_hybrid_ocr_env_columns(run_dir),
        "app_version": app_version_from_pyproject(),
        "run_timestamp_utc": _run_timestamp_from_dir(run_dir),
        "summary_appended_at_utc": _utc_now_iso(),
        "workflow_incomplete": summary.get("workflow_incomplete", ""),
        "overall_pass": summary.get("overall_pass", ""),
        "policy_strict_pass": _metric_field(metrics, "policy_strict", "pass"),
        "policy_strict_score": _metric_field(metrics, "policy_strict", "score"),
        "policy_strict_skipped": _metric_field(metrics, "policy_strict", "skipped"),
        "tool_correctness_pass": _metric_field(metrics, "tool_correctness", "pass"),
        "tool_correctness_score": _metric_field(metrics, "tool_correctness", "score"),
        "tool_correctness_skipped": _metric_field(
            metrics, "tool_correctness", "skipped"
        ),
        "task_completion_pass": _metric_field(metrics, "task_completion", "pass"),
        "task_completion_score": _metric_field(metrics, "task_completion", "score"),
        "task_completion_skipped": _metric_field(metrics, "task_completion", "skipped"),
        "pass_strict_from_gate": _read_pass_strict_from_gate(run_dir),
        **_pass_threshold_columns(),
        "run_dir": str(run_dir),
        "eval_summary_file": (
            str(eval_summary_file) if eval_summary_file.is_file() else ""
        ),
        "output_files": output_files,
        "intermediate_files": intermediate_files,
        "ocr_method": "",
        "pii_method": "",
        "pii_llm_model": "",
        "encourage_vlm_faces": "",
        "encourage_vlm_signatures": "",
    }
    _apply_run_stack_to_row(row, run_dir=run_dir)
    _fill_deterministic_tier_columns(row, run_dir=run_dir, metrics=metrics)
    if repeat is not None:
        row["repeat"] = str(int(repeat))

    if csv_paths is not None:
        paths = list(csv_paths)
    else:
        paths = [default_summary_csv_path()]
        if extra_csv_paths:
            paths.extend(extra_csv_paths)
    seen: set[str] = set()
    primary: Path | None = None
    for path in paths:
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        _append_row(path, row)
        if primary is None:
            primary = path.resolve()

    return primary or default_summary_csv_path()


def run_dir_workflow_incomplete(run_dir: Path) -> bool:
    """True when the run recorded no tool calls and no final agent output.

    Orchestrators that never emit a workflow_incomplete flag (e.g. pi) default
    to False, so an empty turn (no tool calls, empty final output) is treated
    as incomplete here.
    """
    try:
        from post_run_eval import agent_turn_produced_nothing
    except ImportError:
        return False
    run_dir = Path(run_dir)
    tool_args: dict[str, Any] = {}
    tool_args_path = run_dir / "tool_args.json"
    turn_meta_path = run_dir / "turn_meta.json"
    if not tool_args_path.is_file() and not turn_meta_path.is_file():
        return False
    if tool_args_path.is_file():
        try:
            loaded = json.loads(tool_args_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                tool_args = loaded
        except (OSError, json.JSONDecodeError):
            pass
    final_output = ""
    if turn_meta_path.is_file():
        try:
            meta = json.loads(turn_meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                final_output = str(meta.get("final_output") or "")
        except (OSError, json.JSONDecodeError):
            pass
    return agent_turn_produced_nothing(tool_args, final_output)


def append_regression_run_row(
    *,
    gates: GateSummary,
    run_dir: Path,
    gold_case_dir: Path,
    orchestrator: str,
    run_source: str = "regression",
    deepeval_metrics: list[dict[str, Any]] | None = None,
    repeat: int | None = None,
) -> Path | None:
    """Append one row after ``run_agent_regression`` (deterministic gates)."""
    if not agent_eval_run_summary_csv_enabled():
        return None

    run_dir = run_dir.resolve()
    policy = gates.policy_gate or {}
    pass_strict = policy.get("pass_strict")
    metrics = [
        {
            "name": "policy_strict",
            "pass": bool(pass_strict) if pass_strict is not None else False,
            "score": 1.0 if pass_strict else 0.0,
            "skipped": False,
        },
        {
            "name": "tool_correctness",
            "pass": None,
            "score": None,
            "skipped": True,
        },
        {
            "name": "task_completion",
            "pass": None,
            "score": None,
            "skipped": True,
        },
    ]
    if deepeval_metrics:
        by_name = {m.get("name"): m for m in metrics}
        for m in deepeval_metrics:
            if isinstance(m, dict) and m.get("name") in (
                "tool_correctness",
                "task_completion",
            ):
                by_name[m["name"]] = m
        metrics = [
            by_name[name]
            for name in ("policy_strict", "tool_correctness", "task_completion")
        ]
    overall = gates.exit_code == 0 and bool(pass_strict)
    summary = {
        "document_name": gold_case_dir.name,
        "gold_case": str(gold_case_dir.resolve()),
        "workflow_incomplete": run_dir_workflow_incomplete(run_dir),
        "overall_pass": overall,
        "metrics": metrics,
        "eval_turn_kind": "regression",
        "follow_up_steer_count": 0,
    }
    instructions_path = gold_case_dir / "instructions.txt"
    task = ""
    if instructions_path.is_file():
        task = instructions_path.read_text(encoding="utf-8")[:500]

    # Agent orchestrator token usage, persisted by write_run_artifacts.
    turn_meta_path = run_dir / "turn_meta.json"
    if turn_meta_path.is_file():
        try:
            turn_meta = json.loads(turn_meta_path.read_text(encoding="utf-8"))
            if isinstance(turn_meta, dict):
                summary.setdefault(
                    "agent_llm_input_tokens", turn_meta.get("llm_input_tokens", "")
                )
                summary.setdefault(
                    "agent_llm_output_tokens", turn_meta.get("llm_output_tokens", "")
                )
        except (OSError, json.JSONDecodeError):
            pass

    prev_orch = os.environ.get("AGENT_ORCHESTRATOR")
    os.environ["AGENT_ORCHESTRATOR"] = orchestrator
    try:
        return append_eval_run_summary_row(
            summary=summary,
            run_dir=run_dir,
            task_instructions=task,
            run_id=run_dir.name,
            run_source=run_source,
            repeat=repeat,
        )
    finally:
        if prev_orch is None:
            os.environ.pop("AGENT_ORCHESTRATOR", None)
        else:
            os.environ["AGENT_ORCHESTRATOR"] = prev_orch


def rebuild_eval_run_summary_csv(
    *,
    search_root: Path | None = None,
    dest: Path | None = None,
) -> int:
    """Rebuild ``eval_run_summary.csv`` from ``eval_summary.json`` under *search_root*."""
    _, _, eval_dir = _ensure_agent_imports()
    root = (search_root or eval_dir / "runs").resolve()
    out = (dest or default_summary_csv_path()).resolve()
    if out.is_file():
        out.unlink()

    count = 0
    if not root.is_dir():
        return 0

    summaries = sorted(root.rglob("eval_summary.json"), key=lambda p: p.stat().st_mtime)
    prev_suite = os.environ.get("BENCHMARK_SUITE_ID")
    prev_commit = os.environ.get("BENCHMARK_GIT_COMMIT")
    try:
        for summary_path in summaries:
            try:
                data = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            meta_path = summary_path.parent / "gradio_run_meta.json"
            task = ""
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    task = str(meta.get("task_instructions_preview") or "")
                except (OSError, json.JSONDecodeError):
                    pass
            run_id = summary_path.parent.name
            if summary_path.parent.name.startswith("gradio_"):
                run_id = summary_path.parent.name
            # Agent token usage lives in turn_meta.json (written by
            # write_run_artifacts), not in eval_summary.json — merge it in like
            # append_regression_run_row does.
            turn_meta_path = summary_path.parent / "turn_meta.json"
            if turn_meta_path.is_file():
                try:
                    turn_meta = json.loads(turn_meta_path.read_text(encoding="utf-8"))
                    if isinstance(turn_meta, dict):
                        data.setdefault(
                            "agent_llm_input_tokens",
                            turn_meta.get("llm_input_tokens", ""),
                        )
                        data.setdefault(
                            "agent_llm_output_tokens",
                            turn_meta.get("llm_output_tokens", ""),
                        )
                except (OSError, json.JSONDecodeError):
                    pass
            run_source = _run_source_from_rebuild_run(data, summary_path.parent)
            # Suite-layout run dirs (runs/<bench_...>/<surface>/<case>/) carry
            # their suite id + git sha in the path; restore both so rebuilt
            # rows keep their benchmark_suite_id / git_commit / run_source.
            parts = summary_path.parent.resolve().parts
            suite_idx = next(
                (i for i, part in enumerate(parts) if _BENCH_DIR_STAMP.match(part)),
                None,
            )
            if suite_idx is not None and len(parts) > suite_idx + 2:
                suite_id = parts[suite_idx]
                surface = parts[suite_idx + 1]
                os.environ["BENCHMARK_SUITE_ID"] = suite_id
                os.environ["BENCHMARK_GIT_COMMIT"] = suite_id.rsplit("_", 1)[-1]
                run_source = {
                    "agent": "benchmark_agent",
                    "harness": "benchmark_harness",
                    "main": "main_app",
                }.get(surface, run_source)
            else:
                os.environ.pop("BENCHMARK_SUITE_ID", None)
                os.environ.pop("BENCHMARK_GIT_COMMIT", None)
            append_eval_run_summary_row(
                summary=data,
                run_dir=summary_path.parent,
                task_instructions=task,
                run_id=run_id,
                run_source=run_source,
                csv_paths=[out],
                skip_enabled_check=True,
            )
            count += 1
    finally:
        if prev_suite is None:
            os.environ.pop("BENCHMARK_SUITE_ID", None)
        else:
            os.environ["BENCHMARK_SUITE_ID"] = prev_suite
        if prev_commit is None:
            os.environ.pop("BENCHMARK_GIT_COMMIT", None)
        else:
            os.environ["BENCHMARK_GIT_COMMIT"] = prev_commit
    return count
