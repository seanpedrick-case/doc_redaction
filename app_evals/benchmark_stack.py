"""Benchmark stack overrides (OCR / PII / local OCR model / app config env)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from derive_app_eval_instructions import AppEvalRedactionSettings


@dataclass(frozen=True)
class BenchmarkStackOverrides:
    """CLI/env overrides applied on top of gold ``app_eval_settings.json``."""

    text_extraction_method: str | None = None
    pii_identification_method: str | None = None
    pii_llm_model: str | None = None
    chosen_local_ocr_model: str | None = None
    chosen_ocr_model: str | None = None
    app_config_path: str | None = None
    # None = benchmark default (re-run OCR); False = reuse cached OCR results.
    overwrite_existing_ocr_results: bool | None = None
    # True when the user typed the flag explicitly (vs. parser/env defaults).
    pii_method_explicit: bool = False
    pii_llm_model_explicit: bool = False
    # --llm-base-url value: an inference-server endpoint is configured for the run.
    llm_base_url: str | None = None


def _local_ocr_text_extract_option() -> str:
    """The text-extraction option required for a local OCR engine override."""
    try:
        from tools.config import LOCAL_OCR_MODEL_TEXT_EXTRACT_OPTION

        return LOCAL_OCR_MODEL_TEXT_EXTRACT_OPTION
    except ImportError:
        return "Local OCR model - PDFs without selectable text"


def _no_redaction_requested(settings: AppEvalRedactionSettings) -> bool:
    """True when the case's own settings ask for text extraction only (no redaction).

    A suite-wide ``--pii-method`` override (e.g. AWS Comprehend) must not turn
    redaction on for such cases — their gold review files expect zero boxes.
    """
    try:
        from tools.config import NO_REDACTION_PII_OPTION
    except ImportError:
        NO_REDACTION_PII_OPTION = "Only extract text (no redaction)"
    pii = (settings.pii_identification_method or "").strip()
    return (
        bool(settings.text_extraction_only)
        or pii.casefold() == NO_REDACTION_PII_OPTION.casefold()
    )


def apply_benchmark_overrides(
    settings: AppEvalRedactionSettings,
    overrides: BenchmarkStackOverrides | None,
) -> AppEvalRedactionSettings:
    if overrides is None:
        out = settings
    else:
        out = _apply_overrides_inner(settings, overrides)
    if _vlm_free_ocr_route(out):
        out = _strip_custom_vlm_entities(out)
    return out


def _apply_overrides_inner(
    settings: AppEvalRedactionSettings,
    overrides: BenchmarkStackOverrides,
) -> AppEvalRedactionSettings:
    patch: dict[str, str] = {}
    if overrides.text_extraction_method:
        patch["text_extraction_method"] = overrides.text_extraction_method.strip()
    if not _no_redaction_requested(settings):
        native_method = (settings.pii_identification_method or "").strip()
        method = (overrides.pii_identification_method or "").strip()
        if (
            overrides.pii_llm_model_explicit
            and (overrides.pii_llm_model or "").strip()
            and _is_llm_pii_route(native_method)
            and not (overrides.pii_method_explicit and _is_llm_pii_route(method))
        ):
            # Model-only mode: an explicit --pii-llm-model implies an LLM route for
            # cases that natively use LLM PII, even when the suite-wide --pii-method
            # (explicit or env-defaulted) is non-LLM. Prefer the inference-server
            # route when an endpoint is configured for the run (--llm-base-url);
            # otherwise keep the case's native LLM method. An explicit LLM-route
            # --pii-method wins, and per-case --pii-method-case overrides are
            # applied later in the runner, so they still take precedence.
            if overrides.llm_base_url:
                try:
                    from tools.config import INFERENCE_SERVER_PII_OPTION
                except ImportError:
                    INFERENCE_SERVER_PII_OPTION = "Local inference server"
                method = INFERENCE_SERVER_PII_OPTION
            else:
                method = native_method
        if method:
            patch["pii_identification_method"] = method
    if overrides.pii_llm_model:
        patch["pii_llm_model"] = overrides.pii_llm_model.strip()
    if overrides.chosen_local_ocr_model:
        patch["chosen_local_ocr_model"] = overrides.chosen_local_ocr_model.strip()
        # A local OCR engine only takes effect under the local-OCR text extraction
        # method; when only the engine is overridden, switch the method too so the
        # override applies uniformly to every case.
        if not overrides.text_extraction_method:
            patch["text_extraction_method"] = _local_ocr_text_extract_option()
    if overrides.chosen_ocr_model:
        patch["chosen_ocr_model"] = overrides.chosen_ocr_model.strip()
    if overrides.app_config_path:
        patch["app_config_path"] = overrides.app_config_path.strip()
    if not patch:
        return settings
    return replace(settings, **patch)


def _vlm_free_ocr_route(settings: AppEvalRedactionSettings) -> bool:
    """True when the effective OCR route is plain text extraction / tesseract /
    paddle (no VLM in the loop), so CUSTOM_VLM_* entities can never be served."""
    local = (settings.chosen_local_ocr_model or "").strip().casefold()
    text = (settings.text_extraction_method or "").strip().casefold()
    if any(k in local for k in ("vlm", "inference", "bedrock", "gemini", "azure")):
        return False
    if any(
        k in text
        for k in (
            "vlm",
            "inference server",
            "bedrock",
            "gemini",
            "azure",
            "textract",
            "aws",
        )
    ):
        return False
    return True


def _strip_custom_vlm_entities(
    settings: AppEvalRedactionSettings,
) -> AppEvalRedactionSettings:
    """Drop CUSTOM_VLM_* entities (faces/signatures need a VLM backend) and the
    "Face detection" Textract checkbox, which likewise connects to Bedrock VLM
    even on a local OCR route (tools/file_redaction.py)."""

    def filt(val: Any) -> list[str]:
        return [v for v in (val or []) if not str(v).upper().startswith("CUSTOM_VLM_")]

    handwrite = [
        v
        for v in (settings.handwrite_signature_checkbox or [])
        if str(v).strip().casefold() != "face detection"
    ]

    return replace(
        settings,
        chosen_redact_entities=filt(settings.chosen_redact_entities),
        chosen_redact_comprehend_entities=filt(
            settings.chosen_redact_comprehend_entities
        ),
        chosen_llm_entities=filt(settings.chosen_llm_entities),
        handwrite_signature_checkbox=handwrite,
    )


def effective_ocr_method_label(settings: AppEvalRedactionSettings) -> str:
    """Resolved OCR label for manifests / CSV (includes local engine id when applicable)."""
    text = (settings.text_extraction_method or "").strip()
    local = (settings.chosen_local_ocr_model or "").strip()
    if not text:
        return local or "Local text"
    try:
        from tools.agentcore_harness import ui_ocr_method_to_tool_value
        from tools.config import LOCAL_OCR_MODEL_TEXT_EXTRACT_OPTION

        if text == LOCAL_OCR_MODEL_TEXT_EXTRACT_OPTION or (
            "local ocr" in text.casefold() and local
        ):
            return ui_ocr_method_to_tool_value(text, local)
    except ImportError:
        pass
    if local and "paddle" not in text.casefold() and "tesseract" not in text.casefold():
        return f"{text} ({local})"
    return text


def agent_ocr_tool_value(overrides: BenchmarkStackOverrides | None) -> str | None:
    """Map main-surface OCR flag names to the agent-side ``doc_redact`` ocr_method value.

    Accepts the same names as the main surface: ``--chosen-local-ocr-model`` values
    such as ``tesseract``, ``paddle``, ``hybrid-paddle-inference-server``,
    ``inference-server``, or the text-extraction labels via ``--ocr-method``
    (e.g. ``Local model - selectable text`` -> ``Local text``).
    """
    if overrides is None:
        return None
    text = (overrides.text_extraction_method or "").strip()
    local = (overrides.chosen_local_ocr_model or "").strip()
    if not text and not local:
        return None
    try:
        from tools.agentcore_harness import ui_ocr_method_to_tool_value

        return ui_ocr_method_to_tool_value(
            text or _local_ocr_text_extract_option(), local
        )
    except ImportError:
        return local or text or None


def overrides_from_argv(
    *,
    ocr_method: str | None,
    pii_method: str | None,
    chosen_local_ocr_model: str | None,
    app_config_path: str | None,
    chosen_ocr_model: str | None = None,
    pii_llm_model: str | None = None,
    ocr_method_explicit: bool = True,
    local_ocr_model_explicit: bool = False,
    chosen_ocr_model_explicit: bool = False,
    pii_llm_model_explicit: bool = False,
    inference_server_vlm_model: str | None = None,
    overwrite_existing_ocr_results: bool | None = None,
    pii_method_explicit: bool = False,
    llm_base_url: str | None = None,
) -> BenchmarkStackOverrides | None:
    # ``chosen_ocr_model`` / ``pii_llm_model`` default from env (e.g.
    # $CLOUD_VLM_MODEL_CHOICE / $CLOUD_LLM_PII_MODEL_CHOICE, often a Bedrock model
    # like amazon.nova-pro-v1:0). When the flag was not typed explicitly, that env
    # default must not be recorded as the model in use when the chosen stack does
    # not use it:
    if not chosen_ocr_model_explicit and chosen_local_ocr_model:
        local = chosen_local_ocr_model.strip().lower()
        if "inference-server" in local:
            # hybrid-paddle-inference-server / inference-server second pass runs on
            # the inference-server VLM (set from --model / DEFAULT_INFERENCE_SERVER_VLM_MODEL),
            # not on the cloud VLM choice.
            chosen_ocr_model = (inference_server_vlm_model or "").strip() or None
    if (
        not pii_llm_model_explicit
        and pii_method
        and "llm" not in pii_method.strip().lower()
    ):
        # Non-LLM PII route (Local, AWS Comprehend, ...): no PII-detector LLM is
        # used, so drop the env-defaulted model instead of reporting it.
        pii_llm_model = None
    if (
        not any(
            (
                ocr_method,
                pii_method,
                pii_llm_model,
                chosen_local_ocr_model,
                chosen_ocr_model,
                app_config_path,
            )
        )
        and overwrite_existing_ocr_results is None
    ):
        return None
    effective_ocr_method = ocr_method
    if chosen_local_ocr_model and local_ocr_model_explicit and not ocr_method_explicit:
        # Only the local OCR engine was chosen on the command line: map it back to
        # the local-OCR text-extraction method it requires, ignoring an env-default
        # --ocr-method value (e.g. DEFAULT_TEXT_EXTRACTION_MODEL from the app config).
        effective_ocr_method = _local_ocr_text_extract_option()
    return BenchmarkStackOverrides(
        text_extraction_method=effective_ocr_method,
        pii_identification_method=pii_method,
        pii_llm_model=pii_llm_model,
        chosen_local_ocr_model=chosen_local_ocr_model,
        chosen_ocr_model=chosen_ocr_model,
        app_config_path=app_config_path,
        overwrite_existing_ocr_results=overwrite_existing_ocr_results,
        pii_method_explicit=pii_method_explicit,
        pii_llm_model_explicit=pii_llm_model_explicit,
        llm_base_url=llm_base_url,
    )


_LLM_PII_ROUTE_TOKENS = (
    "llm",
    "transformers",
    "inference server",
    "inference-server",
    "bedrock",
)


def _is_llm_pii_route(method: str) -> bool:
    """True when a PII identification method name denotes an LLM-backed route.

    Checked before plain "local" so "Local transformers LLM" classifies as LLM.
    """
    key = (method or "").strip().casefold()
    return any(token in key for token in _LLM_PII_ROUTE_TOKENS)


def llm_pii_skip_reason(native_settings, effective_settings) -> str | None:
    """Skip reason for LLM-dependent gold cases, else None.

    Cases whose *native* PII method is an LLM route are blessed with LLM output
    (custom labels/instructions, e.g. LAUREN/UNIVERSITY). Forcing a non-LLM method
    (Local / GLiNER / Comprehend) cannot reproduce that gold — typically zero boxes —
    and selecting an LLM method with no resolvable model detects nothing either.
    Skip both situations with an explicit message so the suite log shows why.
    """
    native_method = (
        getattr(native_settings, "pii_identification_method", "") or ""
    ).strip()
    if not _is_llm_pii_route(native_method):
        return None
    effective_method = (
        getattr(effective_settings, "pii_identification_method", "") or ""
    ).strip()
    if not _is_llm_pii_route(effective_method):
        return (
            f"main surface skipped: case natively uses LLM PII ({native_method!r}) but the "
            f"effective PII method is non-LLM ({effective_method!r}); run it with an LLM "
            f"PII method and model (e.g. --pii-method/--pii-llm-model)"
        )
    from derive_app_eval_instructions import resolve_pii_llm_model

    explicit = (getattr(effective_settings, "pii_llm_model", "") or "").strip()
    model = resolve_pii_llm_model(effective_method, explicit)
    # Config files use the literal string "None" for unset model choices
    # (same convention as tools/run_vlm.py), so treat it as no model.
    if not model or model.strip().casefold() == "none":
        return (
            f"main surface skipped: case requires LLM PII ({effective_method!r}) but no LLM "
            f"model is configured (set --pii-llm-model or the route's config default)"
        )
    return None
