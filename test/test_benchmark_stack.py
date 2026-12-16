"""Tests for benchmark stack overrides."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from benchmark_stack import (  # noqa: E402
    BenchmarkStackOverrides,
    apply_benchmark_overrides,
    overrides_from_argv,
)
from derive_app_eval_instructions import AppEvalRedactionSettings  # noqa: E402


def test_apply_benchmark_overrides() -> None:
    base = AppEvalRedactionSettings(
        text_extraction_method="Local text",
        pii_identification_method="Local",
    )
    out = apply_benchmark_overrides(
        base,
        BenchmarkStackOverrides(
            text_extraction_method="Local OCR model - PDFs without selectable text",
            chosen_local_ocr_model="hybrid-paddle-inference-server",
            chosen_ocr_model="qwen_3_5_27b",
            pii_identification_method="LLM (AWS Bedrock)",
            pii_llm_model="anthropic.claude-3-7-sonnet-20250219-v1:0",
        ),
    )
    assert "Local OCR" in out.text_extraction_method
    assert out.chosen_local_ocr_model == "hybrid-paddle-inference-server"
    assert out.chosen_ocr_model == "qwen_3_5_27b"
    assert out.pii_identification_method == "LLM (AWS Bedrock)"
    assert out.pii_llm_model == "anthropic.claude-3-7-sonnet-20250219-v1:0"


def test_overrides_from_argv_empty() -> None:
    assert (
        overrides_from_argv(
            ocr_method=None,
            pii_method=None,
            chosen_local_ocr_model=None,
            app_config_path=None,
        )
        is None
    )


def test_overrides_from_argv_chosen_ocr_model() -> None:
    out = overrides_from_argv(
        ocr_method=None,
        pii_method=None,
        chosen_local_ocr_model="hybrid-paddle-vlm",
        app_config_path=None,
        chosen_ocr_model="gemma-3-27b",
    )
    assert out is not None
    assert out.chosen_ocr_model == "gemma-3-27b"
    assert out.chosen_local_ocr_model == "hybrid-paddle-vlm"


def test_apply_benchmark_overrides_local_model_switches_extraction_method() -> None:
    """Overriding only the local OCR engine must also select the local-OCR method."""
    base = AppEvalRedactionSettings(
        text_extraction_method="Local model - selectable text",
        pii_identification_method="Local",
    )
    out = apply_benchmark_overrides(
        base, BenchmarkStackOverrides(chosen_local_ocr_model="paddle")
    )
    assert out.chosen_local_ocr_model == "paddle"
    assert "local ocr" in out.text_extraction_method.casefold()


def test_apply_benchmark_overrides_explicit_ocr_method_wins() -> None:
    base = AppEvalRedactionSettings(
        text_extraction_method="Local model - selectable text",
        pii_identification_method="Local",
    )
    out = apply_benchmark_overrides(
        base,
        BenchmarkStackOverrides(
            text_extraction_method="AWS Textract",
            chosen_local_ocr_model="paddle",
        ),
    )
    assert out.text_extraction_method == "AWS Textract"
    assert out.chosen_local_ocr_model == "paddle"


def test_overrides_from_argv_explicit_local_ocr_model_maps_back_to_ocr_method() -> None:
    """Only --chosen-local-ocr-model given on the CLI: the env-default --ocr-method
    value must be replaced by the local-OCR extraction method the engine needs."""
    out = overrides_from_argv(
        ocr_method="Local model - selectable text",  # env default, not an explicit flag
        pii_method=None,
        chosen_local_ocr_model="tesseract",
        app_config_path=None,
        ocr_method_explicit=False,
        local_ocr_model_explicit=True,
    )
    assert out is not None
    assert out.chosen_local_ocr_model == "tesseract"
    assert "local ocr" in out.text_extraction_method.casefold()
    assert out.text_extraction_method != "Local model - selectable text"


def test_overrides_from_argv_explicit_ocr_method_still_wins() -> None:
    out = overrides_from_argv(
        ocr_method="AWS Textract",
        pii_method=None,
        chosen_local_ocr_model="tesseract",
        app_config_path=None,
        ocr_method_explicit=True,
        local_ocr_model_explicit=True,
    )
    assert out is not None
    assert out.text_extraction_method == "AWS Textract"


def test_overrides_from_argv_env_defaults_do_not_trigger_mapping() -> None:
    """Both values coming from env defaults keeps the env ocr-method unchanged."""
    out = overrides_from_argv(
        ocr_method="Local model - selectable text",
        pii_method=None,
        chosen_local_ocr_model="paddle",
        app_config_path=None,
        ocr_method_explicit=False,
        local_ocr_model_explicit=False,
    )
    assert out is not None
    assert out.text_extraction_method == "Local model - selectable text"


def test_overrides_from_argv_inference_server_ocr_uses_inference_server_vlm() -> None:
    """hybrid-paddle-inference-server with only env-default --chosen-ocr-model
    (a stale cloud VLM like amazon.nova-pro-v1:0) must record the inference-server
    VLM model (--model), not the cloud default."""
    out = overrides_from_argv(
        ocr_method=None,
        pii_method="Local",
        chosen_local_ocr_model="hybrid-paddle-inference-server",
        app_config_path=None,
        chosen_ocr_model="amazon.nova-pro-v1:0",  # env default, not typed
        pii_llm_model="amazon.nova-pro-v1:0",  # env default, not typed
        local_ocr_model_explicit=True,
        chosen_ocr_model_explicit=False,
        pii_llm_model_explicit=False,
        inference_server_vlm_model="unsloth/Qwen4-35B-A3B-GGUF",
    )
    assert out is not None
    assert out.chosen_local_ocr_model == "hybrid-paddle-inference-server"
    assert out.chosen_ocr_model == "unsloth/Qwen4-35B-A3B-GGUF"
    # Local PII route uses no PII-detector LLM -> env default dropped
    assert out.pii_llm_model is None


def test_overrides_from_argv_explicit_flags_keep_typed_models() -> None:
    out = overrides_from_argv(
        ocr_method=None,
        pii_method="LLM (AWS Bedrock)",
        chosen_local_ocr_model="hybrid-paddle-inference-server",
        app_config_path=None,
        chosen_ocr_model="my-vlm",
        pii_llm_model="my-pii-llm",
        local_ocr_model_explicit=True,
        chosen_ocr_model_explicit=True,
        pii_llm_model_explicit=True,
        inference_server_vlm_model="unsloth/Qwen4-35B-A3B-GGUF",
    )
    assert out is not None
    assert out.chosen_ocr_model == "my-vlm"
    assert out.pii_llm_model == "my-pii-llm"  # LLM route keeps even the env default


def test_overrides_from_argv_llm_pii_method_keeps_env_default_model() -> None:
    """When the PII method IS an LLM route, the env-default pii_llm_model is real."""
    out = overrides_from_argv(
        ocr_method=None,
        pii_method="LLM (inference server)",
        chosen_local_ocr_model=None,
        app_config_path=None,
        pii_llm_model="amazon.nova-pro-v1:0",
        pii_llm_model_explicit=False,
    )
    assert out is not None
    assert out.pii_llm_model == "amazon.nova-pro-v1:0"


def test_overrides_from_argv_inference_server_without_vlm_model_drops_cloud_default() -> (
    None
):
    out = overrides_from_argv(
        ocr_method=None,
        pii_method=None,
        chosen_local_ocr_model="inference-server",
        app_config_path=None,
        chosen_ocr_model="amazon.nova-pro-v1:0",
        chosen_ocr_model_explicit=False,
        local_ocr_model_explicit=True,
        inference_server_vlm_model=None,
    )
    assert out is not None
    assert out.chosen_ocr_model is None


def test_pii_override_skipped_for_text_extraction_only_case() -> None:
    base = AppEvalRedactionSettings(
        text_extraction_method="Local OCR model - PDFs without selectable text",
        pii_identification_method="Only extract text (no redaction)",
        text_extraction_only=True,
    )
    out = apply_benchmark_overrides(
        base,
        BenchmarkStackOverrides(
            text_extraction_method="AWS Textract",
            pii_identification_method="AWS Comprehend",
        ),
    )
    # OCR override still applies, but a no-redaction case must stay no-redaction.
    assert out.text_extraction_method == "AWS Textract"
    assert out.pii_identification_method == "Only extract text (no redaction)"
    assert out.text_extraction_only is True


def test_pii_override_applies_for_normal_redacting_case() -> None:
    base = AppEvalRedactionSettings(
        text_extraction_method="Local text",
        pii_identification_method="Local",
    )
    out = apply_benchmark_overrides(
        base,
        BenchmarkStackOverrides(pii_identification_method="AWS Comprehend"),
    )
    assert out.pii_identification_method == "AWS Comprehend"
