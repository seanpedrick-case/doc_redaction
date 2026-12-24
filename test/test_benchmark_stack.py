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


def test_overrides_from_argv_no_flags_returns_none() -> None:
    out = overrides_from_argv(
        ocr_method=None,
        pii_method=None,
        chosen_local_ocr_model=None,
        app_config_path=None,
    )
    assert out is None


def test_overrides_from_argv_overwrite_ocr_opt_out_only() -> None:
    out = overrides_from_argv(
        ocr_method=None,
        pii_method=None,
        chosen_local_ocr_model=None,
        app_config_path=None,
        overwrite_existing_ocr_results=False,
    )
    assert out is not None
    assert out.overwrite_existing_ocr_results is False


def test_overrides_from_argv_overwrite_ocr_preserved_with_other_flags() -> None:
    out = overrides_from_argv(
        ocr_method="Local OCR model - PDFs without selectable text",
        pii_method="Local",
        chosen_local_ocr_model="hybrid-paddle-inference-server",
        app_config_path=None,
        overwrite_existing_ocr_results=False,
    )
    assert out is not None
    assert out.overwrite_existing_ocr_results is False
    assert out.chosen_local_ocr_model == "hybrid-paddle-inference-server"


def test_overrides_from_argv_overwrite_ocr_default_unspecified() -> None:
    out = overrides_from_argv(
        ocr_method="Local OCR model - PDFs without selectable text",
        pii_method="Local",
        chosen_local_ocr_model="paddle",
        app_config_path=None,
    )
    assert out is not None
    assert out.overwrite_existing_ocr_results is None


# --- LLM-dependent case skip logic -------------------------------------------

import types  # noqa: E402

import pytest  # noqa: E402
from benchmark_stack import _is_llm_pii_route, llm_pii_skip_reason  # noqa: E402


def _pii_settings(method: str, model: str = "") -> AppEvalRedactionSettings:
    return AppEvalRedactionSettings(
        pii_identification_method=method, pii_llm_model=model
    )


def test_llm_route_detection() -> None:
    assert _is_llm_pii_route("Local transformers LLM")
    assert _is_llm_pii_route("LLM (AWS Bedrock)")
    assert _is_llm_pii_route("Inference server LLM")
    assert not _is_llm_pii_route("Local")
    assert not _is_llm_pii_route("GLiNER (local)")
    assert not _is_llm_pii_route("AWS Comprehend")
    assert not _is_llm_pii_route("Only extract text (no redaction)")
    assert not _is_llm_pii_route("")


def test_skip_when_llm_case_forced_to_local() -> None:
    reason = llm_pii_skip_reason(
        _pii_settings("Local transformers LLM"), _pii_settings("Local")
    )
    assert reason is not None
    assert "non-LLM" in reason


def test_skip_when_llm_case_forced_to_gliner() -> None:
    reason = llm_pii_skip_reason(
        _pii_settings("Local transformers LLM"), _pii_settings("GLiNER (local)")
    )
    assert reason is not None
    assert "non-LLM" in reason


def test_no_skip_when_llm_case_runs_with_llm_method_and_model() -> None:
    assert (
        llm_pii_skip_reason(
            _pii_settings("Local transformers LLM"),
            _pii_settings("Local transformers LLM", "my-local-model"),
        )
        is None
    )


def test_skip_when_llm_method_has_no_resolvable_model(monkeypatch) -> None:
    import derive_app_eval_instructions as dae

    monkeypatch.setattr(dae, "resolve_pii_llm_model", lambda method, explicit: "")
    reason = llm_pii_skip_reason(
        _pii_settings("Local transformers LLM"), _pii_settings("Local transformers LLM")
    )
    assert reason is not None
    assert "no LLM model" in reason


def test_no_skip_for_non_llm_native_cases() -> None:
    assert llm_pii_skip_reason(_pii_settings("Local"), _pii_settings("Local")) is None
    assert (
        llm_pii_skip_reason(
            _pii_settings("Local"), _pii_settings("LLM (AWS Bedrock)", "m")
        )
        is None
    )
    assert (
        llm_pii_skip_reason(_pii_settings("GLiNER (local)"), _pii_settings("Local"))
        is None
    )


def test_run_main_surface_skips_llm_native_case_forced_to_local(
    monkeypatch, tmp_path
) -> None:
    import run_benchmark_suite as rbs

    repo = Path(__file__).resolve().parents[1]
    case_dir = repo / "app_evals" / "gold" / "difficult_ocr_professor_email_llm_pii"
    if not case_dir.is_dir():
        pytest.skip("gold case not present")
    calls: list = []
    fake_cli = types.ModuleType("cli_redact")
    fake_cli.main = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "cli_redact", fake_cli)

    rec = rbs._run_main_surface(
        case_dir,
        "test_suite",
        tmp_path,
        overrides=BenchmarkStackOverrides(pii_identification_method="Local"),
        repeat_index=1,
    )
    assert rec["skipped"] is True
    assert "LLM PII" in rec["message"]
    assert calls == []  # redaction never invoked


def test_run_main_surface_runs_llm_case_when_model_resolvable(
    monkeypatch, tmp_path
) -> None:
    import derive_app_eval_instructions as dae
    import run_benchmark_suite as rbs

    repo = Path(__file__).resolve().parents[1]
    case_dir = repo / "app_evals" / "gold" / "difficult_ocr_professor_email_llm_pii"
    if not case_dir.is_dir():
        pytest.skip("gold case not present")
    monkeypatch.setattr(
        dae, "resolve_pii_llm_model", lambda method, explicit: "test-model"
    )
    calls: list = []
    fake_cli = types.ModuleType("cli_redact")
    fake_cli.main = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "cli_redact", fake_cli)

    rec = rbs._run_main_surface(case_dir, "test_suite", tmp_path, repeat_index=1)
    assert rec["skipped"] is False
    assert len(calls) == 1
    assert calls[0]["direct_mode_args"]["pii_detector"] == "Local transformers LLM"


def test_skip_when_resolved_model_is_literal_none(monkeypatch) -> None:
    """Config files use the literal string 'None' for unset model choices."""
    import derive_app_eval_instructions as dae

    monkeypatch.setattr(dae, "resolve_pii_llm_model", lambda method, explicit: "None")
    reason = llm_pii_skip_reason(
        _pii_settings("Local transformers LLM"), _pii_settings("Local transformers LLM")
    )
    assert reason is not None
    assert "no LLM model" in reason


def _model_only_overrides(**kwargs) -> BenchmarkStackOverrides:
    """Overrides for --pii-llm-model <model> --llm-base-url <url> (model-only mode)."""
    defaults = {
        "pii_identification_method": "Local",
        "pii_llm_model": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        "pii_method_explicit": True,
        "pii_llm_model_explicit": True,
        "llm_base_url": "http://localhost:8008/v1",
    }
    defaults.update(kwargs)
    return BenchmarkStackOverrides(**defaults)


def test_model_only_flag_auto_routes_llm_case_to_inference_server() -> None:
    """--pii-llm-model + --llm-base-url implies the inference-server PII route for
    LLM-native cases, even when the suite-wide --pii-method is explicitly non-LLM."""
    effective = apply_benchmark_overrides(
        _pii_settings("Local transformers LLM"), _model_only_overrides()
    )
    assert effective.pii_identification_method == "Local inference server"
    assert effective.pii_llm_model == "unsloth/Muse-Glimmer-1.5-30B-GGUF"


def test_model_only_flag_without_base_url_keeps_native_method() -> None:
    effective = apply_benchmark_overrides(
        _pii_settings("Local transformers LLM"),
        _model_only_overrides(llm_base_url=None),
    )
    assert effective.pii_identification_method == "Local transformers LLM"
    assert effective.pii_llm_model == "unsloth/Muse-Glimmer-1.5-30B-GGUF"


def test_model_only_flag_without_any_method_override() -> None:
    """No --pii-method at all: the model flag still implies the LLM route."""
    effective = apply_benchmark_overrides(
        _pii_settings("Local transformers LLM"),
        _model_only_overrides(
            pii_identification_method=None, pii_method_explicit=False
        ),
    )
    assert effective.pii_identification_method == "Local inference server"


def test_model_only_flag_explicit_llm_method_wins() -> None:
    effective = apply_benchmark_overrides(
        _pii_settings("Local transformers LLM"),
        _model_only_overrides(pii_identification_method="LLM (AWS Bedrock)"),
    )
    assert effective.pii_identification_method == "LLM (AWS Bedrock)"
    assert effective.pii_llm_model == "unsloth/Muse-Glimmer-1.5-30B-GGUF"


def test_model_only_flag_requires_explicit_model() -> None:
    """An env-defaulted (non-explicit) model must not trigger the auto-route."""
    effective = apply_benchmark_overrides(
        _pii_settings("Local transformers LLM"),
        _model_only_overrides(pii_llm_model_explicit=False),
    )
    assert effective.pii_identification_method == "Local"


def test_model_only_flag_leaves_non_llm_native_cases_alone() -> None:
    effective = apply_benchmark_overrides(
        _pii_settings("Local"), _model_only_overrides()
    )
    assert effective.pii_identification_method == "Local"
    effective = apply_benchmark_overrides(
        _pii_settings("GLiNER (local)"), _model_only_overrides()
    )
    assert effective.pii_identification_method == "Local"


def test_model_only_flag_skipped_for_text_extraction_only_case() -> None:
    settings = AppEvalRedactionSettings(
        pii_identification_method="Local transformers LLM",
        text_extraction_only=True,
    )
    effective = apply_benchmark_overrides(settings, _model_only_overrides())
    assert effective.pii_identification_method == "Local transformers LLM"


def test_run_main_surface_model_only_flag_runs_llm_case_on_inference_server(
    monkeypatch, tmp_path
) -> None:
    """Wiring: model-only overrides run the LLM-native gold case via the
    inference-server PII route with the requested model in the direct args."""
    import run_benchmark_suite as rbs

    repo = Path(__file__).resolve().parents[1]
    case_dir = repo / "app_evals" / "gold" / "difficult_ocr_professor_email_llm_pii"
    if not case_dir.is_dir():
        pytest.skip("gold case not present")
    calls: list = []
    fake_cli = types.ModuleType("cli_redact")
    fake_cli.main = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "cli_redact", fake_cli)

    rec = rbs._run_main_surface(
        case_dir,
        "test_suite",
        tmp_path,
        overrides=_model_only_overrides(),
        repeat_index=1,
    )
    assert rec["skipped"] is False
    assert len(calls) == 1
    direct = calls[0]["direct_mode_args"]
    assert direct["pii_detector"] == "Local inference server"
    assert direct["inference_server_pii_model"] == "unsloth/Muse-Glimmer-1.5-30B-GGUF"


def _settings_with_vlm_entities() -> AppEvalRedactionSettings:
    return AppEvalRedactionSettings(
        text_extraction_method="Local OCR model - PDFs without selectable text",
        pii_identification_method="Local",
        chosen_redact_entities=["PERSON", "CUSTOM_VLM_SIGNATURE", "CUSTOM_VLM_FACES"],
        chosen_redact_comprehend_entities=["NAME", "CUSTOM_VLM_FACES"],
    )


def test_custom_vlm_entities_stripped_for_tesseract_route() -> None:
    out = apply_benchmark_overrides(
        _settings_with_vlm_entities(),
        BenchmarkStackOverrides(chosen_local_ocr_model="tesseract"),
    )
    assert out.chosen_redact_entities == ["PERSON"]
    assert out.chosen_redact_comprehend_entities == ["NAME"]
    assert out.merged_entities() == ["NAME", "PERSON"]


def test_custom_vlm_entities_kept_for_vlm_route() -> None:
    out = apply_benchmark_overrides(
        _settings_with_vlm_entities(),
        BenchmarkStackOverrides(chosen_local_ocr_model="hybrid-paddle-vlm"),
    )
    assert "CUSTOM_VLM_SIGNATURE" in out.chosen_redact_entities
    assert "CUSTOM_VLM_FACES" in out.chosen_redact_entities


def test_custom_vlm_entities_stripped_without_overrides_when_route_is_plain() -> None:
    base = _settings_with_vlm_entities()
    base.chosen_local_ocr_model = "paddle"
    out = apply_benchmark_overrides(base, None)
    assert out.chosen_redact_entities == ["PERSON"]


def test_face_detection_checkbox_stripped_for_tesseract_route() -> None:
    base = _settings_with_vlm_entities()
    base.handwrite_signature_checkbox = ["Extract handwriting", "Face detection"]
    out = apply_benchmark_overrides(
        base,
        BenchmarkStackOverrides(chosen_local_ocr_model="tesseract"),
    )
    assert out.handwrite_signature_checkbox == ["Extract handwriting"]
    kept = apply_benchmark_overrides(
        base,
        BenchmarkStackOverrides(chosen_local_ocr_model="hybrid-paddle-vlm"),
    )
    assert "Face detection" in (kept.handwrite_signature_checkbox or [])
