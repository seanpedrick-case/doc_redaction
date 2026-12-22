"""Tests for CLI app-eval model recording (tools/app_eval_hook.py).

The CLI eval path must record the OCR engine / VLM model / PII LLM model that
the run actually used, without leaking argparse defaults for routes that use
no model (e.g. paddle OCR or Local PII).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
for _p in (str(_REPO), str(_EVAL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import post_run_app_eval  # noqa: E402

from tools.app_eval_hook import run_cli_app_eval_if_requested  # noqa: E402


def _fake_args(**overrides) -> argparse.Namespace:
    base = dict(
        app_eval=True,
        input_file=["doc.pdf"],
        output_dir="out",
        redact_entities=[],
        comprehend_entities=[],
        llm_entities=[],
        deny_list_file=None,
        allow_list_file=None,
        ocr_method="Local OCR model - PDFs without selectable text",
        pii_detector="Local",
        chosen_local_ocr_model="paddle",
        inference_server_vlm_model="",
        vlm_model_choice="amazon.nova-pro-v1:0",  # argparse-style default
        llm_model_choice="anthropic.claude-sonnet-4-6",  # argparse-style default
        inference_server_pii_model="",
        page_min=0,
        page_max=0,
        text_extraction_only=False,
        handwrite_signature_extraction=[],
        custom_llm_instructions="",
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _run_and_capture(monkeypatch, args):
    captured = {}

    def fake_write_app_post_run_eval(*, pdf_path, document_name, settings, search_root):
        captured["settings"] = settings
        return None, ""

    monkeypatch.setattr(
        post_run_app_eval, "write_app_post_run_eval", fake_write_app_post_run_eval
    )
    run_cli_app_eval_if_requested(args)
    assert "settings" in captured, "eval hook did not run"
    return captured["settings"]


def test_records_hybrid_inference_server_engine_and_model(monkeypatch):
    settings = _run_and_capture(
        monkeypatch,
        _fake_args(
            chosen_local_ocr_model="hybrid-paddle-inference-server",
            inference_server_vlm_model="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        ),
    )
    assert settings.chosen_local_ocr_model == "hybrid-paddle-inference-server"
    assert settings.chosen_ocr_model == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
    assert settings.pii_llm_model == ""


def test_paddle_engine_does_not_leak_vlm_default(monkeypatch):
    settings = _run_and_capture(
        monkeypatch, _fake_args(chosen_local_ocr_model="paddle")
    )
    assert settings.chosen_local_ocr_model == "paddle"
    assert settings.chosen_ocr_model == ""


def test_local_pii_does_not_leak_llm_default(monkeypatch):
    settings = _run_and_capture(monkeypatch, _fake_args(pii_detector="Local"))
    assert settings.pii_llm_model == ""


def test_gliner_pii_does_not_leak_llm_default(monkeypatch):
    settings = _run_and_capture(monkeypatch, _fake_args(pii_detector="GLiNER (local)"))
    assert settings.pii_llm_model == ""


def test_bedrock_llm_pii_records_llm_model_choice(monkeypatch):
    settings = _run_and_capture(
        monkeypatch,
        _fake_args(
            pii_detector="LLM (AWS Bedrock)",
            llm_model_choice="anthropic.claude-sonnet-4-6",
        ),
    )
    assert settings.pii_llm_model == "anthropic.claude-sonnet-4-6"


def test_inference_server_pii_records_pii_model(monkeypatch):
    settings = _run_and_capture(
        monkeypatch,
        _fake_args(
            pii_detector="Inference server LLM",
            inference_server_pii_model="unsloth/Qwen4-35B-A3B-GGUF",
        ),
    )
    assert settings.pii_llm_model == "unsloth/Qwen4-35B-A3B-GGUF"


def test_skips_when_eval_not_requested(monkeypatch):
    called = []

    def fake_write(**kwargs):
        called.append(True)
        return None, ""

    monkeypatch.setattr(post_run_app_eval, "write_app_post_run_eval", fake_write)
    args = _fake_args(app_eval=False)
    monkeypatch.setattr("tools.app_eval_hook.APP_EVAL_ENABLED", False)
    run_cli_app_eval_if_requested(args)
    assert called == []
