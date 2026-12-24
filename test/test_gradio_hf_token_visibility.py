"""HF token box visibility follows the selected orchestrator provider."""

from __future__ import annotations

import sys
from pathlib import Path

_SHARED = Path(__file__).resolve().parents[1] / "agent-redact" / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

import gradio_app as ga


def test_hf_token_box_visible_for_huggingface_provider(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", False)
    assert ga._hf_token_box_visible("huggingface") is True
    assert ga._hf_token_box_visible("hf") is True
    assert ga._hf_token_box_visible("Hugging Face") is True


def test_hf_token_box_hidden_for_other_providers_off_hf_space(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", False)
    monkeypatch.setenv("AGENT_DEPLOYMENT_PROFILE", "local-docker")
    assert ga._hf_token_box_visible("llama-cpp") is False
    assert ga._hf_token_box_visible("google-gemini") is False
    assert ga._hf_token_box_visible("amazon-bedrock") is False


def test_hf_token_box_always_visible_on_hf_space(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", True)
    assert ga._hf_token_box_visible("google-gemini") is True


def test_backend_model_choices_update_returns_token_visibility(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", False)
    monkeypatch.setenv("AGENT_DEPLOYMENT_PROFILE", "local-docker")

    _model, token_update, _gemini_update, _blurb = ga._backend_model_choices_update(
        "huggingface"
    )
    assert token_update["visible"] is True

    _model, token_update, _gemini_update, _blurb = ga._backend_model_choices_update(
        "llama-cpp"
    )
    assert token_update["visible"] is False


def test_gemini_key_box_hidden_for_hf_provider_on_hf_space(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", True)
    monkeypatch.setenv("AGENT_DEPLOYMENT_PROFILE", "hf-space")

    kwargs = ga._gemini_key_box_kwargs("huggingface")
    assert kwargs["visible"] is False
    assert "required" not in kwargs["label"].lower()


def test_gemini_key_box_required_wording_only_for_gemini_on_hf_space(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", True)
    monkeypatch.setenv("AGENT_DEPLOYMENT_PROFILE", "hf-space")

    kwargs = ga._gemini_key_box_kwargs("google-gemini")
    assert kwargs["visible"] is True
    assert "required" in kwargs["label"].lower()
    assert "Required" in kwargs["placeholder"]


def test_gemini_key_box_stays_visible_off_hf_space(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", False)
    monkeypatch.setenv("AGENT_DEPLOYMENT_PROFILE", "local-docker")

    kwargs = ga._gemini_key_box_kwargs("huggingface")
    assert kwargs["visible"] is True
    assert "session override" in kwargs["label"]


def test_backend_blurb_provider_aware_on_hf_space(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", True)
    monkeypatch.setenv("AGENT_DEPLOYMENT_PROFILE", "hf-space")

    hf_text = ga._backend_blurb_text("huggingface")
    assert "Hugging Face inference router" in hf_text
    assert "Paste your **Gemini API key**" not in hf_text

    gemini_text = ga._backend_blurb_text("google-gemini")
    assert "Gemini API key" in gemini_text


def test_backend_blurb_generic_off_hf_space(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", False)
    monkeypatch.setenv("AGENT_DEPLOYMENT_PROFILE", "local-docker")

    text = ga._backend_blurb_text("huggingface")
    assert "Choose which LLM powers the agent" in text


def test_gemini_key_error_only_for_gemini_provider_on_hf_space(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", True)
    monkeypatch.setenv("AGENT_DEPLOYMENT_PROFILE", "hf-space")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # HF router provider selected: no Gemini key needed (HF_TOKEN authenticates).
    monkeypatch.setenv("AGENT_DEFAULT_PROVIDER", "huggingface")
    assert ga._gemini_key_error() is None

    # Gemini provider selected without a key: error prompting for a key.
    monkeypatch.setenv("AGENT_DEFAULT_PROVIDER", "google-gemini")
    err = ga._gemini_key_error()
    assert err is not None and "Gemini API key required" in err

    # Gemini provider with a key configured: no error.
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert ga._gemini_key_error() is None


def test_gemini_key_error_not_raised_off_hf_space(monkeypatch):
    monkeypatch.setattr(ga, "IS_HF_SPACE", False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("AGENT_DEFAULT_PROVIDER", "google-gemini")
    assert ga._gemini_key_error() is None
