"""Tests for Hugging Face router support on the inference-server route.

Covers tools.config helpers (is_huggingface_router_url,
get_inference_server_api_key) and the auth / strict-OpenAI-payload behaviour
added to call_inference_server_api (tools/llm_funcs.py) and
_call_inference_server_vlm_api (tools/custom_image_analyser_engine.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.config import (  # noqa: E402
    get_inference_server_api_key,
    is_huggingface_router_url,
)

HF_URL = "https://router.huggingface.co"
HF_MODEL = "meta-models/Muse-Glimmer-1.5-30B"


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _capture_post(monkeypatch, module, payload):
    """Patch requests.post on *module*; return a list that captures call kwargs."""
    calls = []

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return _FakeResponse(payload)

    monkeypatch.setattr(module.requests, "post", fake_post)
    return calls


def test_is_huggingface_router_url():
    assert is_huggingface_router_url("https://router.huggingface.co") is True
    assert is_huggingface_router_url("https://router.huggingface.co/v1") is True
    assert is_huggingface_router_url("http://localhost:8080") is False
    assert is_huggingface_router_url("https://huggingface.co.evil.com") is False
    assert is_huggingface_router_url("https://not-huggingface.co") is False
    assert is_huggingface_router_url("") is False
    assert is_huggingface_router_url(None) is False


def test_get_inference_server_api_key_reads_env_first(monkeypatch):
    monkeypatch.setenv("INFERENCE_SERVER_API_KEY", "hf_env_token")
    assert get_inference_server_api_key() == "hf_env_token"
    monkeypatch.delenv("INFERENCE_SERVER_API_KEY")
    assert get_inference_server_api_key() == ""


def test_call_inference_server_api_hf_router_auth_and_strict_payload(monkeypatch):
    import tools.llm_funcs as llm_funcs

    payload = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    calls = _capture_post(monkeypatch, llm_funcs, payload)

    gen_config = llm_funcs.LocalLLMGenerationConfig(stream=False)
    result = llm_funcs.call_inference_server_api(
        "Extract PII",
        "You are a PII detector",
        gen_config,
        api_url=HF_URL,
        model_name=HF_MODEL,
        api_key="hf_test_token",
    )

    assert result["choices"][0]["message"]["content"] == "ok"
    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == f"{HF_URL}/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer hf_test_token"
    sent = call["json"]
    assert sent["model"] == HF_MODEL
    # Strict OpenAI payload: llama.cpp/vLLM-specific fields dropped
    assert "repeat_penalty" not in sent
    assert "top_k" not in sent
    assert "chat_template_kwargs" not in sent
    # OpenAI-compatible fields kept
    assert "temperature" in sent
    assert "max_tokens" in sent


def test_call_inference_server_api_hf_router_requires_model(monkeypatch):
    import tools.llm_funcs as llm_funcs

    _capture_post(monkeypatch, llm_funcs, {"choices": []})
    gen_config = llm_funcs.LocalLLMGenerationConfig(stream=False)
    with pytest.raises(ValueError, match="model_name is required"):
        llm_funcs.call_inference_server_api(
            "Extract PII",
            "You are a PII detector",
            gen_config,
            api_url=HF_URL,
            model_name="",
            api_key="hf_test_token",
        )


def test_call_inference_server_api_non_hf_url_unchanged(monkeypatch):
    import tools.llm_funcs as llm_funcs

    payload = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
    }
    calls = _capture_post(monkeypatch, llm_funcs, payload)

    gen_config = llm_funcs.LocalLLMGenerationConfig(stream=False)
    llm_funcs.call_inference_server_api(
        "Extract PII",
        "You are a PII detector",
        gen_config,
        api_url="http://localhost:8080",
        model_name="qwen_3_8_27b",
    )

    call = calls[0]
    assert "Authorization" not in call["headers"]
    sent = call["json"]
    # Existing llama.cpp-style fields still sent to non-HF servers
    assert "repeat_penalty" in sent
    assert "top_k" in sent


def test_call_inference_server_vlm_api_hf_router(monkeypatch):
    pytest.importorskip("PIL")
    from PIL import Image

    import tools.custom_image_analyser_engine as cie

    payload = {
        "choices": [{"message": {"role": "assistant", "content": "hello world"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        "model": HF_MODEL,
    }
    calls = _capture_post(monkeypatch, cie, payload)

    image = Image.new("RGB", (64, 64), color="white")
    text, _in_tok, _out_tok, _w, _h, served_model = cie._call_inference_server_vlm_api(
        image=image,
        prompt="Read the text in this image",
        api_url=HF_URL,
        model_name=HF_MODEL,
        max_new_tokens=100,
        temperature=0.7,
        top_p=0.9,
        top_k=20,
        repetition_penalty=1.1,
        min_p=0.0,
        presence_penalty=1.0,
        seed=42,
        do_sample=True,
        stream=False,
        disable_thinking=True,
        use_llama_swap=False,
        apply_aspect_ratio_padding=False,
        api_key="hf_test_token",
    )

    assert text == "hello world"
    assert served_model == HF_MODEL
    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == f"{HF_URL}/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer hf_test_token"
    sent = call["json"]
    # Model included even though use_llama_swap=False (router requires it)
    assert sent["model"] == HF_MODEL
    # Strict OpenAI payload
    for key in (
        "do_sample",
        "min_p",
        "top_k",
        "repeat_penalty",
        "presence_penalty",
        "chat_template_kwargs",
    ):
        assert key not in sent, key
    assert sent["temperature"] == 0.7
    assert sent["max_tokens"] == 100
    # OpenAI-style image message preserved
    content = sent["messages"][0]["content"]
    assert any(part.get("type") == "image_url" for part in content)


def test_call_inference_server_vlm_api_hf_router_requires_model(monkeypatch):
    pytest.importorskip("PIL")
    from PIL import Image

    import tools.custom_image_analyser_engine as cie

    _capture_post(monkeypatch, cie, {"choices": []})
    image = Image.new("RGB", (64, 64), color="white")
    with pytest.raises(ValueError, match="model_name is required"):
        cie._call_inference_server_vlm_api(
            image=image,
            prompt="Read the text in this image",
            api_url=HF_URL,
            model_name=None,
            stream=False,
            apply_aspect_ratio_padding=False,
            api_key="hf_test_token",
        )
