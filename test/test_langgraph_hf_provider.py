"""Tests for the Hugging Face router branch of the LangGraph orchestrator."""

from __future__ import annotations

import os
import sys
import types

import pytest
from pi_test_support import ensure_agent_redact_paths

ensure_agent_redact_paths()

pytest.importorskip("langgraph")
pytest.importorskip("langchain_openai")


def _fake_chat_openai(monkeypatch, captured: dict) -> None:
    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_module = types.ModuleType("langchain_openai")
    fake_module.ChatOpenAI = FakeChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)


def test_build_llm_huggingface_provider(monkeypatch):
    import redaction_langgraph.graph as graph

    captured: dict = {}
    _fake_chat_openai(monkeypatch, captured)

    monkeypatch.setenv("AGENT_DEFAULT_PROVIDER", "huggingface")
    monkeypatch.setenv("AGENT_HF_MODEL_ID", "meta-models/Muse-Glimmer-1.5-30B")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.delenv("AGENT_HF_BASE_URL", raising=False)
    monkeypatch.delenv("AGENT_DEFAULT_MODEL", raising=False)

    graph._build_llm()

    assert captured["base_url"] == "https://router.huggingface.co/v1"
    assert captured["api_key"] == "hf_test_token"
    assert captured["model"] == "meta-models/Muse-Glimmer-1.5-30B"


def test_build_llm_huggingface_base_url_appends_v1(monkeypatch):
    import redaction_langgraph.graph as graph

    captured: dict = {}
    _fake_chat_openai(monkeypatch, captured)

    monkeypatch.setenv("AGENT_DEFAULT_PROVIDER", "huggingface")
    monkeypatch.setenv("AGENT_HF_BASE_URL", "https://router.huggingface.co")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")

    graph._build_llm()

    assert captured["base_url"] == "https://router.huggingface.co/v1"


def test_langgraph_runtime_set_model_hf_sets_env(monkeypatch):
    from redaction_langgraph.runtime import LangGraphAgentRuntime

    monkeypatch.delenv("AGENT_HF_MODEL_ID", raising=False)
    runtime = LangGraphAgentRuntime()
    monkeypatch.setattr(runtime, "start", lambda: None)

    result = runtime.set_model("huggingface", "org/custom-hf-model")

    assert result == {"provider": "huggingface", "model": "org/custom-hf-model"}
    assert os.environ["AGENT_DEFAULT_PROVIDER"] == "huggingface"
    assert os.environ["AGENT_HF_MODEL_ID"] == "org/custom-hf-model"
