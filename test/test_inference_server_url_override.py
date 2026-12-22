"""Tests for tools.config.apply_inference_server_api_url_override."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import tools.config as config  # noqa: E402


@pytest.fixture
def preserve_url_state():
    """Snapshot every loaded module's INFERENCE_SERVER_API_URL and restore after."""
    saved_modules = {
        name: module.INFERENCE_SERVER_API_URL
        for name, module in list(sys.modules.items())
        if module is not None and hasattr(module, "INFERENCE_SERVER_API_URL")
    }
    saved_env = os.environ.get("INFERENCE_SERVER_API_URL")
    yield
    for name, value in saved_modules.items():
        module = sys.modules.get(name)
        if module is not None:
            try:
                setattr(module, "INFERENCE_SERVER_API_URL", value)
            except Exception:
                pass
    if saved_env is None:
        os.environ.pop("INFERENCE_SERVER_API_URL", None)
    else:
        os.environ["INFERENCE_SERVER_API_URL"] = saved_env


def test_override_rebinds_config_and_consumer_modules(preserve_url_state):
    tools_dir = Path(config.__file__).resolve().parent
    fake = types.ModuleType("fake_consumer_for_test")
    fake.__file__ = str(tools_dir / "fake_consumer_for_test.py")
    fake.INFERENCE_SERVER_API_URL = "http://localhost:8080"
    sys.modules["fake_consumer_for_test"] = fake
    try:
        config.apply_inference_server_api_url_override("http://localhost:8008")
        assert config.INFERENCE_SERVER_API_URL == "http://localhost:8008"
        assert fake.INFERENCE_SERVER_API_URL == "http://localhost:8008"
        assert os.environ["INFERENCE_SERVER_API_URL"] == "http://localhost:8008"
    finally:
        sys.modules.pop("fake_consumer_for_test", None)


def test_override_ignores_modules_outside_tools(preserve_url_state):
    fake = types.ModuleType("unrelated_module_for_test")
    fake.__file__ = str(Path(__file__).resolve())  # test dir, not tools/
    fake.INFERENCE_SERVER_API_URL = "http://localhost:8080"
    sys.modules["unrelated_module_for_test"] = fake
    try:
        config.apply_inference_server_api_url_override("http://localhost:8008")
        assert fake.INFERENCE_SERVER_API_URL == "http://localhost:8080"
    finally:
        sys.modules.pop("unrelated_module_for_test", None)


def test_override_empty_url_is_noop(preserve_url_state):
    before = config.INFERENCE_SERVER_API_URL
    config.apply_inference_server_api_url_override("")
    config.apply_inference_server_api_url_override("   ")
    assert config.INFERENCE_SERVER_API_URL == before


def test_override_strips_whitespace(preserve_url_state):
    config.apply_inference_server_api_url_override("  http://localhost:8008  ")
    assert config.INFERENCE_SERVER_API_URL == "http://localhost:8008"


@pytest.fixture
def preserve_pii_model_state():
    """Snapshot every loaded module's INFERENCE_SERVER_LLM_PII_MODEL_CHOICE."""
    saved_modules = {
        name: module.INFERENCE_SERVER_LLM_PII_MODEL_CHOICE
        for name, module in list(sys.modules.items())
        if module is not None
        and hasattr(module, "INFERENCE_SERVER_LLM_PII_MODEL_CHOICE")
    }
    saved_env = os.environ.get("INFERENCE_SERVER_LLM_PII_MODEL_CHOICE")
    yield
    for name, value in saved_modules.items():
        module = sys.modules.get(name)
        if module is not None:
            try:
                setattr(module, "INFERENCE_SERVER_LLM_PII_MODEL_CHOICE", value)
            except Exception:
                pass
    if saved_env is None:
        os.environ.pop("INFERENCE_SERVER_LLM_PII_MODEL_CHOICE", None)
    else:
        os.environ["INFERENCE_SERVER_LLM_PII_MODEL_CHOICE"] = saved_env


def test_pii_model_override_rebinds_config_and_consumer_modules(
    preserve_pii_model_state,
):
    tools_dir = Path(config.__file__).resolve().parent
    fake = types.ModuleType("fake_pii_model_consumer_for_test")
    fake.__file__ = str(tools_dir / "fake_pii_model_consumer_for_test.py")
    fake.INFERENCE_SERVER_LLM_PII_MODEL_CHOICE = "old-model"
    sys.modules["fake_pii_model_consumer_for_test"] = fake
    try:
        config.apply_inference_server_pii_model_override(
            "unsloth/Muse-Glimmer-1.5-30B-GGUF"
        )
        assert (
            config.INFERENCE_SERVER_LLM_PII_MODEL_CHOICE
            == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
        )
        assert (
            fake.INFERENCE_SERVER_LLM_PII_MODEL_CHOICE
            == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
        )
        assert (
            os.environ["INFERENCE_SERVER_LLM_PII_MODEL_CHOICE"]
            == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
        )
    finally:
        sys.modules.pop("fake_pii_model_consumer_for_test", None)


def test_pii_model_override_empty_is_noop(preserve_pii_model_state):
    before = config.INFERENCE_SERVER_LLM_PII_MODEL_CHOICE
    config.apply_inference_server_pii_model_override("")
    config.apply_inference_server_pii_model_override("   ")
    assert config.INFERENCE_SERVER_LLM_PII_MODEL_CHOICE == before
