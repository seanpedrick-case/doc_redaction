"""Tests for no-thinking generation kwargs on local DeepEval judges."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_EVAL = Path(__file__).resolve().parents[1] / "agent-redact" / "eval"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

import pytest  # noqa: E402
from deepeval_metrics import (  # noqa: E402
    _deepeval_judge_model,
    _local_judge_generation_kwargs,
)


def _skip_without_deepeval_models():
    """Judge-construction tests need deepeval's model classes (not in the
    lightweight CI env, where ``_deepeval_judge_model`` returns None)."""
    pytest.importorskip("deepeval")
    models = pytest.importorskip("deepeval.models")
    if not hasattr(models, "OpenAIModel"):
        pytest.skip(
            "deepeval.models.OpenAIModel not available in this deepeval version"
        )


_ENV_KEYS = (
    "USE_BEDROCK_JUDGE",
    "DEEPEVAL_USE_BEDROCK",
    "USE_DEEPEVAL_OPENAI_MODEL",
    "USE_LOCAL_MODEL",
    "AGENT_DEFAULT_PROVIDER",
    "DEEPEVAL_OPENAI_BASE_URL",
    "DEEPEVAL_OPENAI_API_KEY",
    "DEEPEVAL_OPENAI_MODEL_NAME",
    "LOCAL_MODEL_BASE_URL",
    "LOCAL_MODEL_NAME",
    "DEEPEVAL_LOCAL_GENERATION_KWARGS",
    "DEEPEVAL_LOCAL_DISABLE_THINKING",
    # Legacy pre-rename names must also be cleared so tests are hermetic.
    "USE_OPENAI_MODEL",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL_NAME",
)


def _clear_env(monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_default_disables_thinking_via_extra_body(monkeypatch):
    _clear_env(monkeypatch)
    assert _local_judge_generation_kwargs() == {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
    }


def test_thinking_opt_out(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("DEEPEVAL_LOCAL_DISABLE_THINKING", "0")
    assert _local_judge_generation_kwargs() == {}


def test_json_override_wrapped_in_extra_body(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv(
        "DEEPEVAL_LOCAL_GENERATION_KWARGS",
        json.dumps(
            {"max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": False}}
        ),
    )
    kwargs = _local_judge_generation_kwargs()
    assert kwargs == {
        "extra_body": {
            "max_tokens": 2048,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    }


def test_invalid_json_override_yields_empty(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("DEEPEVAL_LOCAL_GENERATION_KWARGS", "{not json")
    assert _local_judge_generation_kwargs() == {}


def test_kwargs_are_accepted_by_openai_sdk_create(monkeypatch):
    """The generation kwargs must be valid ``chat.completions.create`` parameters."""
    _clear_env(monkeypatch)
    import inspect

    from openai.resources.chat.completions import Completions

    sig = inspect.signature(Completions.create)
    for key in _local_judge_generation_kwargs():
        assert key in sig.parameters, f"create() rejects {key!r}"


def test_openai_compatible_judge_carries_kwargs(monkeypatch):
    _skip_without_deepeval_models()
    _clear_env(monkeypatch)
    monkeypatch.setenv("USE_DEEPEVAL_OPENAI_MODEL", "1")
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://localhost:8006/v1")
    monkeypatch.setenv("DEEPEVAL_OPENAI_API_KEY", "local")
    monkeypatch.setenv("DEEPEVAL_OPENAI_MODEL_NAME", "some-local-model")
    judge = _deepeval_judge_model()
    assert judge is not None
    assert judge.generation_kwargs.get("extra_body") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_local_model_judge_carries_kwargs(monkeypatch):
    _skip_without_deepeval_models()
    _clear_env(monkeypatch)
    monkeypatch.setenv("USE_LOCAL_MODEL", "1")
    monkeypatch.setenv("LOCAL_MODEL_BASE_URL", "http://localhost:8006/v1")
    monkeypatch.setenv("LOCAL_MODEL_NAME", "some-local-model")
    judge = _deepeval_judge_model()
    assert judge is not None
    assert judge.generation_kwargs.get("extra_body") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_local_judge_ignores_proxy_env_by_default(monkeypatch):
    _skip_without_deepeval_models()
    _clear_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")  # dead proxy
    monkeypatch.setenv("USE_DEEPEVAL_OPENAI_MODEL", "1")
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("DEEPEVAL_OPENAI_API_KEY", "local")
    monkeypatch.setenv("DEEPEVAL_OPENAI_MODEL_NAME", "some-local-model")
    judge = _deepeval_judge_model()
    assert judge is not None
    assert judge.load_model(async_mode=False)._client.trust_env is False
    assert judge.load_model(async_mode=True)._client.trust_env is False


def test_local_judge_trust_env_opt_in(monkeypatch):
    _skip_without_deepeval_models()
    _clear_env(monkeypatch)
    monkeypatch.setenv("DEEPEVAL_LOCAL_TRUST_ENV", "1")
    monkeypatch.setenv("USE_DEEPEVAL_OPENAI_MODEL", "1")
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("DEEPEVAL_OPENAI_API_KEY", "local")
    monkeypatch.setenv("DEEPEVAL_OPENAI_MODEL_NAME", "some-local-model")
    judge = _deepeval_judge_model()
    assert judge.load_model(async_mode=False)._client.trust_env is True
    assert judge.load_model(async_mode=True)._client.trust_env is True


def test_judge_none_gracefully_when_deepeval_models_missing(monkeypatch):
    """Without deepeval.models (lightweight CI), the judge is None, not an error."""
    import sys

    _clear_env(monkeypatch)
    monkeypatch.setenv("USE_DEEPEVAL_OPENAI_MODEL", "1")
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("DEEPEVAL_OPENAI_API_KEY", "local")
    monkeypatch.setenv("DEEPEVAL_OPENAI_MODEL_NAME", "some-local-model")
    monkeypatch.setitem(sys.modules, "deepeval.models", None)
    assert _deepeval_judge_model() is None


def test_task_completion_actual_output_placeholder_when_empty():
    from post_run_eval import _task_completion_actual_output

    out = _task_completion_actual_output("")
    assert out and "no final assistant message" in out
    assert _task_completion_actual_output("   ") == out
    assert _task_completion_actual_output("real output") == "real output"
    assert len(_task_completion_actual_output("x" * 20000)) == 12000


def test_legacy_openai_env_names_still_work(monkeypatch):
    """Pre-rename env names are honored as fallbacks by the judge resolver."""
    _skip_without_deepeval_models()
    _clear_env(monkeypatch)
    monkeypatch.setenv("USE_OPENAI_MODEL", "1")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "local")
    monkeypatch.setenv("OPENAI_MODEL_NAME", "legacy-model")
    judge = _deepeval_judge_model()
    assert judge is not None
    assert judge.base_url == "http://localhost:8001/v1"
    assert judge.name == "legacy-model"


def test_new_env_names_win_over_legacy(monkeypatch):
    _skip_without_deepeval_models()
    _clear_env(monkeypatch)
    monkeypatch.setenv("USE_DEEPEVAL_OPENAI_MODEL", "1")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://legacy:1/v1")
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("OPENAI_MODEL_NAME", "legacy-model")
    monkeypatch.setenv("DEEPEVAL_OPENAI_MODEL_NAME", "new-model")
    monkeypatch.setenv("DEEPEVAL_OPENAI_API_KEY", "local")
    judge = _deepeval_judge_model()
    assert judge is not None
    assert judge.base_url == "http://localhost:8001/v1"
    assert judge.name == "new-model"


def test_tool_correctness_no_tool_calls_scores_zero_not_error(tmp_path):
    """An agent turn with zero tool calls must score 0 (deterministic fallback),
    not raise DeepEval's 'tools_called cannot be None'."""
    pytest.importorskip("deepeval")
    from post_run_eval import _score_deepeval_metric

    gold = (
        Path(__file__).resolve().parents[1]
        / "agent-redact"
        / "eval"
        / "gold"
        / "example_smoke"
    )
    row = _score_deepeval_metric(
        name="tool_correctness",
        gold_case_dir=gold,
        run_dir=tmp_path,
        task="redact",
        tool_args={"tool_calls": []},
        assistant_output="",
        include_policy=False,
        include_tool=True,
        include_task=False,
    )
    assert row["pass"] is False
    assert "No tool calls recorded" in row["reason"]
