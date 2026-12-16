"""Bedrock Converse maxTokens clamping and non-retryable validation errors."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.llm_funcs import (  # noqa: E402
    _bedrock_model_max_output_tokens,
    _is_non_retryable_bedrock_error,
    call_aws_bedrock,
)

botocore = pytest.importorskip("botocore")
from botocore.exceptions import ClientError  # noqa: E402


def _validation_error():
    return ClientError(
        {"Error": {"Code": "ValidationException", "Message": "maxTokens too large"}},
        "Converse",
    )


class _FakeBedrock:
    def __init__(self, fail_with=None):
        self.calls = []
        self.fail_with = fail_with

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_with is not None:
            raise self.fail_with
        return {
            "output": {"message": {"content": [{"text": "{}"}]}},
            "usage": {"inputTokens": 1, "outputTokens": 1},
            "ResponseMetadata": {},
        }


def test_nova_max_output_tokens_cap(monkeypatch):
    monkeypatch.delenv("AWS_BEDROCK_NOVA_MAX_OUTPUT_TOKENS", raising=False)
    assert _bedrock_model_max_output_tokens("amazon.nova-pro-v1:0") == 10000
    assert _bedrock_model_max_output_tokens("us.amazon.nova-pro-v1:0") == 10000
    assert _bedrock_model_max_output_tokens("anthropic.claude-sonnet-5") is None
    assert _bedrock_model_max_output_tokens("") is None
    monkeypatch.setenv("AWS_BEDROCK_NOVA_MAX_OUTPUT_TOKENS", "8192")
    assert _bedrock_model_max_output_tokens("amazon.nova-pro-v1:0") == 8192


def test_call_aws_bedrock_clamps_max_tokens_for_nova():
    client = _FakeBedrock()
    call_aws_bedrock(
        prompt="hi",
        system_prompt="sys",
        temperature=0.1,
        max_tokens=16384,
        model_choice="amazon.nova-pro-v1:0",
        bedrock_runtime=client,
    )
    assert client.calls[0]["inferenceConfig"]["maxTokens"] == 10000


def test_call_aws_bedrock_does_not_clamp_claude():
    client = _FakeBedrock()
    call_aws_bedrock(
        prompt="hi",
        system_prompt="sys",
        temperature=0.1,
        max_tokens=16384,
        model_choice="anthropic.claude-sonnet-5",
        bedrock_runtime=client,
    )
    assert client.calls[0]["inferenceConfig"]["maxTokens"] == 16384


def test_validation_exception_is_not_retried(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    client = _FakeBedrock(fail_with=_validation_error())
    with pytest.raises(RuntimeError, match="non-retryable"):
        call_aws_bedrock(
            prompt="hi",
            system_prompt="sys",
            temperature=0.1,
            max_tokens=100,
            model_choice="amazon.nova-pro-v1:0",
            bedrock_runtime=client,
            max_retries=5,
        )
    assert len(client.calls) == 1  # failed fast, no retries


def test_throttling_error_still_retries(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    throttle = ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse"
    )
    client = _FakeBedrock(fail_with=throttle)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        call_aws_bedrock(
            prompt="hi",
            system_prompt="sys",
            temperature=0.1,
            max_tokens=100,
            model_choice="amazon.nova-pro-v1:0",
            bedrock_runtime=client,
            max_retries=3,
        )
    assert len(client.calls) == 3
    assert not _is_non_retryable_bedrock_error(throttle)
    assert _is_non_retryable_bedrock_error(_validation_error())
