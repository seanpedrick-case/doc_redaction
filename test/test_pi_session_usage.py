"""Tests for Pi session token usage aggregation."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from pi_test_support import ensure_agent_redact_paths

ensure_agent_redact_paths()

from pi_session_usage import (  # noqa: E402
    TokenUsageTotals,
    estimate_usage_from_jsonl,
    sum_usage_from_jsonl,
    sum_usage_from_messages,
    totals_from_stats_payload,
    totals_from_usage_dict,
    usage_for_completed_turn,
    usage_from_jsonl,
)


def test_totals_from_usage_dict_sums_cache_into_input_column():
    usage = totals_from_usage_dict(
        {
            "input": 100,
            "output": 40,
            "cacheRead": 500,
            "cacheWrite": 10,
        }
    )
    assert usage.llm_input_tokens == 610
    assert usage.llm_output_tokens == 40


def test_sum_usage_from_messages_since_last_user():
    messages = [
        {"role": "user", "content": "first"},
        {
            "role": "assistant",
            "usage": {"input": 10, "output": 5, "cacheRead": 0, "cacheWrite": 0},
        },
        {"role": "user", "content": "second"},
        {
            "role": "assistant",
            "usage": {"input": 20, "output": 8, "cacheRead": 1, "cacheWrite": 0},
        },
    ]
    turn = sum_usage_from_messages(messages, since_last_user=True)
    assert turn.llm_input_tokens == 21
    assert turn.llm_output_tokens == 8


def test_sum_usage_from_jsonl(tmp_path):
    log = tmp_path / "session.jsonl"
    log.write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "id": "s1"}),
                json.dumps(
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "usage": {"input": 3, "output": 2},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    totals = sum_usage_from_jsonl(log)
    assert totals.llm_input_tokens == 3
    assert totals.llm_output_tokens == 2


def test_usage_for_completed_turn_prefers_stats_delta():
    client = MagicMock()
    client.running = True
    client.get_session_stats.side_effect = [
        {"tokens": {"input": 100, "output": 10, "cacheRead": 0, "cacheWrite": 0}},
        {"tokens": {"input": 250, "output": 55, "cacheRead": 0, "cacheWrite": 0}},
    ]
    client.get_messages.return_value = []

    baseline = totals_from_stats_payload(client.get_session_stats())
    usage = usage_for_completed_turn(client, baseline)
    assert usage.llm_input_tokens == 150
    assert usage.llm_output_tokens == 45


def test_totals_from_stats_payload_empty():
    assert totals_from_stats_payload(None) == TokenUsageTotals()


def _write_session(path, entries):
    path.write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n",
        encoding="utf-8",
    )


def _msg(role, content, usage=None):
    message = {"role": role, "content": [{"type": "text", "text": content}]}
    if usage is not None:
        message["usage"] = usage
    return {"type": "message", "message": message}


def test_estimate_usage_from_jsonl_cumulative_input_and_compaction(tmp_path):
    log = tmp_path / "session.jsonl"
    _write_session(
        log,
        [
            {"type": "session", "id": "s1"},
            _msg("user", "aaaa"),
            _msg("assistant", "bb"),
            _msg("toolResult", "cccccc"),
            _msg("assistant", "dddd"),
            {"type": "compaction", "summary": "xx"},
            _msg("assistant", "e"),
        ],
    )
    # len-based counter: 1 token per character
    totals = estimate_usage_from_jsonl(log, count_tokens=len)
    # assistant 1: input = user(4); assistant 2: input = 4 + 2 + 6 = 12;
    # after compaction context resets to summary(2): assistant 3: input = 2
    assert totals.input == 4 + 12 + 2
    assert totals.output == 2 + 4 + 1


def test_usage_from_jsonl_prefers_real_usage(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_SESSION_ESTIMATE_TOKENS", "1")
    log = tmp_path / "session.jsonl"
    _write_session(
        log,
        [
            _msg("user", "aaaa"),
            _msg("assistant", "bb", usage={"input": 50, "output": 7}),
        ],
    )
    totals = usage_from_jsonl(log)
    assert totals.input == 50
    assert totals.output == 7


def test_usage_from_jsonl_estimates_when_usage_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_SESSION_ESTIMATE_TOKENS", "1")
    monkeypatch.delenv("AGENT_LLAMA_BASE_URL", raising=False)
    monkeypatch.setenv("PI_SESSION_CHARS_PER_TOKEN", "1")
    log = tmp_path / "session.jsonl"
    _write_session(
        log,
        [
            _msg("user", "aaaa"),
            _msg("assistant", "bb", usage={"input": 0, "output": 0}),
        ],
    )
    totals = usage_from_jsonl(log)
    assert totals.input == 4
    assert totals.output == 2


def test_usage_from_jsonl_estimate_disabled_returns_zeros(tmp_path, monkeypatch):
    monkeypatch.setenv("PI_SESSION_ESTIMATE_TOKENS", "0")
    log = tmp_path / "session.jsonl"
    _write_session(log, [_msg("assistant", "bb", usage={"input": 0, "output": 0})])
    assert usage_from_jsonl(log) == TokenUsageTotals()
