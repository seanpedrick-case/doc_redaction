"""Tests for LangGraph workflow-incomplete / auto-continue helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pi_test_support import ensure_agent_redact_paths

ensure_agent_redact_paths()

from redaction_langgraph.workflow_continue import (  # noqa: E402
    CLARIFICATION_NEEDED_MARKER,
    build_identical_error_breaker_prompt,
    build_tool_call_json_retry_prompt,
    build_workflow_continue_prompt,
    clarification_requested,
    consecutive_python_writes_without_run,
    identical_tool_error_streak,
    redaction_workflow_incomplete,
    tool_output_error_signature,
)


def _write_out(written: str) -> str:
    return json.dumps({"written": written, "bytes": 10})


def test_incomplete_false_for_explore_only():
    tools = {"list_workspace_files", "read_workspace_text"}
    outputs = [
        ("list_workspace_files", "[]"),
        ("read_workspace_text", "page text"),
    ]
    assert redaction_workflow_incomplete(tools, outputs) is False


def test_incomplete_pass1_doc_redact_without_apply():
    assert redaction_workflow_incomplete({"doc_redact"}, []) is True
    # review_apply alone is no longer "complete": Pass 2 VLM check must run first
    # (or find_vlm_review_pages must prove there are no VLM-entity pages).
    assert redaction_workflow_incomplete({"doc_redact", "review_apply"}, []) is True


def test_incomplete_false_after_apply_once_pass2_done():
    # vlm_page_review called -> Pass 2 done.
    tools = {"doc_redact", "review_apply", "find_vlm_review_pages", "vlm_page_review"}
    outputs = [
        ("find_vlm_review_pages", json.dumps({"pages_with_vlm_entities": [1, 5]})),
        ("vlm_page_review", json.dumps({"ok": True})),
        ("review_apply", json.dumps({"ok": True})),
    ]
    assert redaction_workflow_incomplete(tools, outputs) is False
    # find_vlm_review_pages reports no VLM pages -> Pass 2 satisfied.
    tools2 = {"doc_redact", "review_apply", "find_vlm_review_pages"}
    outputs2 = [
        ("find_vlm_review_pages", json.dumps({"pages_with_vlm_entities": []})),
        ("review_apply", json.dumps({"ok": True})),
    ]
    assert redaction_workflow_incomplete(tools2, outputs2) is False
    # find_vlm_review_pages reports pages but vlm_page_review never ran -> still incomplete.
    tools3 = {"doc_redact", "review_apply", "find_vlm_review_pages"}
    outputs3 = [
        ("find_vlm_review_pages", json.dumps({"pages_with_vlm_entities": [2, 7]})),
        ("review_apply", json.dumps({"ok": True})),
    ]
    assert redaction_workflow_incomplete(tools3, outputs3) is True
    prompt = build_workflow_continue_prompt(tools3, outputs3)
    assert "find_vlm_review_pages" in prompt and "vlm_page_review" in prompt


def test_incomplete_false_when_clarification_tool_used():
    tools = {"list_workspace_files", "request_clarification"}
    outputs = [
        (
            "request_clarification",
            json.dumps(
                {
                    "awaiting_clarification": True,
                    "marker": CLARIFICATION_NEEDED_MARKER,
                    "question": "All PERSON names, or named parties only?",
                    "options": ["A: all PERSON", "B: named parties only"],
                    "default_if_no_reply": "A",
                }
            ),
        )
    ]
    assert clarification_requested(outputs) is True
    assert redaction_workflow_incomplete(tools, outputs) is False


def test_incomplete_false_when_clarification_after_doc_redact():
    """Auto-continue must not nudge past a policy pause mid Pass 1."""
    tools = {"doc_redact", "request_clarification"}
    outputs = [
        ("doc_redact", json.dumps({"ok": True})),
        (
            "request_clarification",
            json.dumps({"awaiting_clarification": True, "question": "Scope?"}),
        ),
    ]
    assert redaction_workflow_incomplete(tools, outputs) is False


def test_incomplete_false_for_clarification_marker_in_assistant_text():
    tools = {"doc_redact"}
    text = (
        f"{CLARIFICATION_NEEDED_MARKER} Should we redact all names or only "
        "in Financial Assessment sections?\nA) all\nB) section only (default A)"
    )
    assert clarification_requested([], assistant_text=text) is True
    assert redaction_workflow_incomplete(tools, [], assistant_text=text) is False


def test_continue_prompt_escalates_after_script_exploration_streak():
    from redaction_langgraph.workflow_continue import (
        consecutive_script_runs_since_last_milestone,
    )

    outputs = [
        ("doc_redact", '{"ok": true}'),
        ("write_workspace_text", _write_out("inspect.py")),
        ("run_workspace_python_script", '{"returncode": 0}'),
        ("write_workspace_text", _write_out("dump.py")),
        ("run_workspace_python_script", '{"returncode": 0}'),
        ("write_workspace_text", _write_out("dump2.py")),
        ("run_workspace_python_script", '{"returncode": 0}'),
    ]
    tools = {"doc_redact", "write_workspace_text", "run_workspace_python_script"}
    assert consecutive_script_runs_since_last_milestone(outputs) == 3
    assert redaction_workflow_incomplete(tools, outputs) is True
    prompt = build_workflow_continue_prompt(tools, outputs)
    assert "STOP exploring" in prompt
    assert "verify_coverage" in prompt and "review_apply" in prompt
    # Below the threshold the generic nudge is used instead.
    outputs2 = outputs[:5]
    assert consecutive_script_runs_since_last_milestone(outputs2) == 2
    prompt2 = build_workflow_continue_prompt(tools, outputs2)
    assert "STOP exploring" not in prompt2


def test_incomplete_followup_pending_python_script():
    tools = {"list_workspace_files", "read_workspace_text", "write_workspace_text"}
    outputs = [
        ("list_workspace_files", "[]"),
        ("read_workspace_text", "ocr"),
        ("write_workspace_text", _write_out("redact/doc/output_redact/extract.py")),
    ]
    assert redaction_workflow_incomplete(tools, outputs) is True
    prompt = build_workflow_continue_prompt(tools, outputs)
    assert "extract.py" in prompt
    assert "run_workspace_python_script" in prompt


def test_incomplete_false_after_script_run_and_apply():
    tools = {
        "write_workspace_text",
        "run_workspace_python_script",
        "review_apply",
        "find_vlm_review_pages",
    }
    outputs = [
        ("write_workspace_text", _write_out("fix_policy.py")),
        ("run_workspace_python_script", '{"ok": true}'),
        ("find_vlm_review_pages", '{"pages_with_vlm_entities": []}'),
        ("review_apply", '{"ok": true}'),
    ]
    assert redaction_workflow_incomplete(tools, outputs) is False


def test_incomplete_after_script_run_without_apply():
    tools = {"write_workspace_text", "run_workspace_python_script"}
    outputs = [
        ("write_workspace_text", _write_out("fix_policy.py")),
        ("run_workspace_python_script", '{"ok": true}'),
    ]
    assert redaction_workflow_incomplete(tools, outputs) is True


def test_incomplete_after_review_csv_write_without_apply():
    tools = {"write_workspace_text"}
    outputs = [
        (
            "write_workspace_text",
            _write_out("redact/doc/output_redact/doc_review_file.csv"),
        )
    ]
    assert redaction_workflow_incomplete(tools, outputs) is True


def test_langgraph_trace_config_includes_session_metadata():
    from app_evals.arize_monitoring import arize_session_id, langgraph_trace_config

    assert arize_session_id(None) is None
    assert arize_session_id("  ") is None
    assert arize_session_id("abc123") == "abc123"

    bare = langgraph_trace_config(None, recursion_limit=50)
    assert bare == {"recursion_limit": 50}

    cfg = langgraph_trace_config("sess-1", recursion_limit=25)
    assert cfg["recursion_limit"] == 25
    assert cfg["metadata"]["session_id"] == "sess-1"
    assert cfg["metadata"]["thread_id"] == "sess-1"
    assert cfg["configurable"]["thread_id"] == "sess-1"


def test_incomplete_false_for_plain_text_write():
    tools = {"write_workspace_text"}
    outputs = [("write_workspace_text", _write_out("notes.txt"))]
    assert redaction_workflow_incomplete(tools, outputs) is False


def test_continue_prompt_generic_when_no_pending_script():
    tools = {"run_workspace_python_script"}
    outputs = [("run_workspace_python_script", '{"ok": true}')]
    prompt = build_workflow_continue_prompt(tools, outputs)
    assert "review_apply" in prompt
    assert "NOT complete" in prompt
    assert "compact" in prompt.lower() or "hard-coded" in prompt.lower()


def test_tool_call_json_retry_prompt_asks_for_compact_script():
    prompt = build_tool_call_json_retry_prompt()
    assert "JSON" in prompt
    assert "write_workspace_text" in prompt
    assert "run_workspace_python_script" in prompt
    assert "compact" in prompt.lower() or "SHORT" in prompt


def test_identical_tool_error_streak_detects_repeat():
    err = json.dumps({"error": "pdf_relative_path must be a plain string"})
    outputs = [
        ("doc_redact", err),
        ("doc_redact", err),
    ]
    streak = identical_tool_error_streak(outputs, min_streak=2)
    assert streak == ("doc_redact", tool_output_error_signature(err))


def test_identical_tool_error_streak_ignores_success():
    outputs = [
        ("doc_redact", json.dumps({"error": "bad"})),
        ("doc_redact", json.dumps({"ok": True})),
    ]
    assert identical_tool_error_streak(outputs, min_streak=2) is None


def test_continue_prompt_uses_error_breaker_on_streak():
    err = json.dumps({"error": "Tool relative_path is empty."})
    outputs = [
        ("write_workspace_text", err),
        ("write_workspace_text", err),
    ]
    prompt = build_workflow_continue_prompt({"write_workspace_text"}, outputs)
    assert "STOP" in prompt
    assert "flat" in prompt.lower() or "nested" in prompt.lower()
    assert "write_workspace_text" in prompt


def test_build_identical_error_breaker_prompt_includes_error():
    err = json.dumps({"error": "nested object not allowed"})
    prompt = build_identical_error_breaker_prompt(
        "doc_redact",
        [("doc_redact", err)],
    )
    assert "doc_redact" in prompt
    assert "nested object not allowed" in prompt


def test_consecutive_python_writes_without_run():
    outputs = [
        ("write_workspace_text", _write_out("a.py")),
        ("write_workspace_text", _write_out("a.py")),
        ("write_workspace_text", _write_out("a.py")),
    ]
    path, count = consecutive_python_writes_without_run(outputs)
    assert path == "a.py"
    assert count == 3


def test_continue_prompt_write_storm_nudge():
    outputs = [
        ("write_workspace_text", _write_out("fix_policy.py")),
        ("write_workspace_text", _write_out("fix_policy.py")),
    ]
    prompt = build_workflow_continue_prompt({"write_workspace_text"}, outputs)
    assert "run_workspace_python_script" in prompt
    assert "fix_policy.py" in prompt


@pytest.mark.parametrize(
    "text",
    [
        "Error code: 500 - {'error': {'code': 500, 'message': 'Failed to parse tool call arguments as JSON: [json.exception.parse_error.101] parse error at line 1, column 6673: syntax error while parsing value - invalid string: missing closing quote', 'type': 'server_error'}}",
        "failed to parse tool call arguments as json",
        "json.exception.parse_error.101",
        "invalid string: missing closing quote",
    ],
)
def test_is_tool_call_json_parse_error(text):
    from redaction_langgraph.llm_errors import is_tool_call_json_parse_error

    assert is_tool_call_json_parse_error(RuntimeError(text)) is True


def test_is_tool_call_json_parse_error_negative():
    from redaction_langgraph.llm_errors import is_tool_call_json_parse_error

    assert is_tool_call_json_parse_error(RuntimeError("connection refused")) is False
    assert (
        is_tool_call_json_parse_error(RuntimeError("context_length_exceeded")) is False
    )


@pytest.mark.parametrize(
    "text",
    [
        "Error code: 500 - The model produced output that does not match the expected peg-native format",
        "Error code: 500 - {'error': {'code': 500, 'message': 'The model produced output that does not match the expected peg-native format', 'type': 'server_error'}}",
        "common_chat_peg_parse: unparsed peg-native output: <tool_call>…",
        "Failed to parse input at pos 41: <tool_call>",
    ],
)
def test_is_peg_native_parse_error(text):
    from redaction_langgraph.llm_errors import is_peg_native_parse_error

    assert is_peg_native_parse_error(RuntimeError(text)) is True


def test_is_peg_native_parse_error_negative():
    from redaction_langgraph.llm_errors import (
        is_peg_native_parse_error,
        is_tool_call_json_parse_error,
    )

    assert is_peg_native_parse_error(RuntimeError("connection refused")) is False
    assert is_peg_native_parse_error(RuntimeError("context_length_exceeded")) is False
    # JSON-arg parse failures are a different class and must not cross-match
    json_err = RuntimeError(
        "Failed to parse tool call arguments as JSON: invalid string: missing closing quote"
    )
    assert is_peg_native_parse_error(json_err) is False
    peg_err = RuntimeError(
        "The model produced output that does not match the expected peg-native format"
    )
    assert is_tool_call_json_parse_error(peg_err) is False


def test_peg_native_retry_prompt_single_call_nudge():
    from redaction_langgraph.workflow_continue import build_peg_native_retry_prompt

    prompt = build_peg_native_retry_prompt()
    assert "ONE tool call" in prompt
    assert "peg-native" in prompt.lower()


def test_runtime_wires_peg_native_retry():
    # Read the source directly: importing runtime.py needs langchain_core, which
    # the lightweight CI env does not install.
    runtime_py = (
        Path(__file__).resolve().parents[1]
        / "agent-redact"
        / "redaction_langgraph"
        / "runtime.py"
    ).read_text(encoding="utf-8")
    assert "is_peg_native_parse_error" in runtime_py
    assert "build_peg_native_retry_prompt" in runtime_py
    assert "peg_native_retried" in runtime_py


def test_agentcore_invoke_wires_peg_native_retry():
    invoke_py = (
        Path(__file__).resolve().parents[1]
        / "agent-redact"
        / "agentcore"
        / "invoke_agent.py"
    ).read_text(encoding="utf-8")
    assert "is_peg_native_parse_error" in invoke_py
    assert "build_peg_native_retry_prompt" in invoke_py


def test_tool_call_json_retry_prompt_bans_absolute_paths():
    from redaction_langgraph.workflow_continue import build_tool_call_json_retry_prompt

    prompt = build_tool_call_json_retry_prompt()
    assert r"C:\Users" in prompt or "backslash" in prompt.lower()
    assert "forward slashes" in prompt


def test_system_prompt_bans_absolute_windows_paths():
    # Read the source directly: importing graph.py needs langchain_core, which
    # the lightweight CI env does not install.
    graph_py = (
        Path(__file__).resolve().parents[1]
        / "agent-redact"
        / "redaction_langgraph"
        / "graph.py"
    )
    src = graph_py.read_text(encoding="utf-8")
    assert "never absolute host paths" in src
