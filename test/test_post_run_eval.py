"""Tests for Gradio post-run eval summaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))
if str(_REPO / "agent-redact" / "shared") not in sys.path:
    sys.path.insert(0, str(_REPO / "agent-redact" / "shared"))

from post_run_eval import (
    _merge_run_manifest_stack,
    score_post_run_metrics,
    write_session_post_run_eval,
)  # noqa: E402
from run_agent_regression import effective_hybrid_ocr_env, run_regression  # noqa: E402

_GOLD = _EVAL / "gold" / "example_smoke"


def test_write_session_post_run_eval_disabled(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENT_EVAL_DEEPEVAL_TRACING", raising=False)
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(tmp_path))
    path = write_session_post_run_eval(
        session_hash="testsession",
        tool_events=[],
        task_instructions="test",
        assistant_output="done",
    )
    assert path is None


def test_score_post_run_metrics_policy_smoke(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_EVAL_GOLD", str(_GOLD))
    summary, run_dir = run_regression(
        gold_case_dir=_GOLD,
        gates_only=True,
        orchestrator="langgraph",
    )
    assert summary.exit_code == 0
    tool_args_path = _GOLD / "tool_args.json"
    tool_args = (
        json.loads(tool_args_path.read_text(encoding="utf-8"))
        if tool_args_path.is_file()
        else {"tool_calls": []}
    )
    metrics = score_post_run_metrics(
        run_dir=run_dir,
        gold_case_dir=_GOLD,
        task_instructions="smoke",
        tool_args=tool_args,
        assistant_output="ok",
    )
    policy = next(m for m in metrics if m["name"] == "policy_strict")
    assert policy.get("skipped") is not True
    assert policy.get("pass") is True


def test_score_post_run_metrics_three_names(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_EVAL_GOLD", str(_GOLD))
    summary, run_dir = run_regression(
        gold_case_dir=_GOLD,
        gates_only=True,
        orchestrator="langgraph",
    )
    assert summary.exit_code == 0
    metrics = score_post_run_metrics(
        run_dir=run_dir,
        gold_case_dir=_GOLD,
        task_instructions="smoke task",
        tool_args={"tool_calls": []},
        assistant_output="finished",
    )
    assert {m["name"] for m in metrics} == {
        "policy_strict",
        "tool_correctness",
        "task_completion",
    }


def test_deepeval_judge_error_marks_metric_skipped_not_failed(monkeypatch, tmp_path):
    """A judge exception (e.g. connection refused) must not be recorded as a
    scored pass=False/0.0 — it is skipped so the metric's __n excludes the run."""
    pytest.importorskip("deepeval")
    import deepeval_metrics
    from post_run_eval import _score_deepeval_metric

    class Boom:
        score = 0.0
        reason = ""

        def measure(self, tc):
            raise ConnectionError("refused")

        def is_successful(self):
            return False

    from deepeval.test_case import ToolCall

    monkeypatch.setattr(
        deepeval_metrics, "build_regression_deepeval_metrics", lambda *a, **k: [Boom()]
    )
    monkeypatch.setattr(
        deepeval_metrics,
        "expected_tool_calls",
        lambda *a, **k: [ToolCall(name="doc_redact")],
    )
    row = _score_deepeval_metric(
        name="task_completion",
        gold_case_dir=tmp_path,
        run_dir=tmp_path,
        task="t",
        tool_args={"tool_calls": [{"tool": "doc_redact"}]},
        assistant_output="done",
        include_policy=False,
        include_tool=False,
        include_task=True,
    )
    assert row["skipped"] is True
    assert row["pass"] is None
    assert row["score"] is None
    assert "judge error" in row["reason"].lower()


def test_deepeval_judge_timeout_marks_metric_skipped_not_hanging(monkeypatch, tmp_path):
    """A hung judge call (unreachable server) must hit DEEPEVAL_JUDGE_TIMEOUT_S
    and return a skipped metric instead of blocking until process exit, so
    eval_summary.json is still written."""
    pytest.importorskip("deepeval")
    import time as _time

    import deepeval_metrics
    from post_run_eval import _score_deepeval_metric

    class Hangs:
        score = 0.0
        reason = ""

        def measure(self, tc):
            _time.sleep(30)

        def is_successful(self):
            return False

    from deepeval.test_case import ToolCall

    monkeypatch.setattr(
        deepeval_metrics, "build_regression_deepeval_metrics", lambda *a, **k: [Hangs()]
    )
    monkeypatch.setattr(
        deepeval_metrics,
        "expected_tool_calls",
        lambda *a, **k: [ToolCall(name="doc_redact")],
    )
    monkeypatch.setenv("DEEPEVAL_JUDGE_TIMEOUT_S", "0.5")
    row = _score_deepeval_metric(
        name="task_completion",
        gold_case_dir=tmp_path,
        run_dir=tmp_path,
        task="t",
        tool_args={"tool_calls": [{"tool": "doc_redact"}]},
        assistant_output="done",
        include_policy=False,
        include_tool=False,
        include_task=True,
    )
    assert row["skipped"] is True
    assert row["pass"] is None
    assert row["score"] is None
    assert "timeout" in row["reason"].lower()


def test_tool_correctness_no_tool_calls_is_scored_failure_not_skipped(
    monkeypatch, tmp_path
):
    """No tool calls recorded IS a real scored failure (pass=False, skipped=False)."""
    import deepeval_metrics
    from post_run_eval import _score_deepeval_metric

    monkeypatch.setattr(
        deepeval_metrics, "build_regression_deepeval_metrics", lambda *a, **k: []
    )
    monkeypatch.setattr(
        deepeval_metrics, "expected_tool_calls", lambda *a, **k: ["doc_redact"]
    )
    row = _score_deepeval_metric(
        name="tool_correctness",
        gold_case_dir=_GOLD,
        run_dir=tmp_path,
        task="t",
        tool_args={"tool_calls": []},
        assistant_output="done",
        include_policy=False,
        include_tool=True,
        include_task=False,
    )
    assert row["skipped"] is False
    assert row["pass"] is False
    assert "No tool calls recorded" in row["reason"]


def test_agent_turn_produced_nothing():
    from post_run_eval import agent_turn_produced_nothing

    assert agent_turn_produced_nothing({"tool_calls": []}, "") is True
    assert agent_turn_produced_nothing({"tool_calls": []}, "   ") is True
    assert agent_turn_produced_nothing(None, None) is True
    assert agent_turn_produced_nothing({}, "") is True
    assert agent_turn_produced_nothing({"tool_calls": []}, "done") is False
    assert (
        agent_turn_produced_nothing({"tool_calls": [{"name": "doc_redact"}]}, "")
        is False
    )


def test_write_session_post_run_eval_empty_turn_is_incomplete(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv(
        "AGENT_EVAL_RUN_SUMMARY_CSV_PATH", str(tmp_path / "eval_run_summary.csv")
    )
    path = write_session_post_run_eval(
        session_hash="emptyturn",
        tool_events=[],
        task_instructions="redact",
        assistant_output="",
        workspace_root=tmp_path,
        gold_case_dir=None,
        force=True,
    )
    assert path is not None and path.is_file()
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["workflow_incomplete"] is True


def test_write_session_post_run_eval_text_output_is_complete(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv(
        "AGENT_EVAL_RUN_SUMMARY_CSV_PATH", str(tmp_path / "eval_run_summary.csv")
    )
    path = write_session_post_run_eval(
        session_hash="textonly",
        tool_events=[],
        task_instructions="redact",
        assistant_output="I could not process this document.",
        workspace_root=tmp_path,
        gold_case_dir=None,
        force=True,
    )
    assert path is not None and path.is_file()
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["workflow_incomplete"] is False


def test_merge_run_manifest_stack_stamps_hybrid_ocr_env(tmp_path):
    run_dir = tmp_path / "run_x"
    run_dir.mkdir()
    _merge_run_manifest_stack(
        run_dir,
        ocr_method="AWS Textract",
        hybrid_textract_bedrock_vlm=True,
        hybrid_ocr_confidence_threshold="95",
    )
    data = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert data["run_ocr_method"] == "AWS Textract"
    assert data["run_hybrid_textract_bedrock_vlm"] is True
    assert data["run_hybrid_ocr_confidence_threshold"] == "95"


def test_write_session_post_run_eval_stamps_hybrid_flag_in_meta(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv(
        "AGENT_EVAL_RUN_SUMMARY_CSV_PATH", str(tmp_path / "eval_run_summary.csv")
    )
    monkeypatch.setenv("HYBRID_TEXTRACT_BEDROCK_VLM", "True")
    monkeypatch.setenv("HYBRID_OCR_CONFIDENCE_THRESHOLD", "95")
    # tools.config caches module-level constants at first import, and
    # effective_hybrid_ocr_env prefers those cached values over raw
    # os.environ. Drop the cached modules so the monkeypatched env is what
    # gets read (same pattern as test_effective_hybrid_ocr_env_env_fallback).
    # Without this the test only passes when the developer's local
    # config/app_config.env already sets the flag True; on CI (no config
    # file) the cached default False wins and the test fails.
    monkeypatch.delitem(sys.modules, "tools.config", raising=False)
    monkeypatch.delitem(sys.modules, "tools", raising=False)
    # Skip the LLM-judge metrics; only the meta/manifest stamping is under test.
    import post_run_eval as _pre

    monkeypatch.setattr(_pre, "score_post_run_metrics", lambda **kwargs: [])
    path = write_session_post_run_eval(
        session_hash="hybridenv",
        tool_events=[],
        task_instructions="redact",
        assistant_output="done",
        workspace_root=tmp_path,
        gold_case_dir=None,
        force=True,
    )
    assert path is not None
    run_dir = path.parent
    meta = json.loads((run_dir / "gradio_run_meta.json").read_text(encoding="utf-8"))
    assert "hybrid_textract_bedrock_vlm" in meta
    assert "hybrid_ocr_confidence_threshold" in meta
    assert meta["hybrid_textract_bedrock_vlm"] is True
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_hybrid_textract_bedrock_vlm"] is True


def test_write_session_post_run_eval_stamps_harness_arn_in_meta(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv(
        "AGENT_EVAL_RUN_SUMMARY_CSV_PATH", str(tmp_path / "eval_run_summary.csv")
    )
    monkeypatch.delenv("AGENTCORE_HARNESS_ARN", raising=False)
    # Skip the LLM-judge metrics; only the meta/summary stamping is under test.
    import post_run_eval as _pre

    monkeypatch.setattr(_pre, "score_post_run_metrics", lambda **kwargs: [])
    arn = "arn:aws:bedrock-agentcore:eu-west-2:123:harness/test"
    path = write_session_post_run_eval(
        session_hash="harnessarn",
        tool_events=[],
        task_instructions="redact",
        assistant_output="done",
        workspace_root=tmp_path,
        gold_case_dir=None,
        force=True,
        model_name="anthropic.claude-haiku-5-5",
        harness_arn=arn,
    )
    assert path is not None
    run_dir = path.parent
    meta = json.loads((run_dir / "gradio_run_meta.json").read_text(encoding="utf-8"))
    assert meta["model_name"] == "anthropic.claude-haiku-5-5"
    assert meta["agentcore_harness_arn"] == arn
    summary = json.loads((run_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["model_name"] == "anthropic.claude-haiku-5-5"
    assert summary["agentcore_harness_arn"] == arn


def test_write_session_post_run_eval_harness_arn_env_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv(
        "AGENT_EVAL_RUN_SUMMARY_CSV_PATH", str(tmp_path / "eval_run_summary.csv")
    )
    arn = "arn:aws:bedrock-agentcore:eu-west-2:123:harness/envfallback"
    monkeypatch.setenv("AGENTCORE_HARNESS_ARN", arn)
    import post_run_eval as _pre

    monkeypatch.setattr(_pre, "score_post_run_metrics", lambda **kwargs: [])
    path = write_session_post_run_eval(
        session_hash="harnessarnenv",
        tool_events=[],
        task_instructions="redact",
        assistant_output="done",
        workspace_root=tmp_path,
        gold_case_dir=None,
        force=True,
    )
    assert path is not None
    meta = json.loads(
        (path.parent / "gradio_run_meta.json").read_text(encoding="utf-8")
    )
    assert meta["agentcore_harness_arn"] == arn


def test_effective_hybrid_ocr_env_env_fallback(monkeypatch):
    # tools.config caches module-level constants at first import; drop the
    # cached module so the monkeypatched env is what gets read.
    monkeypatch.delitem(sys.modules, "tools.config", raising=False)
    monkeypatch.delitem(sys.modules, "tools", raising=False)
    monkeypatch.setenv("HYBRID_TEXTRACT_BEDROCK_VLM", "false")
    monkeypatch.setenv("HYBRID_OCR_CONFIDENCE_THRESHOLD", "90")
    flag, threshold = effective_hybrid_ocr_env()
    assert flag is False
    assert threshold == "90"
