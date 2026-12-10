"""Tests for app_evals/run_agent_regression.py (offline gates)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from run_agent_regression import main as regression_main  # noqa: E402
from run_agent_regression import run_regression  # noqa: E402

_GOLD = _EVAL / "gold" / "example_smoke"


def test_run_regression_gates_only_example_smoke():
    summary, run_dir = run_regression(
        gold_case_dir=_GOLD,
        gates_only=True,
        orchestrator="langgraph",
    )
    assert run_dir.is_dir()
    assert summary.exit_code == 0
    assert summary.policy_gate is not None
    assert summary.policy_gate.get("pass_strict") is True


def test_regression_cli_gates_only():
    code = regression_main(["--gold", str(_GOLD), "--gates-only"])
    assert code == 0


def test_consume_prompt_events_times_out_when_stream_stalls():
    """A runtime whose event generator blocks forever must still hit the
    deadline (the old per-event deadline check could never fire)."""
    import time

    from run_agent_regression import _consume_prompt_events, _ensure_agent_imports

    _ensure_agent_imports()  # puts agent-redact runtime modules on sys.path

    class StuckRuntime:
        orchestrator = "pi"
        aborted = False

        def prompt_events(self, prompt):
            # simulate a hung LLM/tool stream: block until aborted, then stop
            while not self.aborted:
                time.sleep(0.05)
            return
            yield  # pragma: no cover - makes this a generator

        def abort(self):
            self.aborted = True

    rt = StuckRuntime()
    t0 = time.monotonic()
    result = _consume_prompt_events(rt, "hello", timeout_s=0.5)
    elapsed = time.monotonic() - t0
    assert result.error == "Timed out after 0.5s"
    assert rt.aborted is True
    assert elapsed < 5.0  # did not hang


def test_consume_prompt_events_completes_on_done_event():
    from run_agent_regression import _consume_prompt_events, _ensure_agent_imports

    _ensure_agent_imports()  # puts agent-redact runtime modules on sys.path
    import agent_runtime

    class DoneRuntime:
        orchestrator = "pi"

        def prompt_events(self, prompt):
            yield agent_runtime.AgentStreamEvent(kind="message", text="hi")
            yield agent_runtime.AgentStreamEvent(kind="done", text="")

        def abort(self):  # pragma: no cover
            raise AssertionError("abort must not be called on a clean finish")

    result = _consume_prompt_events(DoneRuntime(), "hello", timeout_s=30.0)
    assert result.error is None
    assert len(result.events) == 2
