"""Tests for run_benchmark_suite._apply_agent_env_for_agentic_surfaces."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "agent-redact" / "eval"
for _p in (str(_REPO), str(_EVAL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402
import run_benchmark_suite as rbs  # noqa: E402

FLAG = (
    "AGENT_EVAL_DEEPEVAL_TRACING"  # =1 in config/agent.env, =0 in config/app_config.env
)
# Neutral key for the "real env wins" contract (not an eval switch): =true in
# config/agent.env.
NEUTRAL_FLAG = "AGENT_COMPACTION_ENABLED"


@pytest.fixture
def fake_agent_env_repo(tmp_path, monkeypatch):
    """Hermetic stand-in for the repo: config/agent.env is gitignored (secrets),
    so CI checkouts do not have it — point _repo_root at a tmp config dir."""
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "agent.env").write_text(
        "AGENT_EVAL_DEEPEVAL_TRACING=1\n"
        "APP_EVAL_DEEPEVAL_METRICS=1\n"
        "AGENT_COMPACTION_ENABLED=true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(rbs, "_repo_root", lambda: tmp_path)
    return tmp_path


def test_agentic_surface_applies_agent_env_over_config(
    monkeypatch, fake_agent_env_repo
):
    monkeypatch.setenv(FLAG, "0")  # simulates app_config.env having populated it
    monkeypatch.delitem(rbs._PRISTINE_ENV, FLAG, raising=False)
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ[FLAG] == "1"


def test_harness_surface_also_applies_agent_env(monkeypatch, fake_agent_env_repo):
    monkeypatch.setenv(FLAG, "0")
    monkeypatch.delitem(rbs._PRISTINE_ENV, FLAG, raising=False)
    rbs._apply_agent_env_for_agentic_surfaces({"harness"})
    assert os.environ[FLAG] == "1"


def test_main_only_surface_leaves_env_alone(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    rbs._apply_agent_env_for_agentic_surfaces({"main"})
    assert os.environ[FLAG] == "0"


def test_real_env_wins_over_agent_env(monkeypatch, fake_agent_env_repo):
    monkeypatch.setenv(NEUTRAL_FLAG, "0")
    monkeypatch.setitem(rbs._PRISTINE_ENV, NEUTRAL_FLAG, "0")  # real shell env
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ[NEUTRAL_FLAG] == "0"


def test_deepeval_switches_apply_even_if_in_pristine_env(
    monkeypatch, fake_agent_env_repo
):
    # In child processes tools.config may load app_config.env (AGENT_EVAL_*=0)
    # before _PRISTINE_ENV is snapshotted; the eval switches must still come
    # from agent.env for agentic surfaces.
    monkeypatch.setenv(FLAG, "0")
    monkeypatch.setitem(rbs._PRISTINE_ENV, FLAG, "0")
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ[FLAG] == "1"


def test_already_agent_type_skips(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    monkeypatch.setitem(rbs._PRISTINE_ENV, "APP_TYPE", "agent")
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ[FLAG] == "0"
