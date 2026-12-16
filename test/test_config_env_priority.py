"""Tests for tools/config.py app-config load priority: agent.env over app_config.env."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.config import _load_app_config_files  # noqa: E402


def test_agent_env_has_priority_over_app_config(monkeypatch, tmp_path):
    for key in ("SHARED_KEY", "AGENT_ONLY_KEY", "APP_ONLY_KEY"):
        monkeypatch.delenv(key, raising=False)
    agent_env = tmp_path / "agent.env"
    agent_env.write_text("SHARED_KEY=from_agent\nAGENT_ONLY_KEY=1\n", encoding="utf-8")
    app_env = tmp_path / "app_config.env"
    app_env.write_text("SHARED_KEY=from_app\nAPP_ONLY_KEY=1\n", encoding="utf-8")

    _load_app_config_files(str(agent_env), "agent.env", str(tmp_path) + os.sep)

    assert os.environ["SHARED_KEY"] == "from_agent"
    assert os.environ["AGENT_ONLY_KEY"] == "1"
    # app_config.env still fills keys the agent file does not define.
    assert os.environ["APP_ONLY_KEY"] == "1"


def test_real_process_env_wins_over_agent_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SHARED_KEY", "from_real_env")
    agent_env = tmp_path / "agent.env"
    agent_env.write_text("SHARED_KEY=from_agent\n", encoding="utf-8")
    app_env = tmp_path / "app_config.env"
    app_env.write_text("SHARED_KEY=from_app\n", encoding="utf-8")

    _load_app_config_files(str(agent_env), "agent.env", str(tmp_path) + os.sep)

    assert os.environ["SHARED_KEY"] == "from_real_env"


def test_non_agent_config_loads_only_its_own_file(monkeypatch, tmp_path):
    for key in ("SHARED_KEY",):
        monkeypatch.delenv(key, raising=False)
    app_env = tmp_path / "app_config.env"
    app_env.write_text("SHARED_KEY=from_app\n", encoding="utf-8")
    agent_env = tmp_path / "agent.env"
    agent_env.write_text("SHARED_KEY=from_agent\n", encoding="utf-8")

    _load_app_config_files(str(app_env), "app_config.env", str(tmp_path) + os.sep)

    assert os.environ["SHARED_KEY"] == "from_app"


def test_missing_config_file_is_noop(monkeypatch, tmp_path):
    monkeypatch.delenv("SHARED_KEY", raising=False)
    _load_app_config_files(
        str(tmp_path / "nope.env"), "agent.env", str(tmp_path) + os.sep
    )
    assert "SHARED_KEY" not in os.environ
