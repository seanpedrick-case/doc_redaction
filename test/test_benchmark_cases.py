"""Tests for agent-redact/eval/benchmark_cases.py."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "agent-redact" / "eval"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from benchmark_cases import (  # noqa: E402
    AGENTIC_CASE_SUFFIX,
    audit_benchmark_gold_cases,
    case_readiness,
    discover_benchmark_gold_cases,
    is_agentic_gold_case,
)

_GOLD = _EVAL / "gold"


def test_example_smoke_readiness():
    smoke = _GOLD / "example_smoke"
    if not smoke.is_dir():
        return
    row = case_readiness(smoke)
    assert row.has_ideal_review is True
    assert row.benchmark_eligible is False  # no input PDF


def test_discover_benchmark_excludes_smoke_without_pdf():
    cases = discover_benchmark_gold_cases(_GOLD)
    names = {p.name for p in cases}
    assert "example_smoke" not in names


def test_audit_returns_smoke_row():
    reports = audit_benchmark_gold_cases(_GOLD)
    ids = {r.case_id for r in reports}
    assert "example_smoke" in ids


def test_harness_surface_matches_agent_requirements():
    smoke = _GOLD / "example_smoke"
    if not smoke.is_dir():
        return
    row = case_readiness(smoke)
    assert row.harness_surface_ready == row.agent_surface_ready


def test_is_agentic_gold_case_suffix(tmp_path):
    assert is_agentic_gold_case(tmp_path / "example_x_agentic") is True
    assert is_agentic_gold_case(tmp_path / "show_ex_cover_letter") is False
    assert AGENTIC_CASE_SUFFIX == "_agentic"


def _make_gold_case(root: Path, name: str, *, settings: bool = False) -> Path:
    """Synthetic gold case — gold PDFs are gitignored, so build cases in tmp."""
    case_dir = root / name
    case_dir.mkdir(parents=True)
    (case_dir / "input.pdf").write_bytes(b"%PDF-1.4 synthetic test fixture")
    (case_dir / "ideal_review_file.csv").write_text(
        "page,text\n1,Alice Example\n", encoding="utf-8"
    )
    (case_dir / "instructions.txt").write_text("Redact all names.", encoding="utf-8")
    if settings:
        (case_dir / "app_eval_settings.json").write_text("{}", encoding="utf-8")
    return case_dir


def test_agentic_case_runs_agent_not_main(tmp_path):
    _make_gold_case(tmp_path, "case_a_agentic")
    cases = discover_benchmark_gold_cases(tmp_path)
    agentic = [c for c in cases if is_agentic_gold_case(c)]
    assert agentic, "expected at least one *_agentic benchmark case"
    for case_dir in agentic:
        row = case_readiness(case_dir)
        assert row.agentic_case is True
        assert row.agent_surface_ready is True
        assert row.harness_surface_ready is True
        assert row.main_surface_ready is False


def test_non_agentic_case_runs_main_not_agent(tmp_path):
    _make_gold_case(tmp_path, "case_b", settings=True)
    cases = discover_benchmark_gold_cases(tmp_path)
    plain = [c for c in cases if not is_agentic_gold_case(c)]
    assert plain, "expected at least one non-agentic benchmark case"
    ready = [c for c in plain if case_readiness(c).main_surface_ready]
    assert ready, "expected at least one main-ready non-agentic case"
    for case_dir in ready:
        row = case_readiness(case_dir)
        assert row.agentic_case is False
        assert row.main_surface_ready is True
        assert row.agent_surface_ready is False
        assert row.harness_surface_ready is False
