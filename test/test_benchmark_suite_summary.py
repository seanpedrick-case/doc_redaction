"""Suite summary CSV aggregation (mean/std for numeric metrics, true counts for bools)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "agent-redact" / "eval"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from run_benchmark_suite import (  # noqa: E402
    _suite_summary_rows,
    _suite_timing_rows,
    write_suite_summary_csv,
)

_COLUMNS = [
    "run_id",
    "run_source",
    "benchmark_suite_id",
    "overall_pass",
    "gold_geometry_f1",
    "gold_geometry_skipped",
]


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in _COLUMNS})


def test_suite_summary_rows_numeric_and_bool(tmp_path):
    csv_path = tmp_path / "eval_run_summary.csv"
    _write_csv(
        csv_path,
        [
            {
                "run_id": "a",
                "run_source": "main_app",
                "benchmark_suite_id": "s1",
                "overall_pass": "True",
                "gold_geometry_f1": "0.5",
                "gold_geometry_skipped": "False",
            },
            {
                "run_id": "b",
                "run_source": "main_app",
                "benchmark_suite_id": "s1",
                "overall_pass": "False",
                "gold_geometry_f1": "1.0",
                "gold_geometry_skipped": "False",
            },
            {
                "run_id": "c",
                "run_source": "benchmark_agent",
                "benchmark_suite_id": "s1",
                "overall_pass": "True",
                "gold_geometry_f1": "",
                "gold_geometry_skipped": "True",
            },
            {
                "run_id": "d",
                "run_source": "main_app",
                "benchmark_suite_id": "other-suite",
                "overall_pass": "True",
                "gold_geometry_f1": "0.9",
                "gold_geometry_skipped": "False",
            },
        ],
    )

    rows = _suite_summary_rows(csv_path, "s1")
    by_key = {(r["surface"], r["metric"]): r for r in rows}

    f1 = by_key[("main_app", "gold_geometry_f1")]
    assert f1["kind"] == "numeric"
    assert f1["n"] == 2
    assert f1["mean"] == 0.75
    assert f1["min"] == 0.5
    assert f1["max"] == 1.0
    assert 0.24 < f1["std"] < 0.26  # population std of [0.5, 1.0] = 0.25

    overall = by_key[("main_app", "overall_pass")]
    assert overall["kind"] == "bool"
    assert overall["true_count"] == 1
    assert overall["n"] == 2
    assert overall["true_ratio"] == 0.5

    # Other suite's rows are excluded.
    assert all(r["suite_id"] == "s1" for r in rows)
    # Agent surface: empty f1 is skipped, skipped-flag counted as bool.
    assert ("benchmark_agent", "gold_geometry_f1") not in by_key
    agent_skip = by_key[("benchmark_agent", "gold_geometry_skipped")]
    assert agent_skip["true_count"] == 1 and agent_skip["n"] == 1


def test_write_suite_summary_csv_writes_file(tmp_path, monkeypatch):
    csv_path = tmp_path / "eval_run_summary.csv"
    _write_csv(
        csv_path,
        [
            {
                "run_id": "a",
                "run_source": "main_app",
                "benchmark_suite_id": "s1",
                "overall_pass": "True",
                "gold_geometry_f1": "0.8",
                "gold_geometry_skipped": "False",
            }
        ],
    )
    monkeypatch.setattr(
        "eval_run_summary_csv.default_summary_csv_path", lambda: csv_path
    )
    dest = write_suite_summary_csv("s1", tmp_path)
    assert dest == tmp_path / "s1_summary.csv"
    with dest.open(encoding="utf-8", newline="") as fh:
        written = list(csv.DictReader(fh))
    assert {r["metric"] for r in written} >= {"overall_pass", "gold_geometry_f1"}
    overall = next(r for r in written if r["metric"] == "overall_pass")
    assert overall["kind"] == "bool" and overall["true_count"] == "1"


def test_suite_timing_rows_task_and_judge_durations(tmp_path):
    run_dir = tmp_path / "run_a"
    run_dir.mkdir()
    (run_dir / "eval_summary.json").write_text(
        json.dumps(
            {
                "metrics": [
                    {"name": "policy_strict", "duration_s": 12.5},
                    {"name": "task_completion", "duration_s": 7.5},
                ]
            }
        ),
        encoding="utf-8",
    )
    envelope = {
        "benchmark_suite_id": "s1",
        "total_duration_s": 100.0,
        "cases": [
            {
                "case_id": "c1",
                "surfaces": {
                    "main": {"duration_s": 40.0, "run_dir": str(run_dir)},
                    "agent": {"duration_s": 60.0, "run_dir": str(tmp_path / "missing")},
                },
            }
        ],
    }
    rows = _suite_timing_rows(envelope)
    by_key = {(r["surface"], r["metric"]): r for r in rows}

    task_main = by_key[("main", "task_duration_s")]
    assert task_main["kind"] == "duration" and task_main["n"] == 1
    assert task_main["mean"] == 40.0
    judge_main = by_key[("main", "deepeval_judge_duration_s")]
    assert judge_main["mean"] == 20.0  # 12.5 + 7.5
    assert ("agent", "deepeval_judge_duration_s") not in by_key
    assert by_key[("ALL", "suite_total_duration_s")]["mean"] == 100.0


def test_write_suite_summary_csv_includes_timing_when_envelope_given(
    tmp_path, monkeypatch
):
    csv_path = tmp_path / "eval_run_summary.csv"
    _write_csv(
        csv_path,
        [
            {
                "run_id": "a",
                "run_source": "main_app",
                "benchmark_suite_id": "s1",
                "overall_pass": "True",
                "gold_geometry_f1": "0.8",
                "gold_geometry_skipped": "False",
            }
        ],
    )
    monkeypatch.setattr(
        "eval_run_summary_csv.default_summary_csv_path", lambda: csv_path
    )
    envelope = {
        "benchmark_suite_id": "s1",
        "total_duration_s": 55.0,
        "cases": [
            {"case_id": "c1", "surfaces": {"main": {"duration_s": 55.0, "run_dir": ""}}}
        ],
    }
    dest = write_suite_summary_csv("s1", tmp_path, envelope=envelope)
    with dest.open(encoding="utf-8", newline="") as fh:
        written = list(csv.DictReader(fh))
    timing = [r for r in written if r["kind"] == "duration"]
    assert {r["metric"] for r in timing} >= {
        "task_duration_s",
        "suite_total_duration_s",
    }


def test_append_row_migrates_stale_header(tmp_path):
    """Appending to a CSV whose header predates added columns keeps alignment."""
    import eval_run_summary_csv as ersc

    csv_path = tmp_path / "eval_run_summary.csv"
    old_columns = ["run_id", "run_source", "benchmark_suite_id", "overall_pass"]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=old_columns)
        writer.writeheader()
        writer.writerow(
            {
                "run_id": "old1",
                "run_source": "agent",
                "benchmark_suite_id": "s9",
                "overall_pass": "True",
            }
        )

    ersc._append_row(
        csv_path,
        {
            "run_id": "new1",
            "run_source": "agent",
            "benchmark_suite_id": "s9",
            "overall_pass": "False",
            "task_completion_pass": "True",
            "task_completion_score": "1.0",
        },
    )

    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert list(rows[0].keys()) == list(ersc.SUMMARY_CSV_COLUMNS)
    assert rows[0]["benchmark_suite_id"] == "s9"  # old row still aligned
    assert rows[0]["overall_pass"] == "True"
    assert rows[1]["task_completion_pass"] == "True"
    assert rows[1]["task_completion_score"] == "1.0"

    # And the suite aggregation now finds the suite's metric rows.
    metric_rows = _suite_summary_rows(csv_path, "s9")
    by_metric = {r["metric"]: r for r in metric_rows}
    assert by_metric["overall_pass"]["true_count"] == 1
    assert by_metric["overall_pass"]["true_ratio"] == 0.5
    assert by_metric["task_completion_pass"]["true_count"] == 1
    assert by_metric["task_completion_score"]["mean"] == 1.0
