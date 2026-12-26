"""Suite summary CSV aggregation (mean/std for numeric metrics, true counts for bools)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from run_benchmark_suite import (  # noqa: E402
    _suite_summary_rows,
    _suite_timing_rows,
    append_benchmark_run_summary_csv,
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


def _metric_row(suite_id, surface, metric, kind, n, mean="", true_ratio=""):
    return {
        "suite_id": suite_id,
        "surface": surface,
        "metric": metric,
        "kind": kind,
        "n": n,
        "mean": mean,
        "std": "",
        "min": "",
        "max": "",
        "true_count": "",
        "true_ratio": true_ratio,
        "app_version": "2.11.0",
    }


def test_benchmark_run_summary_appends_one_row_per_surface(tmp_path):
    envelope = {
        "benchmark_suite_id": "s1",
        "git_commit": "abc123",
        "app_version": "2.11.0",
        "started_at_utc": "2026-12-08T13:28:46Z",
        "finished_at_utc": "2026-12-08T13:30:18Z",
        "total_duration_s": 92.5,
        "exit_code": 0,
        "qa_any_fail": True,
        "orchestrator": "langgraph",
        "stack_overrides": {
            "text_extraction_method": "AWS Textract",
            "pii_identification_method": "AWS Comprehend",
            "pii_llm_model": "amazon.nova-pro-v1:0",
            "chosen_ocr_model": "amazon.nova-pro-v1:0",
        },
        "pii_method_by_case": {"case_a": "LLM (AWS Bedrock)"},
    }
    rows = [
        _metric_row("s1", "main_app", "overall_pass", "bool", 10, true_ratio="0.0"),
        _metric_row("s1", "main_app", "gold_geometry_f1", "numeric", 10, mean="0.6982"),
        _metric_row("s1", "main", "task_duration_s", "duration", 10, mean="7.72"),
        _metric_row("s1", "ALL", "suite_total_duration_s", "duration", 1, mean="92.5"),
    ]
    dest = append_benchmark_run_summary_csv("s1", tmp_path, rows, envelope=envelope)
    assert dest == tmp_path / "benchmark_run_summary.csv"

    with dest.open(encoding="utf-8", newline="") as fh:
        out = list(csv.DictReader(fh))
    assert len(out) == 1  # one row for the single surface
    row = out[0]
    assert row["benchmark_suite_id"] == "s1"
    # run_source "main_app" and timing surface "main" merge into one "main" row;
    # the ALL row folds into the per-row suite_total_duration_s column
    assert row["surface"] == "main"
    assert row["task_duration_s"] == "7.72"
    assert row["suite_total_duration_s"] == "92.5"
    assert row["ocr_method"] == "AWS Textract"
    assert row["pii_method"] == "AWS Comprehend"
    assert row["pii_llm_model"] == "amazon.nova-pro-v1:0"
    assert row["pii_method_by_case"] == '{"case_a": "LLM (AWS Bedrock)"}'
    assert row["overall_pass"] == "0.0"  # bool rows carry true_ratio
    assert row["overall_pass__n"] == "10"
    assert row["gold_geometry_f1"] == "0.6982"
    assert row["task_duration_s"] == "7.72"

    # A second suite appends (no duplicate header), and a new metric column
    # unions into the existing header without losing old rows.
    rows2 = [
        _metric_row("s2", "main_app", "overall_pass", "bool", 10, true_ratio="0.2"),
        _metric_row("s2", "main_app", "ocr_gold_f1", "numeric", 10, mean="0.9118"),
    ]
    envelope2 = dict(envelope, benchmark_suite_id="s2", stack_overrides={})
    append_benchmark_run_summary_csv("s2", tmp_path, rows2, envelope=envelope2)

    with dest.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        out = list(reader)
    assert len(out) == 2
    assert out[0]["benchmark_suite_id"] == "s1"
    assert out[0]["gold_geometry_f1"] == "0.6982"  # old row preserved
    assert out[1]["benchmark_suite_id"] == "s2"
    assert out[1]["ocr_gold_f1"] == "0.9118"  # new metric column present
    assert "ocr_gold_f1" in header


def test_benchmark_run_summary_appends_aligned_when_metric_order_differs(tmp_path):
    """Regression: appending a suite whose metric columns are the same set but a
    different order must not shift values into the wrong columns. The append
    path must always write against the existing header order, not a freshly
    computed one."""
    envelope = {
        "benchmark_suite_id": "s1",
        "git_commit": "abc123",
        "app_version": "2.11.0",
        "exit_code": 0,
        "orchestrator": "langgraph",
        "stack_overrides": {},
    }
    rows1 = [
        _metric_row("s1", "agent", "overall_pass", "bool", 3, true_ratio="0.333333"),
        _metric_row(
            "s1", "agent", "policy_strict_pass", "bool", 3, true_ratio="0.666667"
        ),
        _metric_row(
            "s1", "agent", "agent_llm_input_tokens", "numeric", 3, mean="352931.0"
        ),
        _metric_row("s1", "agent", "gold_geometry_f1", "numeric", 3, mean="0.638494"),
    ]
    dest = append_benchmark_run_summary_csv("s1", tmp_path, rows1, envelope=envelope)

    # second suite: same metric set, different insertion order, no new columns
    rows2 = [
        _metric_row("s2", "agent", "gold_geometry_f1", "numeric", 3, mean="0.9"),
        _metric_row(
            "s2", "agent", "agent_llm_input_tokens", "numeric", 3, mean="111.0"
        ),
        _metric_row("s2", "agent", "policy_strict_pass", "bool", 3, true_ratio="1.0"),
        _metric_row("s2", "agent", "overall_pass", "bool", 3, true_ratio="0.5"),
    ]
    envelope2 = dict(envelope, benchmark_suite_id="s2")
    append_benchmark_run_summary_csv("s2", tmp_path, rows2, envelope=envelope2)

    with dest.open(encoding="utf-8", newline="") as fh:
        out = list(csv.DictReader(fh))
    assert len(out) == 2
    assert out[0]["policy_strict_pass"] == "0.666667"
    assert out[0]["agent_llm_input_tokens"] == "352931.0"
    # the misalignment bug put these under the wrong names:
    assert out[1]["policy_strict_pass"] == "1.0"
    assert out[1]["overall_pass"] == "0.5"
    assert out[1]["agent_llm_input_tokens"] == "111.0"
    assert out[1]["gold_geometry_f1"] == "0.9"


def test_benchmark_run_summary_blanks_orchestrator_for_main_surface(tmp_path):
    """orchestrator only applies to agent/harness surfaces; main rows must be blank."""
    envelope = {
        "benchmark_suite_id": "s1",
        "git_commit": "abc123",
        "app_version": "2.11.0",
        "exit_code": 0,
        "orchestrator": "langgraph",
        "stack_overrides": {},
    }
    rows = [
        _metric_row("s1", "main_app", "overall_pass", "bool", 10, true_ratio="0.2"),
        _metric_row(
            "s1", "benchmark_agent", "overall_pass", "bool", 3, true_ratio="0.333333"
        ),
    ]
    dest = append_benchmark_run_summary_csv("s1", tmp_path, rows, envelope=envelope)
    with dest.open(encoding="utf-8", newline="") as fh:
        out = {r["surface"]: r for r in csv.DictReader(fh)}
    assert out["main"]["orchestrator"] == ""
    assert out["agent"]["orchestrator"] == "langgraph"


def test_benchmark_run_summary_total_duration_is_per_surface(tmp_path):
    """total_duration_s on each surface row must be that surface's summed case
    time, not the suite total duplicated onto every row."""
    envelope = {
        "benchmark_suite_id": "s1",
        "git_commit": "abc123",
        "app_version": "2.11.0",
        "total_duration_s": 1000.0,
        "exit_code": 0,
        "orchestrator": "pi",
        "stack_overrides": {},
        "cases": [
            {
                "case_id": "c1",
                "surfaces": {
                    "main": {"duration_s": 100.0},
                    "agent": {"duration_s": 300.0},
                },
            },
            {
                "case_id": "c2",
                "surfaces": {
                    "main": {"duration_s": 50.0},
                    "agent": {"duration_s": 200.0},
                },
            },
        ],
    }
    rows = [
        _metric_row("s1", "main_app", "overall_pass", "bool", 2, true_ratio="0.5"),
        _metric_row(
            "s1", "benchmark_agent", "overall_pass", "bool", 2, true_ratio="1.0"
        ),
        _metric_row(
            "s1", "ALL", "suite_total_duration_s", "duration", 1, mean="1000.0"
        ),
    ]
    dest = append_benchmark_run_summary_csv("s1", tmp_path, rows, envelope=envelope)
    with dest.open(encoding="utf-8", newline="") as fh:
        out = {r["surface"]: r for r in csv.DictReader(fh)}
    assert out["main"]["total_duration_s"] == "150.0"
    assert out["agent"]["total_duration_s"] == "500.0"
    assert out["main"]["suite_total_duration_s"] == "1000.0"
    assert out["agent"]["suite_total_duration_s"] == "1000.0"


def test_benchmark_run_summary_base_row_records_pass_thresholds(monkeypatch):
    from run_benchmark_suite import (
        _BENCHMARK_RUN_SUMMARY_BASE_COLUMNS,
        _benchmark_run_summary_base_row,
    )

    for col in (
        "pass_threshold_gold_f1",
        "pass_threshold_ocr_f1",
        "pass_threshold_gold_iou",
    ):
        assert col in _BENCHMARK_RUN_SUMMARY_BASE_COLUMNS
    monkeypatch.setenv("AGENT_EVAL_MIN_GOLD_F1", "0.85")
    monkeypatch.setenv("AGENT_EVAL_MIN_OCR_F1", "0.85")
    monkeypatch.delenv("AGENT_EVAL_GOLD_IOU_THRESHOLD", raising=False)
    row = _benchmark_run_summary_base_row("s1", {"orchestrator": "pi"})
    assert row["pass_threshold_gold_f1"] == "0.85"
    assert row["pass_threshold_ocr_f1"] == "0.85"
    assert row["pass_threshold_gold_iou"] == "0.85"  # code default


def test_suite_summary_rows_exclude_skipped_tasks(tmp_path):
    """Rows with a truthy <metric>_skipped flag (incl. '1.0' and suffixed metric
    names like gold_geometry_f1 -> gold_geometry_skipped) are excluded, so the
    per-metric n drops below the task count."""
    from run_benchmark_suite import _suite_summary_rows

    csv_path = tmp_path / "eval_run_summary.csv"
    cols = [
        "run_source",
        "benchmark_suite_id",
        "gold_geometry_f1",
        "gold_geometry_skipped",
        "overall_pass",
    ]
    rows = [
        {
            "run_source": "benchmark_agent",
            "benchmark_suite_id": "s1",
            "gold_geometry_f1": "0.9",
            "gold_geometry_skipped": "False",
            "overall_pass": "True",
        },
        {
            "run_source": "benchmark_agent",
            "benchmark_suite_id": "s1",
            "gold_geometry_f1": "1.0",
            "gold_geometry_skipped": "True",
            "overall_pass": "True",
        },
        {
            "run_source": "benchmark_agent",
            "benchmark_suite_id": "s1",
            "gold_geometry_f1": "0.8",
            "gold_geometry_skipped": "1.0",
            "overall_pass": "False",
        },
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    out = _suite_summary_rows(csv_path, "s1")
    geo = next(r for r in out if r["metric"] == "gold_geometry_f1")
    assert geo["n"] == 1 and geo["mean"] == 0.9  # two skipped rows excluded


def test_suite_summary_rows_cov90_metrics_resolve_shared_ocr_skip(tmp_path):
    """ocr_gold_*_cov90 rows have no own _skipped column; the skip flag falls
    back through the _cov90 suffixes to ocr_gold_skipped, like the iou75 ones."""
    from run_benchmark_suite import _suite_summary_rows

    csv_path = tmp_path / "eval_run_summary.csv"
    cols = [
        "run_source",
        "benchmark_suite_id",
        "ocr_gold_f1",
        "ocr_gold_f1_cov90",
        "ocr_gold_cov90_skipped",
        "ocr_gold_skipped",
    ]
    rows = [
        {
            "run_source": "main_app",
            "benchmark_suite_id": "s1",
            "ocr_gold_f1": "0.93",
            "ocr_gold_f1_cov90": "0.61",
            "ocr_gold_cov90_skipped": "False",
            "ocr_gold_skipped": "False",
        },
        {
            "run_source": "main_app",
            "benchmark_suite_id": "s1",
            "ocr_gold_f1": "0.90",
            "ocr_gold_f1_cov90": "0.50",
            "ocr_gold_cov90_skipped": "True",
            "ocr_gold_skipped": "True",
        },
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    out = _suite_summary_rows(csv_path, "s1")
    cov90 = next(r for r in out if r["metric"] == "ocr_gold_f1_cov90")
    assert cov90["n"] == 1 and cov90["mean"] == 0.61  # skipped row excluded
    skipped = next(r for r in out if r["metric"] == "ocr_gold_cov90_skipped")
    assert skipped["kind"] == "bool" and skipped["true_ratio"] == 0.5


def test_parse_skip_flag_tolerates_float_strings_but_parse_bool_stays_strict():
    from run_benchmark_suite import _parse_bool, _parse_skip_flag

    assert _parse_skip_flag("1.0") is True
    assert _parse_skip_flag("0.0") is False
    assert _parse_skip_flag("True") is True
    # metric values like "1.0" must NOT become bools (would flip kind to bool)
    assert _parse_bool("1.0") is None
    assert _parse_bool("True") is True
    assert _parse_bool("nope") is None


def test_benchmark_run_summary_omits_skipped_n_columns(tmp_path):
    """<metric>_skipped ratio columns are kept, but no <metric>_skipped__n."""
    envelope = {
        "benchmark_suite_id": "s1",
        "git_commit": "abc123",
        "app_version": "2.11.0",
        "exit_code": 0,
        "orchestrator": "pi",
        "stack_overrides": {},
    }
    rows = [
        _metric_row("s1", "agent", "gold_geometry_f1", "numeric", 3, mean="0.7"),
        _metric_row(
            "s1", "agent", "gold_geometry_skipped", "bool", 3, true_ratio="0.333333"
        ),
        _metric_row("s1", "agent", "overall_pass", "bool", 3, true_ratio="0.666667"),
    ]
    dest = append_benchmark_run_summary_csv("s1", tmp_path, rows, envelope=envelope)
    with dest.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        row = list(reader)[0]
    assert "gold_geometry_f1__n" in header and "overall_pass__n" in header
    assert "gold_geometry_skipped" in header  # ratio kept
    assert not any(h.endswith("_skipped__n") for h in header)
    assert row["gold_geometry_skipped"] == "0.333333"


def test_repeat_run_name():
    from run_benchmark_suite import _repeat_run_name

    assert _repeat_run_name("case_x", 1) == "case_x"
    assert _repeat_run_name("case_x", 2) == "case_x_r2"
    assert _repeat_run_name("case_x", 10) == "case_x_r10"


def test_suite_summary_rows_group_and_filter_by_repeat(tmp_path):
    from run_benchmark_suite import _suite_summary_rows

    columns = _COLUMNS + ["repeat"]
    csv_path = tmp_path / "eval_run_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for rep, score in (("1", "0.5"), ("2", "1.0"), ("", "0.7")):
            writer.writerow(
                {
                    "run_id": f"a_r{rep or 'x'}",
                    "run_source": "benchmark_agent",
                    "benchmark_suite_id": "s1",
                    "overall_pass": "True",
                    "gold_geometry_f1": score,
                    "gold_geometry_skipped": "False",
                    "repeat": rep,
                }
            )

    rows = _suite_summary_rows(csv_path, "s1")
    by_rep = {r["repeat"]: r for r in rows if r["metric"] == "gold_geometry_f1"}
    # blank repeat column reads as 1 and merges with repeat "1"
    assert set(by_rep) == {"1", "2"}
    assert by_rep["1"]["n"] == 2 and by_rep["1"]["mean"] == 0.6
    assert by_rep["2"]["n"] == 1 and by_rep["2"]["mean"] == 1.0

    only2 = _suite_summary_rows(csv_path, "s1", repeat=2)
    assert {r["metric"] for r in only2} == {
        "gold_geometry_f1",
        "gold_geometry_skipped",
        "overall_pass",
    }
    assert all(r["repeat"] == "2" for r in only2)
    f1 = next(r for r in only2 if r["metric"] == "gold_geometry_f1")
    assert f1["n"] == 1 and f1["mean"] == 1.0


def test_benchmark_run_summary_writes_one_row_per_repeat(tmp_path):
    from run_benchmark_suite import append_benchmark_run_summary_csv

    envelope = {
        "benchmark_suite_id": "s1",
        "git_commit": "abc1234",
        "app_version": "2.11.0",
        "started_at_utc": "2026-12-10T00:00:00Z",
        "finished_at_utc": "2026-12-10T00:10:00Z",
        "total_duration_s": 600.0,
        "exit_code": 0,
        "qa_any_fail": False,
        "orchestrator": "pi",
        "stack_overrides": {},
        "cases": [
            {
                "case_id": "c1",
                "repeat": rep,
                "surfaces": {
                    "agent": {"duration_s": 100.0 * rep, "run_dir": f"/tmp/r{rep}"}
                },
            }
            for rep in (1, 2)
        ],
    }

    def metric_rows(rep):
        return [
            {
                "suite_id": "s1",
                "surface": "benchmark_agent",
                "repeat": str(rep),
                "metric": "gold_geometry_f1",
                "kind": "numeric",
                "n": 1,
                "mean": 0.5 * rep,
                "std": 0.0,
                "min": 0.5 * rep,
                "max": 0.5 * rep,
                "true_count": "",
                "true_ratio": "",
            },
            {
                "suite_id": "s1",
                "surface": "ALL",
                "repeat": "",
                "metric": "suite_total_duration_s",
                "kind": "duration",
                "n": 1,
                "mean": 600.0,
                "std": 0.0,
                "min": 600.0,
                "max": 600.0,
                "true_count": "",
                "true_ratio": "",
            },
        ]

    for rep in (1, 2):
        append_benchmark_run_summary_csv(
            "s1", tmp_path, metric_rows(rep), envelope=envelope, repeat=rep
        )

    with (tmp_path / "benchmark_run_summary.csv").open(
        encoding="utf-8-sig", newline=""
    ) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert [r["repeat"] for r in rows] == ["1", "2"]
    assert rows[0]["gold_geometry_f1"] == "0.5"
    assert rows[1]["gold_geometry_f1"] == "1.0"
    # per-repeat surface duration, not the whole-suite total
    assert float(rows[0]["total_duration_s"]) == 100.0
    assert float(rows[1]["total_duration_s"]) == 200.0
    assert float(rows[0]["suite_total_duration_s"]) == 600.0


def test_parser_repeat_flag_defaults_to_one():
    from run_benchmark_suite import _build_parser

    args = _build_parser().parse_args([])
    assert args.repeat == 1
    args = _build_parser().parse_args(["--repeat", "3"])
    assert args.repeat == 3


def test_export_pii_llm_model_env_sets_both_bedrock_vars(monkeypatch):
    from run_benchmark_suite import _export_pii_llm_model_env, _restore_env

    monkeypatch.setenv("CLOUD_LLM_PII_MODEL_CHOICE", "amazon.nova-pro-v1:0")
    monkeypatch.delenv("CLOUD_LLM_PII_CUSTOM_INSTRUCTIONS_MODEL_CHOICE", raising=False)
    prev = _export_pii_llm_model_env("anthropic.claude-sonnet-5")
    import os

    assert os.environ["CLOUD_LLM_PII_MODEL_CHOICE"] == "anthropic.claude-sonnet-5"
    assert (
        os.environ["CLOUD_LLM_PII_CUSTOM_INSTRUCTIONS_MODEL_CHOICE"]
        == "anthropic.claude-sonnet-5"
    )
    assert prev["CLOUD_LLM_PII_MODEL_CHOICE"] == "amazon.nova-pro-v1:0"
    assert prev["CLOUD_LLM_PII_CUSTOM_INSTRUCTIONS_MODEL_CHOICE"] is None
    _restore_env(prev)
    assert os.environ["CLOUD_LLM_PII_MODEL_CHOICE"] == "amazon.nova-pro-v1:0"
    assert "CLOUD_LLM_PII_CUSTOM_INSTRUCTIONS_MODEL_CHOICE" not in os.environ


def test_export_vlm_model_env_and_route_guard(monkeypatch):
    import os

    from benchmark_stack import BenchmarkStackOverrides
    from run_benchmark_suite import (
        _export_vlm_model_env,
        _inference_server_ocr_route,
        _restore_env,
    )

    monkeypatch.setenv("CLOUD_VLM_MODEL_CHOICE", "amazon.nova-pro-v1:0")
    prev = _export_vlm_model_env("anthropic.claude-sonnet-5")
    assert os.environ["CLOUD_VLM_MODEL_CHOICE"] == "anthropic.claude-sonnet-5"
    _restore_env(prev)
    assert os.environ["CLOUD_VLM_MODEL_CHOICE"] == "amazon.nova-pro-v1:0"

    cloud = BenchmarkStackOverrides(
        text_extraction_method="AWS Textract",
        pii_identification_method="AWS Comprehend",
        chosen_local_ocr_model="",
        chosen_ocr_model="amazon.nova-pro-v1:0",
    )
    assert _inference_server_ocr_route(cloud) is False
    infer = BenchmarkStackOverrides(
        text_extraction_method="Local OCR model - PDFs without selectable text",
        pii_identification_method="Local",
        chosen_local_ocr_model="hybrid-paddle-inference-server",
        chosen_ocr_model="unsloth/Qwen3.8-27B-GGUF",
    )
    assert _inference_server_ocr_route(infer) is True


def test_resolve_gold_case_csv_and_whole_page_cli_args(tmp_path) -> None:
    from derive_app_eval_instructions import AppEvalRedactionSettings
    from run_benchmark_suite import _resolve_gold_case_csv, _settings_to_cli_args

    case_dir = tmp_path / "case"
    case_dir.mkdir()
    deny = case_dir / "deny.csv"
    deny.write_text("Sister\n", encoding="utf-8")

    # Resolves from the case dir, and returns None for missing/empty names.
    assert _resolve_gold_case_csv(case_dir, "deny.csv") == str(deny.resolve())
    assert _resolve_gold_case_csv(case_dir, "missing.csv") is None
    assert _resolve_gold_case_csv(case_dir, "") is None

    # Example CSVs shipped in the packaged example_data folder resolve by name.
    pages = _resolve_gold_case_csv(
        case_dir, "partnership_toolkit_redact_some_pages.csv"
    )
    assert pages is not None and pages.endswith(
        "partnership_toolkit_redact_some_pages.csv"
    )

    settings = AppEvalRedactionSettings(
        text_extraction_method="Local text",
        pii_identification_method="Local",
        chosen_redact_entities=["CUSTOM"],
    )
    args = _settings_to_cli_args(
        settings,
        pdf_path=tmp_path / "input.pdf",
        output_dir=tmp_path / "out",
        whole_page_file=pages,
        deny_list_file=str(deny.resolve()),
    )
    assert args["redact_whole_page_file"] == pages
    assert args["deny_list_file"] == str(deny.resolve())
    assert args["local_redact_entities"] == ["CUSTOM"]

    # Without files, the CLI args are not set.
    args2 = _settings_to_cli_args(
        settings, pdf_path=tmp_path / "input.pdf", output_dir=tmp_path / "out"
    )
    assert "redact_whole_page_file" not in args2
    assert "deny_list_file" not in args2
