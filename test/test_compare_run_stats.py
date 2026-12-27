"""Tests for compare_run_stats config grouping defaults."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from compare_run_stats import (  # noqa: E402
    DEFAULT_CONFIG_COLS,
    _config_label,
    build_task_config_table,
)


def test_default_config_cols_cover_stack_dimensions():
    assert "model_name" in DEFAULT_CONFIG_COLS
    assert "agent_orchestrator" in DEFAULT_CONFIG_COLS
    assert "chosen_ocr_model" in DEFAULT_CONFIG_COLS
    assert "pii_llm_model" in DEFAULT_CONFIG_COLS
    assert "pii_method" in DEFAULT_CONFIG_COLS
    assert "ocr_method" in DEFAULT_CONFIG_COLS
    assert "chosen_local_ocr_model" in DEFAULT_CONFIG_COLS


def test_config_label_missing_columns_read_as_dash():
    row = {
        "run_source": "main_app",
        "model_name": "amazon.nova-pro-v1:0",
        "ocr_method": "AWS Textract",
        # older CSV without the newer columns
    }
    label = _config_label(row, DEFAULT_CONFIG_COLS)
    assert label.startswith("main_app | amazon.nova-pro-v1:0 | ")
    assert "AWS Textract" in label
    assert "-" in label  # missing columns render as "-"


def test_build_task_config_table_groups_by_new_columns():
    rows = [
        {
            "document_name": "doc.pdf",
            "model_name": "m1",
            "agent_orchestrator": "pi",
            "ocr_method": "Local OCR",
            "chosen_local_ocr_model": "hybrid-paddle-vlm",
            "chosen_ocr_model": "vlm-model-a",
            "pii_method": "Local",
            "pii_llm_model": "",
            "gold_geometry_f1": "0.9",
        },
        {
            "document_name": "doc.pdf",
            "model_name": "m1",
            "agent_orchestrator": "pi",
            "ocr_method": "Local OCR",
            "chosen_local_ocr_model": "hybrid-paddle-inference-server",
            "chosen_ocr_model": "vlm-model-b",
            "pii_method": "Local",
            "pii_llm_model": "",
            "gold_geometry_f1": "0.8",
        },
        {
            # same OCR stack but different PII method -> separate config
            "document_name": "doc.pdf",
            "model_name": "m1",
            "agent_orchestrator": "pi",
            "ocr_method": "Local OCR",
            "chosen_local_ocr_model": "hybrid-paddle-vlm",
            "chosen_ocr_model": "vlm-model-a",
            "pii_method": "AWS Comprehend",
            "pii_llm_model": "",
            "gold_geometry_f1": "0.85",
        },
        {
            # same UI ocr_method label, different local engine -> separate config
            "document_name": "doc.pdf",
            "model_name": "m1",
            "agent_orchestrator": "pi",
            "ocr_method": "Local OCR",
            "chosen_local_ocr_model": "tesseract",
            "chosen_ocr_model": "",
            "pii_method": "Local",
            "pii_llm_model": "",
            "gold_geometry_f1": "0.7",
        },
    ]
    table = build_task_config_table(
        rows,
        task_col="document_name",
        config_cols=DEFAULT_CONFIG_COLS,
        metrics=("gold_geometry_f1",),
        binary_cols=(),
    )
    configs = table["doc.pdf"]
    assert (
        len(configs) == 4
    )  # chosen_ocr_model, pii_method, chosen_local_ocr_model each split


def test_skip_col_for_suffixed_metrics():
    from compare_run_stats import _skip_col_for

    row = {"gold_geometry_skipped": "True", "overall_pass_skipped": "1"}
    assert _skip_col_for("gold_geometry_f1", row) == "gold_geometry_skipped"
    assert _skip_col_for("overall_pass", row) == "overall_pass_skipped"
    # direct column wins when present
    row2 = {"gold_geometry_f1_skipped": "True", "gold_geometry_skipped": "False"}
    assert _skip_col_for("gold_geometry_f1", row2) == "gold_geometry_f1_skipped"


def test_is_truthy_accepts_float_one():
    from compare_run_stats import _is_truthy

    assert _is_truthy("1.0") is True
    assert _is_truthy("0.0") is False
    assert _is_truthy("True") is True


def test_default_config_cols_start_with_run_source():
    assert DEFAULT_CONFIG_COLS[0] == "run_source"


def test_default_metrics_and_binary_cover_newer_columns():
    from compare_run_stats import DEFAULT_BINARY, DEFAULT_METRICS

    assert "ocr_gold_f1_iou75" in DEFAULT_METRICS
    assert "ocr_gold_f1_cov90" in DEFAULT_METRICS
    assert "task_completion_pass" in DEFAULT_BINARY
    assert "tool_correctness_pass" in DEFAULT_BINARY


def test_skip_col_for_iou75_cov90_overrides():
    from compare_run_stats import _skip_col_for

    row = {"ocr_gold_iou75_skipped": "True", "ocr_gold_cov90_skipped": "True"}
    assert _skip_col_for("ocr_gold_f1_iou75", row) == "ocr_gold_iou75_skipped"
    assert _skip_col_for("ocr_gold_recall_iou75", row) == "ocr_gold_iou75_skipped"
    assert _skip_col_for("ocr_gold_precision_iou75", row) == "ocr_gold_iou75_skipped"
    assert _skip_col_for("ocr_gold_f1_cov90", row) == "ocr_gold_cov90_skipped"
    assert _skip_col_for("ocr_gold_recall_cov90", row) == "ocr_gold_cov90_skipped"
    assert _skip_col_for("ocr_gold_precision_cov90", row) == "ocr_gold_cov90_skipped"
    # a direct per-metric column still wins over the override
    row2 = dict(row, ocr_gold_f1_iou75_skipped="True")
    assert _skip_col_for("ocr_gold_f1_iou75", row2) == "ocr_gold_f1_iou75_skipped"


def test_min_p_possible_permutation_floors():
    from compare_run_stats import _min_p_possible_permutation

    assert _min_p_possible_permutation(3, "exact", 10000) == 0.25
    assert _min_p_possible_permutation(6, "exact", 10000) == 2.0 / 64.0
    assert _min_p_possible_permutation(20, "monte_carlo", 10000) == 1.0 / 10001.0
    assert _min_p_possible_permutation(0, "exact", 10000) == 1.0


def test_missing_columns_detection():
    from compare_run_stats import _missing_columns

    rows = [{"document_name": "a", "model_name": "m"}]
    assert _missing_columns(rows, ["document_name", "model_name"]) == []
    assert _missing_columns(rows, ["document_name", "modle_name"]) == ["modle_name"]
    assert _missing_columns([], ["document_name"]) == ["document_name"]


def _binary_rows(repeats: int) -> list[dict[str, str]]:
    """3 tasks x 3 configs of overall_pass rows, `repeats` runs per cell."""
    rows = []
    passes = {"m1": "True", "m2": "True", "m3": "False"}
    for task in ("t1", "t2", "t3"):
        for model in ("m1", "m2", "m3"):
            for _ in range(repeats):
                rows.append(
                    {
                        "document_name": task,
                        "model_name": model,
                        "overall_pass": passes[model] if task != "t2" else "False",
                    }
                )
    return rows


def _compare_kwargs() -> dict:
    return {
        "aggregate": "mean",
        "min_pairs": 3,
        "n_permutations": 1000,
        "n_boot": 100,
        "seed": 42,
        "alpha": 0.05,
    }


def test_binary_omnibus_skipped_when_cells_hold_pass_rates():
    from compare_run_stats import build_task_config_table, compare_metric

    table = build_task_config_table(
        _binary_rows(repeats=2),
        task_col="document_name",
        config_cols=("model_name",),
        metrics=(),
        binary_cols=("overall_pass",),
    )
    notes: list[str] = []
    out = compare_metric(
        table,
        metric="overall_pass",
        kind="binary",
        configs=sorted({c for cells in table.values() for c in cells}),
        notes=notes,
        **_compare_kwargs(),
    )
    assert not [r for r in out if r["scope"] == "omnibus"]
    assert any("Cochran" in n for n in notes)


def test_binary_omnibus_runs_on_strictly_binary_cells():
    from compare_run_stats import build_task_config_table, compare_metric

    table = build_task_config_table(
        _binary_rows(repeats=1),
        task_col="document_name",
        config_cols=("model_name",),
        metrics=(),
        binary_cols=("overall_pass",),
    )
    notes: list[str] = []
    out = compare_metric(
        table,
        metric="overall_pass",
        kind="binary",
        configs=sorted({c for cells in table.values() for c in cells}),
        notes=notes,
        **_compare_kwargs(),
    )
    omnibus = [r for r in out if r["scope"] == "omnibus"]
    assert len(omnibus) == 1
    assert omnibus[0]["primary_test"] == "cochran_q"
    assert omnibus[0]["primary_p"] is not None
    assert notes == []


def test_pairwise_rows_report_min_p_possible():
    from compare_run_stats import build_task_config_table, compare_metric

    rows = []
    for task in ("t1", "t2", "t3"):
        rows.append(
            {"document_name": task, "model_name": "m1", "gold_geometry_f1": "0.9"}
        )
        rows.append(
            {"document_name": task, "model_name": "m2", "gold_geometry_f1": "0.5"}
        )
    table = build_task_config_table(
        rows,
        task_col="document_name",
        config_cols=("model_name",),
        metrics=("gold_geometry_f1",),
        binary_cols=(),
    )
    out = compare_metric(
        table,
        metric="gold_geometry_f1",
        kind="metrics",
        configs=["m1", "m2"],
        notes=[],
        **_compare_kwargs(),
    )
    assert len(out) == 1
    # 3 pairs -> exact permutation floor is 2/2^3 = 0.25
    assert out[0]["min_p_possible"] == 0.25
    assert out[0]["n_pairs"] == 3


def test_parse_datetime_formats():
    from datetime import datetime, timezone

    from compare_run_stats import _parse_datetime

    utc = timezone.utc
    assert _parse_datetime("2026-12-26T18:16:34Z") == datetime(
        2026, 12, 26, 18, 16, 34, tzinfo=utc
    )
    # date-only -> midnight UTC
    assert _parse_datetime("2026-12-19") == datetime(2026, 12, 19, tzinfo=utc)
    # naive datetime assumed UTC
    assert _parse_datetime("2026-12-26T18:16:34") == datetime(
        2026, 12, 26, 18, 16, 34, tzinfo=utc
    )
    # offset converted to UTC
    assert _parse_datetime("2026-12-26T19:16:34+01:00") == datetime(
        2026, 12, 26, 18, 16, 34, tzinfo=utc
    )
    assert _parse_datetime("") is None
    assert _parse_datetime(None) is None
    assert _parse_datetime("not-a-date") is None


def test_parse_since_until_date_only_covers_whole_days():
    from datetime import datetime, timezone

    from compare_run_stats import _parse_since_until

    since, until_exclusive = _parse_since_until("2026-12-19", "2026-12-26")
    assert since == datetime(2026, 12, 19, tzinfo=timezone.utc)
    # date-only --until includes all of Dec 26 -> exclusive bound is Dec 27 00:00
    assert until_exclusive == datetime(2026, 12, 27, tzinfo=timezone.utc)


def test_parse_since_until_datetime_is_inclusive():
    from datetime import datetime, timedelta, timezone

    from compare_run_stats import _parse_since_until

    _, until_exclusive = _parse_since_until(None, "2026-12-26T12:00:00Z")
    assert until_exclusive == datetime(
        2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc
    ) + timedelta(microseconds=1)
    since, until_exclusive = _parse_since_until("2026-12-19T00:00:00Z", None)
    assert since == datetime(2026, 12, 19, tzinfo=timezone.utc)
    assert until_exclusive is None
    assert _parse_since_until(None, None) == (None, None)


def test_parse_since_until_rejects_bad_input():
    import pytest
    from compare_run_stats import _parse_since_until

    with pytest.raises(ValueError):
        _parse_since_until("garbage", None)
    with pytest.raises(ValueError):
        _parse_since_until(None, "garbage")
    with pytest.raises(ValueError):
        _parse_since_until("2026-12-26", "2026-12-19")
    with pytest.raises(ValueError):
        _parse_since_until("2026-12-26T12:00:00Z", "2026-12-26T12:00:00Z")


def test_apply_time_filter_counts_and_passthrough():
    from datetime import datetime, timezone

    from compare_run_stats import apply_time_filter

    rows = [
        {"run_timestamp_utc": "2026-12-18T23:59:59Z", "document_name": "before"},
        {"run_timestamp_utc": "2026-12-19T00:00:00Z", "document_name": "start"},
        {"run_timestamp_utc": "2026-12-26T23:59:59Z", "document_name": "end"},
        {"run_timestamp_utc": "2026-12-27T00:00:00Z", "document_name": "after"},
        {"run_timestamp_utc": "", "document_name": "blank"},
        {"run_timestamp_utc": "junk", "document_name": "junk"},
    ]
    since = datetime(2026, 12, 19, tzinfo=timezone.utc)
    until_exclusive = datetime(2026, 12, 27, tzinfo=timezone.utc)
    kept, out_of_window, unparseable = apply_time_filter(
        rows, time_col="run_timestamp_utc", since=since, until_exclusive=until_exclusive
    )
    assert [r["document_name"] for r in kept] == ["start", "end"]
    assert out_of_window == 2  # before + after
    assert unparseable == 2  # blank + junk
    # no bounds -> passthrough
    kept2, oow2, unp2 = apply_time_filter(
        rows, time_col="run_timestamp_utc", since=None, until_exclusive=None
    )
    assert kept2 == rows and oow2 == 0 and unp2 == 0


def test_parse_filter_arg():
    import pytest
    from compare_run_stats import _parse_filter_arg

    assert _parse_filter_arg("run_source=benchmark_agent,agent_gradio") == (
        "run_source",
        ["benchmark_agent", "agent_gradio"],
    )
    assert _parse_filter_arg("pii_method=") == ("pii_method", [""])
    assert _parse_filter_arg(" model_name = m1 ") == ("model_name", ["m1"])
    with pytest.raises(ValueError):
        _parse_filter_arg("run_source")
    with pytest.raises(ValueError):
        _parse_filter_arg("=value")


def test_apply_row_filters_and_or_blank():
    from compare_run_stats import apply_row_filters

    rows = [
        {"run_source": "benchmark_agent", "pii_method": "Local"},
        {"run_source": "agent_gradio", "pii_method": "Local"},
        {"run_source": "main_app", "pii_method": "Local"},
        {"run_source": "benchmark_agent", "pii_method": ""},
        {"run_source": "benchmark_agent", "pii_method": "AWS Comprehend"},
    ]
    # OR within one filter
    kept, n = apply_row_filters(
        rows, {"run_source": ["benchmark_agent", "agent_gradio"]}
    )
    assert n == 1 and len(kept) == 4
    # AND across filters
    kept, n = apply_row_filters(
        rows,
        {"run_source": ["benchmark_agent", "agent_gradio"], "pii_method": ["Local"]},
    )
    assert n == 3 and len(kept) == 2
    # blank value matches blank cells
    kept, n = apply_row_filters(rows, {"pii_method": [""]})
    assert n == 4 and len(kept) == 1
    # no filters -> passthrough
    kept, n = apply_row_filters(rows, {})
    assert kept == rows and n == 0


def _orchestrator_rows() -> list[dict[str, str]]:
    """3 tasks x 2 models x 2 orchestrators, all cells populated."""
    rows = []
    for task in ("t1", "t2", "t3"):
        for model in ("m1", "m2"):
            for orch in ("langgraph", "pi"):
                rows.append(
                    {
                        "document_name": task,
                        "model_name": model,
                        "agent_orchestrator": orch,
                        "gold_geometry_f1": "0.5",
                    }
                )
    return rows


def _run_comparison_kwargs() -> dict:
    return {
        "task_col": "document_name",
        "metrics": ("gold_geometry_f1",),
        "binary_cols": (),
        "configs_filter": None,
        "aggregate": "mean",
        "min_pairs": 3,
        "n_permutations": 1000,
        "n_boot": 100,
        "seed": 42,
        "alpha": 0.05,
        "fdr_scope": "metric",
    }


def test_within_cols_stratifies_pairwise_comparisons():
    from compare_run_stats import run_comparison

    config_cols = ("model_name", "agent_orchestrator")
    # without stratification: C(4 configs, 2) = 6 pairs (incl. cross-model)
    # plus one Friedman omnibus row across all 4 configs
    out_rows, meta = run_comparison(
        _orchestrator_rows(), config_cols=config_cols, **_run_comparison_kwargs()
    )
    assert len(out_rows) == 7
    assert sum(1 for r in out_rows if r["scope"] == "omnibus") == 1
    assert meta["n_config_groups"] == 1
    # stratified by model: only the 2 same-model langgraph-vs-pi pairs
    # (groups of 2 configs -> no omnibus)
    out_rows, meta = run_comparison(
        _orchestrator_rows(),
        config_cols=config_cols,
        within_cols=("model_name",),
        **_run_comparison_kwargs(),
    )
    assert len(out_rows) == 2
    assert all(r["scope"] == "pairwise" for r in out_rows)
    assert meta["n_config_groups"] == 2
    assert meta["within_cols"] == ["model_name"]
    for row in out_rows:
        model_a = row["config_a"].split(" | ")[0]
        model_b = row["config_b"].split(" | ")[0]
        assert model_a == model_b
        assert {row["config_a"].split(" | ")[1], row["config_b"].split(" | ")[1]} == {
            "langgraph",
            "pi",
        }


def test_within_cols_must_be_subset_of_config_cols():
    import pytest
    from compare_run_stats import run_comparison

    with pytest.raises(SystemExit):
        run_comparison(
            _orchestrator_rows(),
            config_cols=("model_name", "agent_orchestrator"),
            within_cols=("pii_method",),
            **_run_comparison_kwargs(),
        )


def test_run_level_reduces_to_paired_test_with_one_run_per_cell():
    from compare_run_stats import (
        build_run_strata,
        permutation_test_p,
        stratified_permutation_p,
    )

    values = {
        ("t1", "A"): 0.9,
        ("t1", "B"): 0.4,
        ("t2", "A"): 0.7,
        ("t2", "B"): 0.7,
        ("t3", "A"): 0.8,
        ("t3", "B"): 0.3,
        ("t4", "A"): 0.6,
        ("t4", "B"): 0.5,
    }
    rows = [
        {"document_name": task, "model_name": cfg, "gold_geometry_f1": str(v)}
        for (task, cfg), v in values.items()
    ]
    strata = build_run_strata(
        rows,
        task_col="document_name",
        config_cols=("model_name",),
        metric="gold_geometry_f1",
        kind="metrics",
        configs=("A", "B"),
    )
    pairs = [(cell["A"], cell["B"]) for cell in strata.values()]
    p_run, method, min_p, obs = stratified_permutation_p(
        pairs, n_permutations=1000, seed=42
    )
    diffs = [0.9 - 0.4, 0.7 - 0.7, 0.8 - 0.3, 0.6 - 0.5]
    p_paired, _ = permutation_test_p(diffs, n_permutations=1000, seed=42)
    assert method == "exact"
    assert p_run == p_paired  # identical assignment space and statistic
    assert abs(obs - sum(diffs) / 4) < 1e-12
    assert min_p == 2.0 / 16


def test_run_level_gains_granularity_with_repeats():
    from compare_run_stats import compare_metric_run_level

    rows = []
    for task in ("t1", "t2", "t3"):
        for i in range(8):
            rows.append(
                {
                    "document_name": task,
                    "model_name": "A",
                    "gold_geometry_f1": str(0.9 + 0.01 * (i % 3)),
                }
            )
            rows.append(
                {
                    "document_name": task,
                    "model_name": "B",
                    "gold_geometry_f1": str(0.1 + 0.01 * (i % 3)),
                }
            )
    out = compare_metric_run_level(
        rows,
        task_col="document_name",
        config_cols=("model_name",),
        metric="gold_geometry_f1",
        kind="metrics",
        configs=("A", "B"),
        min_strata=3,
        n_permutations=2000,
        n_boot=200,
        seed=42,
        alpha=0.05,
        notes=[],
    )
    assert len(out) == 1
    r = out[0]
    assert r["n_pairs"] == 3  # task strata
    assert r["n_runs_a"] == 24 and r["n_runs_b"] == 24
    assert r["primary_test"] == "stratified_permutation_run_level"
    # task-level floor at n=3 would be 0.25; run-level reaches far below 0.05
    assert r["primary_p"] < 0.05
    assert r["min_p_possible"] <= 1.0 / 2001
    assert r["mean_diff"] > 0.7


def test_run_level_blocks_task_confounding():
    from compare_run_stats import compare_metric_run_level

    rows = []
    # Easy task: A has many runs, B few. Hard task: reversed. Raw means are
    # strongly confounded by task mix, but within-task differences are zero.
    for _ in range(10):
        rows.append(
            {"document_name": "easy", "model_name": "A", "gold_geometry_f1": "1.0"}
        )
    for _ in range(2):
        rows.append(
            {"document_name": "easy", "model_name": "B", "gold_geometry_f1": "1.0"}
        )
    for _ in range(2):
        rows.append(
            {"document_name": "hard", "model_name": "A", "gold_geometry_f1": "0.0"}
        )
    for _ in range(10):
        rows.append(
            {"document_name": "hard", "model_name": "B", "gold_geometry_f1": "0.0"}
        )
    out = compare_metric_run_level(
        rows,
        task_col="document_name",
        config_cols=("model_name",),
        metric="gold_geometry_f1",
        kind="metrics",
        configs=("A", "B"),
        min_strata=2,
        n_permutations=1000,
        n_boot=100,
        seed=42,
        alpha=0.05,
        notes=[],
    )
    assert len(out) == 1
    r = out[0]
    assert abs(r["mean_a"] - 10 / 12) < 1e-12  # raw means confounded
    assert abs(r["mean_b"] - 2 / 12) < 1e-12
    assert abs(r["mean_diff"]) < 1e-12  # task-adjusted difference is zero
    assert r["primary_p"] == 1.0


def test_run_level_binary_metrics():
    from compare_run_stats import compare_metric_run_level

    rows = []
    for task in ("t1", "t2", "t3"):
        for _ in range(4):
            rows.append(
                {"document_name": task, "model_name": "A", "overall_pass": "True"}
            )
            rows.append(
                {"document_name": task, "model_name": "B", "overall_pass": "False"}
            )
    out = compare_metric_run_level(
        rows,
        task_col="document_name",
        config_cols=("model_name",),
        metric="overall_pass",
        kind="binary",
        configs=("A", "B"),
        min_strata=3,
        n_permutations=2000,
        n_boot=100,
        seed=42,
        alpha=0.05,
        notes=[],
    )
    assert len(out) == 1
    r = out[0]
    assert r["mean_a"] == 1.0 and r["mean_b"] == 0.0
    assert r["primary_p"] < 0.05


def test_build_run_strata_skips_and_unknown_task():
    from compare_run_stats import build_run_strata

    rows = [
        {"document_name": "t1", "model_name": "A", "gold_geometry_f1": "0.5"},
        {
            "document_name": "t1",
            "model_name": "A",
            "gold_geometry_f1": "0.7",
            "gold_geometry_skipped": "True",
        },
        {"document_name": "t1", "model_name": "A", "gold_geometry_f1": "junk"},
        {"document_name": "", "model_name": "B", "gold_geometry_f1": "0.2"},
        {"document_name": "t2", "model_name": "C", "gold_geometry_f1": "0.9"},
    ]
    strata = build_run_strata(
        rows,
        task_col="document_name",
        config_cols=("model_name",),
        metric="gold_geometry_f1",
        kind="metrics",
        configs=("A", "B"),
    )
    assert strata == {"t1": {"A": [0.5]}, "(unknown)": {"B": [0.2]}}


def test_run_comparison_unit_run_end_to_end():
    from compare_run_stats import run_comparison

    rows = []
    for task in ("t1", "t2", "t3"):
        for cfg in ("A", "B", "C"):
            for i in range(3):
                v = {"A": 0.9, "B": 0.5, "C": 0.1}[cfg] + 0.01 * i
                rows.append(
                    {
                        "document_name": task,
                        "model_name": cfg,
                        "gold_geometry_f1": str(v),
                    }
                )
    out_rows, meta = run_comparison(
        rows,
        task_col="document_name",
        config_cols=("model_name",),
        metrics=("gold_geometry_f1",),
        binary_cols=(),
        configs_filter=None,
        within_cols=(),
        unit="run",
        aggregate="mean",
        min_pairs=3,
        n_permutations=1000,
        n_boot=100,
        seed=42,
        alpha=0.05,
        fdr_scope="metric",
    )
    assert meta["unit"] == "run"
    assert meta["n_tasks"] == 3
    # 3 configs -> 3 pairwise rows, no omnibus, note emitted
    assert len(out_rows) == 3
    assert all(
        r["primary_test"] == "stratified_permutation_run_level" for r in out_rows
    )
    assert all(r["n_runs_a"] == 9 and r["n_runs_b"] == 9 for r in out_rows)
    assert any("omnibus" in n for n in meta["notes"])
    assert all(r["q_value"] is not None for r in out_rows)
    # clear separation -> significant at run level
    assert all(r["primary_p"] < 0.05 for r in out_rows)
