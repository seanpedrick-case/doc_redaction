"""Tests for compare_benchmark_runs (whole-run comparison of benchmark_run_summary.csv)."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from compare_benchmark_runs import (  # noqa: E402
    BASE_COLUMNS,
    DEFAULT_BINARY,
    DEFAULT_CONFIG_COLS,
    DEFAULT_METRICS,
    build_run_table,
    chi2_homogeneity_test,
    compare_metric,
    detect_metric_columns,
    fisher_exact_p,
    kruskal_wallis_test,
    main,
    mannwhitney_p,
    run_comparison,
    unpaired_permutation_test_p,
)


def _row(suite, surface, orchestrator, score, passes, n, skipped=""):
    return {
        "benchmark_suite_id": suite,
        "surface": surface,
        "orchestrator": orchestrator,
        "ocr_method": "Local OCR model",
        "pii_method": "Local",
        "pii_llm_model": "",
        "chosen_local_ocr_model": "paddle",
        "chosen_ocr_model": "",
        "gold_geometry_f1": str(score),
        "gold_geometry_f1__n": "10",
        "gold_geometry_skipped": skipped,
        "overall_pass": str(passes),
        "overall_pass__n": str(n),
        "overall_pass_skipped": "",
    }


def _config(row):
    return " | ".join((row.get(c) or "").strip() or "-" for c in DEFAULT_CONFIG_COLS)


# --------------------------------------------------------------------------- #
# Defaults / detection
# --------------------------------------------------------------------------- #
def test_default_config_cols_include_surface_and_stack():
    for col in (
        "surface",
        "orchestrator",
        "ocr_method",
        "pii_method",
        "chosen_local_ocr_model",
        "chosen_ocr_model",
        "pii_llm_model",
    ):
        assert col in DEFAULT_CONFIG_COLS


def test_default_metrics_and_binary_nonempty_and_not_base_columns():
    assert DEFAULT_METRICS and DEFAULT_BINARY
    assert not set(DEFAULT_METRICS) & set(BASE_COLUMNS)
    assert not set(DEFAULT_BINARY) & set(BASE_COLUMNS)
    assert "gold_geometry_f1" in DEFAULT_METRICS
    assert "overall_pass" in DEFAULT_BINARY


def test_detect_metric_columns_excludes_base_n_skipped_and_binary():
    header = list(BASE_COLUMNS) + [
        "gold_geometry_f1",
        "gold_geometry_f1__n",
        "gold_geometry_skipped",
        "overall_pass",
        "overall_pass__n",
        "task_duration_s",
    ]
    detected = detect_metric_columns(header, DEFAULT_BINARY)
    assert detected == ["gold_geometry_f1", "task_duration_s"]


# --------------------------------------------------------------------------- #
# Table building
# --------------------------------------------------------------------------- #
def test_build_run_table_groups_by_config_and_respects_skipped():
    rows = [
        _row("s1", "agent", "langgraph", 0.9, 1, 10),
        _row("s2", "agent", "langgraph", 0.8, 0, 10),
        _row("s3", "agent", "langgraph", "", 1, 10, skipped="1"),  # skipped score
        _row("s4", "main", "pi", 0.5, 0, 10),
    ]
    table = build_run_table(
        rows,
        config_cols=DEFAULT_CONFIG_COLS,
        metrics=["gold_geometry_f1"],
        binary_cols=["overall_pass"],
    )
    assert len(table) == 2
    agent_cfg = next(c for c in table if c.startswith("agent"))
    main_cfg = next(c for c in table if c.startswith("main"))
    assert len(table[agent_cfg]) == 3
    # skipped row keeps the run but drops the metric value
    vals = [c["metrics"]["gold_geometry_f1"] for c in table[agent_cfg]]
    assert vals.count(None) == 1
    assert sorted(v for v in vals if v is not None) == [0.8, 0.9]
    # binary (ratio, n) pairs preserved
    ratios = sorted(c["binary"]["overall_pass"][0] for c in table[main_cfg])
    assert ratios == [0.0]


def test_build_run_table_drops_out_of_range_binary_values():
    # some appended benchmark rows have shifted columns (e.g. a token count in a
    # pass column) — these must read as missing, not crash Fisher's test
    rows = [
        _row("s1", "agent", "langgraph", 0.9, 352931.0, 3),
        _row("s2", "agent", "langgraph", 0.8, 1, 10),
        _row("s3", "agent", "pi", 0.5, 0, 10),
    ]
    table = build_run_table(
        rows,
        config_cols=DEFAULT_CONFIG_COLS,
        metrics=["gold_geometry_f1"],
        binary_cols=["overall_pass"],
    )
    for cells in table.values():
        for cell in cells:
            v = cell["binary"]["overall_pass"]
            assert v is None or 0.0 <= v[0] <= 1.0
    p, m = fisher_exact_p(5, -1, 0, 10)  # invalid table -> na, no crash
    assert p == 1.0 and m == "na"


def test_config_label_missing_columns_read_as_dash():
    row = {"surface": "agent", "orchestrator": "langgraph"}
    label = _config(row)
    assert label.startswith("agent | langgraph")
    assert "-" in label


# --------------------------------------------------------------------------- #
# Statistical tests
# --------------------------------------------------------------------------- #
def test_unpaired_permutation_exact_known_value():
    # {0,0} vs {1,1}: 6 assignments, 2 with |mean diff| >= 1 -> p = 2/6
    p, method, min_p = unpaired_permutation_test_p(
        [0.0, 0.0], [1.0, 1.0], n_permutations=100, seed=1
    )
    assert method == "exact"
    assert math.isclose(p, 2.0 / 6.0)
    assert math.isclose(min_p, 2.0 / 6.0)


def test_unpaired_permutation_identical_groups_p_one():
    p, method, _ = unpaired_permutation_test_p(
        [1.0, 2.0], [1.0, 2.0], n_permutations=100, seed=1
    )
    assert method == "exact"
    assert p == 1.0


def test_unpaired_permutation_monte_carlo_branch():
    p, method, min_p = unpaired_permutation_test_p(
        [0.0] * 12, [1.0] * 12, n_permutations=500, seed=7, exhaustive_max_total=0
    )
    assert method == "monte_carlo"
    assert 0.0 < p <= 1.0
    assert math.isclose(min_p, 2.0 / math.comb(24, 12))


def test_mannwhitney_separated_groups_significant():
    p, method = mannwhitney_p([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert method in {"scipy", "normal-approx"}
    assert p <= 0.1 + 1e-9  # exact 3v3 fully separated two-sided p = 0.1


def test_fisher_exact_known_values():
    p1, m1 = fisher_exact_p(1, 1, 1, 3)
    assert m1 in {"scipy", "exact_hypergeometric"}
    assert math.isclose(p1, 1.0)
    p2, _ = fisher_exact_p(0, 4, 4, 0)
    assert math.isclose(p2, 2.0 / math.comb(8, 4), rel_tol=1e-9)


def test_kruskal_wallis_omnibus_and_degenerate():
    p, method = kruskal_wallis_test([[0.0, 0.1, 0.2], [0.8, 0.9, 1.0], [0.4, 0.5, 0.6]])
    assert p is not None and p < 0.5
    none_p, none_m = kruskal_wallis_test([[1.0], [2.0]])
    assert none_p is None and none_m == "na"


def test_chi2_homogeneity():
    p, m = chi2_homogeneity_test([(10, 10), (10, 10), (0, 10)])
    assert p is not None and p < 0.05
    p_deg, m_deg = chi2_homogeneity_test([(10, 10), (10, 10), (10, 10)])
    assert p_deg == 1.0 and m_deg == "degenerate"


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _synthetic_rows():
    rows = []
    for i, score in enumerate([0.9, 0.85, 0.95]):
        rows.append(_row(f"a{i}", "agent", "langgraph", score, 1, 10))
    for i, score in enumerate([0.5, 0.55, 0.6]):
        rows.append(_row(f"b{i}", "agent", "pi", score, 0, 10))
    return rows


def test_run_comparison_pairwise_and_fdr():
    rows = _synthetic_rows()
    header = list(rows[0].keys())
    out_rows, meta, table = run_comparison(
        rows,
        header,
        config_cols=DEFAULT_CONFIG_COLS,
        metrics=["gold_geometry_f1"],
        binary_cols=["overall_pass"],
        configs_filter=None,
        min_runs=2,
        n_permutations=1000,
        n_boot=500,
        seed=42,
        alpha=0.05,
        fdr_scope="metric",
    )
    assert meta["n_rows"] == 6 and meta["n_configs"] == 2
    assert meta["missing_metrics_skipped"] == []
    pair = [r for r in out_rows if r["scope"] == "pairwise" and r["kind"] == "metrics"]
    assert len(pair) == 1
    row = pair[0]
    assert row["n_a"] == 3 and row["n_b"] == 3
    assert math.isclose(row["min_p_possible"], 2.0 / math.comb(6, 3))
    assert row["mean_diff"] > 0  # langgraph scores higher
    assert row["primary_test"] == "unpaired_permutation"
    assert row["q_value"] is not None
    bin_row = next(r for r in out_rows if r["kind"] == "binary")
    assert bin_row["primary_test"] == "fisher_exact"
    assert bin_row["passes_a"] == 30 and bin_row["total_a"] == 30
    assert bin_row["passes_b"] == 0 and bin_row["total_b"] == 30
    assert bin_row["p_fisher"] < 0.01


def test_run_comparison_min_runs_gating():
    rows = _synthetic_rows() + [_row("solo", "main", "pi", 0.7, 1, 10)]
    header = list(rows[0].keys())
    out_rows, meta, _ = run_comparison(
        rows,
        header,
        config_cols=DEFAULT_CONFIG_COLS,
        metrics=["gold_geometry_f1"],
        binary_cols=[],
        configs_filter=None,
        min_runs=2,
        n_permutations=100,
        n_boot=100,
        seed=1,
        alpha=0.05,
        fdr_scope="metric",
    )
    # solo config has 1 run -> excluded from pairwise
    assert all(
        r["n_a"] >= 2 and r["n_b"] >= 2 for r in out_rows if r["scope"] == "pairwise"
    )
    assert len([r for r in out_rows if r["scope"] == "pairwise"]) == 1


def test_run_comparison_missing_metric_columns_skipped():
    rows = _synthetic_rows()
    header = list(rows[0].keys())
    _, meta, _ = run_comparison(
        rows,
        header,
        config_cols=DEFAULT_CONFIG_COLS,
        metrics=["gold_geometry_f1", "not_a_column"],
        binary_cols=[],
        configs_filter=None,
        min_runs=2,
        n_permutations=100,
        n_boot=100,
        seed=1,
        alpha=0.05,
        fdr_scope="metric",
    )
    assert meta["missing_metrics_skipped"] == ["not_a_column"]
    assert meta["metrics"] == ["gold_geometry_f1"]


def test_compare_metric_omnibus_for_three_configs():
    rows = _synthetic_rows()
    for i, score in enumerate([0.1, 0.2, 0.15]):
        rows.append(_row(f"c{i}", "main", "langgraph", score, 0, 10))
    list(rows[0].keys())
    table = build_run_table(
        rows,
        config_cols=DEFAULT_CONFIG_COLS,
        metrics=["gold_geometry_f1"],
        binary_cols=[],
    )
    configs = sorted(table)
    out = compare_metric(
        table,
        metric="gold_geometry_f1",
        kind="metrics",
        configs=configs,
        min_runs=2,
        n_permutations=100,
        n_boot=100,
        seed=1,
        alpha=0.05,
    )
    omnibus = [r for r in out if r["scope"] == "omnibus"]
    assert len(omnibus) == 1
    assert omnibus[0]["primary_test"] == "kruskal_wallis"
    assert len([r for r in out if r["scope"] == "pairwise"]) == 3  # 3 choose 2


# --------------------------------------------------------------------------- #
# CLI end-to-end
# --------------------------------------------------------------------------- #
def test_main_writes_outputs(tmp_path):
    csv_path = tmp_path / "benchmark_run_summary.csv"
    rows = _synthetic_rows()
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    out_prefix = tmp_path / "cmp"
    rc = main(
        [
            "--csv",
            str(csv_path),
            "--out",
            str(out_prefix),
            "--n-boot",
            "200",
            "--n-permutations",
            "200",
        ]
    )
    assert rc == 0
    out_csv = out_prefix.with_suffix(".csv")
    out_json = out_prefix.with_suffix(".json")
    assert out_csv.is_file() and out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["meta"]["n_rows"] == 6
    assert any(r["scope"] == "pairwise" for r in data["results"])
    with out_csv.open(newline="", encoding="utf-8") as fh:
        written = list(csv.DictReader(fh))
    assert written and "min_p_possible" in written[0]


def test_main_missing_csv_returns_2(tmp_path):
    rc = main(["--csv", str(tmp_path / "nope.csv"), "--no-write"])
    assert rc == 2
