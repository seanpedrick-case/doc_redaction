#!/usr/bin/env python3
"""Statistically compare whole benchmark runs recorded in ``benchmark_run_summary.csv``.

Companion to ``compare_run_stats.py`` (which compares configs **per task** using the
paired rows of ``eval_run_summary.csv``). This script instead treats each
``benchmark_run_summary.csv`` row — one per benchmark suite x surface — as a single
observation and tests whether run-level aggregates differ between configurations
(--config-cols, default ``surface,orchestrator,ocr_method,pii_method,pii_llm_model,
chosen_local_ocr_model,chosen_ocr_model``). Use it for run-level metrics that have no
per-task counterpart (``task_duration_s``, ``deepeval_judge_duration_s``, token
counts) or when only the run summary exists. Because every suite runs under exactly
one configuration, observations are **unpaired across runs**; when the runs share the
same gold tasks, prefer ``compare_run_stats.py`` for the higher-power paired-by-task
analysis of the same metrics.

Recommended tests (chosen for low n — often 2-5 runs per config — bounded [0,1]
scores with ceiling effects, and binary pass ratios carrying their own ``__n``):

* **Continuous metrics**, two configs:
  - **unpaired permutation (randomization) test** on the mean difference — primary;
    exact enumeration of all C(n1+n2, n1) label assignments when n1+n2 <= 22, Monte
    Carlo otherwise; assumption-free and handles ties;
  - **Mann-Whitney U** (exact via scipy when available, normal approximation
    otherwise) as an alternative rank-based test;
  - **bootstrap percentile CI** of the mean difference (resampling runs within each
    config) plus a probability-of-superiority effect size (P(X>Y) + 0.5 P(X=Y));
  - ``min_p_possible`` reports the smallest two-sided p any sample of these sizes
    could achieve (2 / C(n1+n2, n1)), so you can see when significance is
    mathematically impossible at your n (e.g. 2 vs 2 runs -> p >= 1/3).
* **Continuous metrics, k >= 3 configs**: **Kruskal-Wallis** omnibus (scipy, else
  chi-square approximation on rank sums) + pairwise post-hocs.
* **Binary metrics** (default ``overall_pass``, ``policy_strict_pass``,
  ``pass_strict_from_gate``, ``tool_correctness_pass``, ``task_completion_pass``,
  ``workflow_incomplete``): values are true ratios with a ``<metric>__n`` companion,
  so pass counts are reconstructed per run and pooled per config; two configs use
  **Fisher's exact test** on the pooled 2x2 table, k >= 3 configs use a **chi-square
  test of homogeneity**.
* Each metric is a separate test family; primary p-values are adjusted with
  **Benjamini-Hochberg FDR** within each metric (``--fdr-scope metric``, default) or
  across all tests (``--fdr-scope all``).

Design notes:

* Rows with a truthy ``<metric>_skipped`` column or an unparseable value are dropped
  per metric; each remaining row contributes one observation per config.
* ``--metrics all`` auto-detects numeric columns (excludes the base identity columns,
  ``__n`` companions, ``*_skipped`` columns, and the known binary metrics).
* Columns missing from an older CSV are skipped with a note in the JSON meta.
* scipy is used when available; exact stdlib fallbacks (permutation, Fisher,
  chi-square tail via incomplete gamma) keep the script working without it.

Example::

    python app_evals/compare_benchmark_runs.py \\
      --csv app_evals/outputs/benchmark_run_summary.csv \\
      --config-cols surface,orchestrator,chosen_local_ocr_model \\
      --out app_evals/outputs/benchmark_run_stats_comparison

Writes ``<out>.csv`` and ``<out>.json`` and prints a console table.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

try:  # optional — exact stdlib fallbacks below are used when unavailable
    from scipy import stats as _sp
except Exception:  # pragma: no cover
    _sp = None

from compare_run_stats import (  # noqa: E402  (same directory / sys.path entry)
    _chi2_sf,
    _config_label,
    _fmt,
    _is_truthy,
    _parse_float,
    _rank_block,
    bh_adjust,
    load_rows,
    prob_superiority,
)

_EVAL_DIR = Path(__file__).resolve().parent

#: Identity/config columns written by run_benchmark_suite.py — excluded from
#: auto-detected metrics and never treated as scores.
BASE_COLUMNS: tuple[str, ...] = (
    "benchmark_suite_id",
    "git_commit",
    "app_version",
    "surface",
    "repeat",
    "started_at_utc",
    "finished_at_utc",
    "total_duration_s",
    "exit_code",
    "qa_any_fail",
    "orchestrator",
    "ocr_method",
    "pii_method",
    "pii_llm_model",
    "chosen_local_ocr_model",
    "chosen_ocr_model",
    "pii_method_by_case",
    "doc_redaction_gradio_url",
    "suite_total_duration_s",
)

#: Default config label for benchmark_run_summary.csv rows. ``surface`` is included
#: because the file holds one row per suite x surface (main / agent / harness).
DEFAULT_CONFIG_COLS: tuple[str, ...] = (
    "surface",
    "orchestrator",
    "ocr_method",
    "pii_method",
    "pii_llm_model",
    "chosen_local_ocr_model",
    "chosen_ocr_model",
)

#: Default continuous (mean) metric columns; ``--metrics all`` auto-detects instead.
DEFAULT_METRICS: tuple[str, ...] = (
    "gold_geometry_f1",
    "gold_geometry_recall",
    "gold_geometry_precision",
    "ocr_gold_f1",
    "ocr_gold_recall",
    "ocr_gold_precision",
    "policy_extraction_must_redact_f1",
    "policy_extraction_deny_list_f1",
    "policy_strict_score",
    "tool_correctness_score",
    "task_completion_score",
    "task_duration_s",
    "deepeval_judge_duration_s",
)

#: Default binary (true_ratio + ``__n``) columns.
DEFAULT_BINARY: tuple[str, ...] = (
    "overall_pass",
    "policy_strict_pass",
    "pass_strict_from_gate",
    "tool_correctness_pass",
    "task_completion_pass",
    "workflow_incomplete",
)

#: Exhaustive label-assignment enumeration is used up to this many total runs
#: (C(total, n1) masks); beyond it the test switches to Monte Carlo.
EXHAUSTIVE_PERM_MAX_TOTAL = 22

OUTPUT_COLUMNS = (
    "metric",
    "kind",
    "scope",
    "config_a",
    "config_b",
    "n_a",
    "n_b",
    "mean_a",
    "mean_b",
    "mean_diff",
    "effect_prob_superiority",
    "ci_low",
    "ci_high",
    "p_permutation",
    "p_mannwhitney",
    "p_fisher",
    "passes_a",
    "total_a",
    "passes_b",
    "total_b",
    "omnibus_p",
    "min_p_possible",
    "primary_test",
    "primary_p",
    "q_value",
    "significant_at_alpha",
    "method",
)


# --------------------------------------------------------------------------- #
# Loading / aggregation: rows -> table[config] -> list of run observations
# --------------------------------------------------------------------------- #
def default_csv_path() -> Path:
    custom = (os.environ.get("BENCHMARK_RUN_SUMMARY_CSV_PATH") or "").strip()
    if custom:
        path = Path(custom)
        if not path.is_absolute():
            path = (_EVAL_DIR.parent / custom).resolve()
        return path
    return (_EVAL_DIR / "outputs" / "benchmark_run_summary.csv").resolve()


def detect_metric_columns(
    header: Sequence[str], binary_cols: Sequence[str]
) -> list[str]:
    """Auto-detect continuous metric columns: not a base column, not a ``__n``
    companion, not ``*_skipped``, not a known binary metric."""
    binary = set(binary_cols)
    out = []
    for col in header:
        if col in BASE_COLUMNS or col in binary:
            continue
        if col.endswith("__n") or col.endswith("_skipped"):
            continue
        out.append(col)
    return out


def build_run_table(
    rows: list[dict[str, str]],
    *,
    config_cols: Sequence[str],
    metrics: Sequence[str],
    binary_cols: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    """Group rows by config label; each row is one run observation.

    Cell layout: ``{"suite": str, "metrics": {m: float | None},
    "binary": {b: (ratio, n) | None}}``.
    """
    table: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        config = _config_label(row, config_cols)
        metrics_cell: dict[str, float | None] = {}
        for metric in metrics:
            if _is_truthy(row.get(f"{metric}_skipped")):
                metrics_cell[metric] = None
            else:
                metrics_cell[metric] = _parse_float(row.get(metric))
        binary_cell: dict[str, tuple[float, float] | None] = {}
        for col in binary_cols:
            if _is_truthy(row.get(f"{col}_skipped")):
                binary_cell[col] = None
                continue
            ratio = _parse_float(row.get(col))
            n = _parse_float(row.get(f"{col}__n"))
            # a true_ratio must be in [0, 1] with a positive n; some appended rows
            # have columns shifted (e.g. a token count in a pass column) — treat
            # those as missing rather than crashing the comparison
            if (
                ratio is None
                or n is None
                or not 0.0 <= ratio <= 1.0
                or n <= 0
                or round(ratio * n) > n
            ):
                binary_cell[col] = None
            else:
                binary_cell[col] = (ratio, n)
        table.setdefault(config, []).append(
            {
                "suite": (row.get("benchmark_suite_id") or "").strip(),
                "metrics": metrics_cell,
                "binary": binary_cell,
            }
        )
    return table


def _values(
    table: dict[str, list[dict[str, Any]]], config: str, kind: str, key: str
) -> list[float]:
    out: list[float] = []
    for cell in table.get(config, []):
        v = cell[kind].get(key)
        if kind == "metrics":
            if v is not None:
                out.append(float(v))
        else:
            if v is not None:
                out.append(float(v[0]))
    return out


def _counts(
    table: dict[str, list[dict[str, Any]]], config: str, key: str
) -> tuple[float, float]:
    """Pooled (passes, total) for a binary metric across a config's runs."""
    passes = 0.0
    total = 0.0
    for cell in table.get(config, []):
        v = cell["binary"].get(key)
        if v is None:
            continue
        ratio, n = v
        passes += round(ratio * n)
        total += n
    return passes, total


# --------------------------------------------------------------------------- #
# Statistical tests (stdlib-exact; scipy when available)
# --------------------------------------------------------------------------- #
def _mean_diff(xs: Sequence[float], ys: Sequence[float]) -> float:
    return sum(xs) / len(xs) - sum(ys) / len(ys)


def unpaired_permutation_test_p(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    n_permutations: int,
    seed: int,
    exhaustive_max_total: int = EXHAUSTIVE_PERM_MAX_TOTAL,
) -> tuple[float, str, float]:
    """Two-sample permutation test on the mean difference.

    Exact enumeration of all C(n1+n2, n1) label assignments for small totals;
    otherwise Monte Carlo with the Phipson-Smyth +1 correction. Returns
    ``(p, method, min_p_possible)`` where ``min_p_possible`` is the smallest
    two-sided p achievable at these sample sizes (2 / C(n1+n2, n1)).
    """
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        return 1.0, "na", 1.0
    pooled = list(xs) + list(ys)
    total = n1 + n2
    obs = _mean_diff(xs, ys)
    tol = 1e-9 * max(1.0, abs(obs))
    n_assignments = math.comb(total, n1)
    min_p = 2.0 / n_assignments
    if total <= exhaustive_max_total:
        count = 0
        for idx in itertools.combinations(range(total), n1):
            mask = [False] * total
            for i in idx:
                mask[i] = True
            s_a = sum(pooled[i] for i in range(total) if mask[i])
            s_b = sum(pooled) - s_a
            d = s_a / n1 - s_b / n2
            if abs(d) >= abs(obs) - tol:
                count += 1
        return count / n_assignments, "exact", min_p
    rng = random.Random(seed)
    count = 0
    pooled_sum = sum(pooled)
    for _ in range(n_permutations):
        s_a = 0.0
        for i in rng.sample(range(total), n1):
            s_a += pooled[i]
        d = s_a / n1 - (pooled_sum - s_a) / n2
        if abs(d) >= abs(obs) - tol:
            count += 1
    return (count + 1) / (n_permutations + 1), "monte_carlo", min_p


def mannwhitney_p(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, str]:
    """Two-sided Mann-Whitney U p-value (exact via scipy for small n, else
    normal approximation with tie correction)."""
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        return 1.0, "na"
    if _sp is not None:
        try:
            res = _sp.mannwhitneyu(
                xs,
                ys,
                alternative="two-sided",
                method="exact" if min(n1, n2) <= 8 else "asymptotic",
            )
            return float(res.pvalue), "scipy"
        except Exception:
            pass
    pooled = list(xs) + list(ys)
    ranks = _rank_block(pooled)
    # average rank per distinct value (ties share the average rank)
    value_rank_sum: dict[float, float] = {}
    value_count: dict[float, int] = {}
    for v, r in zip(pooled, ranks):
        value_rank_sum[v] = value_rank_sum.get(v, 0.0) + r
        value_count[v] = value_count.get(v, 0) + 1
    u1 = sum(value_rank_sum[v] / value_count[v] for v in xs) - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    # tie correction
    counts: dict[float, int] = {}
    for v in pooled:
        counts[v] = counts.get(v, 0) + 1
    n = n1 + n2
    tie_term = sum(c**3 - c for c in counts.values())
    sigma = math.sqrt(
        n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)) if n > 1 else 0.0)
    )
    if sigma == 0:
        return 1.0, "degenerate"
    z = (abs(u1 - mu) - 0.5) / sigma
    p = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))
    return min(1.0, p), "normal-approx"


def bootstrap_mean_diff_ci_unpaired(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    n_boot: int,
    seed: int,
    alpha: float,
) -> tuple[float, float]:
    """Percentile bootstrap CI of mean(xs) - mean(ys), resampling runs within
    each config independently."""
    n1, n2 = len(xs), len(ys)
    if n1 == 0 or n2 == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s_a = sum(xs[rng.randrange(n1)] for _ in range(n1))
        s_b = sum(ys[rng.randrange(n2)] for _ in range(n2))
        means.append(s_a / n1 - s_b / n2)
    means.sort()
    lo = means[max(0, int((alpha / 2.0) * n_boot) - 1)]
    hi = means[min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))]
    return lo, hi


def fisher_exact_p(a: float, b: float, c: float, d: float) -> tuple[float, str]:
    """Two-sided Fisher's exact test on the 2x2 table [[a, b], [c, d]]."""
    n = a + b + c + d
    row1 = a + b
    col1 = a + c
    if n <= 0 or min(a, b, c, d) < 0 or a > row1 or col1 > n:
        return 1.0, "na"
    if _sp is not None:
        try:
            return float(_sp.fisher_exact([[a, b], [c, d]])[1]), "scipy"
        except Exception:
            pass

    # X ~ Hypergeometric(N=n, K=row1, draws=col1); P(X=x) = C(row1,x) C(n-row1, col1-x) / C(n, col1)
    def pmf(x: float) -> float:
        return (
            math.comb(int(row1), int(x))
            * math.comb(int(n - row1), int(col1 - x))
            / math.comb(int(n), int(col1))
        )

    lo = max(0.0, col1 - (n - row1))
    hi = min(row1, col1)
    xs = [float(x) for x in range(int(lo), int(hi) + 1)]
    pmfs = [pmf(x) for x in xs]
    threshold = pmf(a)
    return (
        min(1.0, sum(p for p in pmfs if p <= threshold + 1e-12)),
        "exact_hypergeometric",
    )


def kruskal_wallis_test(columns: Sequence[Sequence[float]]) -> tuple[float | None, str]:
    """Kruskal-Wallis omnibus across k >= 3 configs (scipy, else chi-square
    approximation on rank sums)."""
    k = len(columns)
    n = len(columns[0]) if columns else 0
    if k < 3 or n < 2:
        return None, "na"
    if _sp is not None:
        try:
            res = _sp.kruskal(*columns)
            return float(res.pvalue), "scipy"
        except Exception:
            pass
    pooled = sorted((v, j) for j, col in enumerate(columns) for v in col)
    ranks = _rank_block([v for v, _ in pooled])
    rank_sums = [0.0] * k
    for (v, j), r in zip(pooled, ranks):
        rank_sums[j] += r
    total = n * k
    h = 12.0 / (total * (total + 1)) * sum(r * r for r in rank_sums) - 3.0 * (total + 1)
    return _chi2_sf(h, k - 1), "chi2-approx"


def chi2_homogeneity_test(
    counts: Sequence[tuple[float, float]],
) -> tuple[float | None, str]:
    """Chi-square test of homogeneity across k >= 3 configs from (passes, total)
    pairs. Falls back to 1.0 when the table is degenerate."""
    k = len(counts)
    if k < 3:
        return None, "na"
    totals = [t for _, t in counts]
    passes = [p for p, _ in counts]
    grand = sum(totals)
    if grand == 0:
        return 1.0, "degenerate"
    p_hat = sum(passes) / grand
    if p_hat == 0.0 or p_hat == 1.0:
        return 1.0, "degenerate"
    chi2 = 0.0
    for p, t in counts:
        exp_pass = t * p_hat
        exp_fail = t * (1.0 - p_hat)
        chi2 += (p - exp_pass) ** 2 / exp_pass + ((t - p) - exp_fail) ** 2 / exp_fail
    return _chi2_sf(chi2, k - 1), "chi2"


# --------------------------------------------------------------------------- #
# Comparison driver
# --------------------------------------------------------------------------- #
def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _sd(values: Sequence[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    m = sum(values) / n
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def _empty_row(
    metric: str, kind: str, scope: str, config_a: str, config_b: str
) -> dict[str, Any]:
    return {
        "metric": metric,
        "kind": kind,
        "scope": scope,
        "config_a": config_a,
        "config_b": config_b,
        "n_a": 0,
        "n_b": 0,
        "mean_a": None,
        "mean_b": None,
        "mean_diff": None,
        "effect_prob_superiority": None,
        "ci_low": None,
        "ci_high": None,
        "p_permutation": None,
        "p_mannwhitney": None,
        "p_fisher": None,
        "passes_a": None,
        "total_a": None,
        "passes_b": None,
        "total_b": None,
        "omnibus_p": None,
        "min_p_possible": None,
        "primary_test": "",
        "primary_p": None,
        "q_value": None,
        "significant_at_alpha": None,
        "method": "",
    }


def compare_metric(
    table: dict[str, list[dict[str, Any]]],
    *,
    metric: str,
    kind: str,
    configs: Sequence[str],
    min_runs: int,
    n_permutations: int,
    n_boot: int,
    seed: int,
    alpha: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configs = sorted(configs)
    series = {c: _values(table, c, kind, metric) for c in configs}

    # Omnibus across all k configs.
    if len(configs) >= 3:
        usable = [c for c in configs if len(series[c]) >= 1]
        total_n = sum(len(series[c]) for c in usable)
        if len(usable) >= 3 and total_n >= min_runs:
            if kind == "metrics":
                p, method = kruskal_wallis_test([series[c] for c in usable])
                test_name = "kruskal_wallis"
            else:
                counts = [_counts(table, c, metric) for c in usable]
                p, method = chi2_homogeneity_test(counts)
                test_name = "chi2_homogeneity"
            if p is not None:
                row = _empty_row(metric, kind, "omnibus", "ALL_CONFIGS", "")
                row.update(
                    n_a=total_n,
                    omnibus_p=p,
                    primary_test=test_name,
                    primary_p=p,
                    method=method,
                )
                rows.append(row)

    # Pairwise.
    for i, config_a in enumerate(configs):
        for config_b in configs[i + 1 :]:
            xs = series[config_a]
            ys = series[config_b]
            if len(xs) < min_runs or len(ys) < min_runs:
                continue
            row = _empty_row(metric, kind, "pairwise", config_a, config_b)
            row["n_a"] = len(xs)
            row["n_b"] = len(ys)
            row["mean_a"] = _mean(xs)
            row["mean_b"] = _mean(ys)
            row["mean_diff"] = _mean_diff(xs, ys)
            if kind == "metrics":
                p_perm, perm_method, min_p = unpaired_permutation_test_p(
                    xs, ys, n_permutations=n_permutations, seed=seed
                )
                p_mw, mw_method = mannwhitney_p(xs, ys)
                lo, hi = bootstrap_mean_diff_ci_unpaired(
                    xs, ys, n_boot=n_boot, seed=seed, alpha=alpha
                )
                # probability of superiority over all cross pairs
                diffs_xy = [x - y for x in xs for y in ys]
                row.update(
                    effect_prob_superiority=prob_superiority(diffs_xy),
                    ci_low=lo,
                    ci_high=hi,
                    p_permutation=p_perm,
                    p_mannwhitney=p_mw,
                    min_p_possible=min_p,
                    primary_test="unpaired_permutation",
                    primary_p=p_perm,
                    method=f"perm={perm_method};mwu={mw_method}",
                )
            else:
                pa, ta = _counts(table, config_a, metric)
                pb, tb = _counts(table, config_b, metric)
                p_f, f_method = fisher_exact_p(pa, ta - pa, pb, tb - pb)
                p_perm, perm_method, min_p = unpaired_permutation_test_p(
                    xs, ys, n_permutations=n_permutations, seed=seed
                )
                lo, hi = bootstrap_mean_diff_ci_unpaired(
                    xs, ys, n_boot=n_boot, seed=seed, alpha=alpha
                )
                row.update(
                    p_fisher=p_f,
                    passes_a=pa,
                    total_a=ta,
                    passes_b=pb,
                    total_b=tb,
                    ci_low=lo,
                    ci_high=hi,
                    p_permutation=p_perm,
                    min_p_possible=min_p,
                    primary_test="fisher_exact",
                    primary_p=p_f,
                    method=f"fisher={f_method};perm={perm_method}",
                )
            rows.append(row)
    return rows


def run_comparison(
    rows: list[dict[str, str]],
    header: Sequence[str],
    *,
    config_cols: Sequence[str],
    metrics: Sequence[str],
    binary_cols: Sequence[str],
    configs_filter: Sequence[str] | None,
    min_runs: int,
    n_permutations: int,
    n_boot: int,
    seed: int,
    alpha: float,
    fdr_scope: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    missing_metrics = [m for m in metrics if m not in header]
    missing_binary = [b for b in binary_cols if b not in header]
    metrics = [m for m in metrics if m in header]
    binary_cols = [b for b in binary_cols if b in header]

    table = build_run_table(
        rows,
        config_cols=config_cols,
        metrics=metrics,
        binary_cols=binary_cols,
    )
    all_configs = sorted(table)
    if configs_filter:
        wanted = set(configs_filter)
        missing = wanted - set(all_configs)
        all_configs = [c for c in all_configs if c in wanted]
        if missing:
            raise SystemExit(
                f"--configs not found in CSV: {sorted(missing)}\nAvailable: {all_configs}"
            )

    out_rows: list[dict[str, Any]] = []
    for metric in metrics:
        out_rows.extend(
            compare_metric(
                table,
                metric=metric,
                kind="metrics",
                configs=all_configs,
                min_runs=min_runs,
                n_permutations=n_permutations,
                n_boot=n_boot,
                seed=seed,
                alpha=alpha,
            )
        )
    for col in binary_cols:
        out_rows.extend(
            compare_metric(
                table,
                metric=col,
                kind="binary",
                configs=all_configs,
                min_runs=min_runs,
                n_permutations=n_permutations,
                n_boot=n_boot,
                seed=seed,
                alpha=alpha,
            )
        )

    # FDR adjustment on primary p-values.
    if fdr_scope == "all":
        groups: dict[str, list[int]] = {"__all__": list(range(len(out_rows)))}
    else:
        groups = {}
        for idx, row in enumerate(out_rows):
            groups.setdefault(row["metric"], []).append(idx)
    for indices in groups.values():
        pvals = [out_rows[i]["primary_p"] for i in indices]
        qs = bh_adjust(pvals)
        for i, q in zip(indices, qs):
            out_rows[i]["q_value"] = q
            out_rows[i]["significant_at_alpha"] = (
                bool(q is not None and q <= alpha)
                if out_rows[i]["primary_p"] is not None
                else None
            )

    meta = {
        "csv_columns": list(header),
        "task_col": "benchmark_suite_id (one row per suite x surface)",
        "config_cols": list(config_cols),
        "metrics": list(metrics),
        "binary_cols": list(binary_cols),
        "missing_metrics_skipped": missing_metrics,
        "missing_binary_skipped": missing_binary,
        "configs": all_configs,
        "n_rows": len(rows),
        "n_configs": len(all_configs),
        "min_runs": min_runs,
        "alpha": alpha,
        "fdr_scope": fdr_scope,
        "n_permutations": n_permutations,
        "n_boot": n_boot,
        "seed": seed,
        "scipy_available": _sp is not None,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return out_rows, meta, table


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def print_config_summary(
    table: dict[str, list[dict[str, Any]]],
    metrics: Sequence[str],
    binary_cols: Sequence[str],
) -> None:
    print("Per-config run summary (one row of benchmark_run_summary.csv = one run):")
    header = f"{'config':60s} {'runs':>4s}  metric values"
    print(header)
    print("-" * len(header))
    for config in sorted(table):
        cells = table[config]
        parts = []
        for m in metrics:
            vals = [c["metrics"][m] for c in cells if c["metrics"].get(m) is not None]
            if vals:
                sd = _sd(vals)
                parts.append(
                    f"{m}={_fmt(_mean(vals))}"
                    + (f"±{_fmt(sd)}" if sd is not None else "")
                )
        for b in binary_cols:
            p, t = _counts(table, config, b)
            if t:
                parts.append(f"{b}={int(p)}/{int(t)}")
        print(f"{config[:60]:60s} {len(cells):>4d}  {'; '.join(parts)}")
    print()


def print_table(out_rows: list[dict[str, Any]], alpha: float) -> None:
    header = (
        f"{'metric':28s} {'scope':8s} {'config_a':22s} {'config_b':22s} "
        f"{'n_a':>3s} {'n_b':>3s} {'mean_diff':>10s} {'p_perm':>8s} {'p_mw':>8s} "
        f"{'p_fish':>8s} {'min_p':>8s} {'q':>8s} {'sig':>4s}"
    )
    print(header)
    print("-" * len(header))
    for row in out_rows:
        sig = ""
        if row["significant_at_alpha"] is True:
            sig = f"p<{alpha}"
        elif row["significant_at_alpha"] is False:
            sig = "ns"
        print(
            f"{row['metric'][:28]:28s} {row['scope'][:8]:8s} "
            f"{row['config_a'][:22]:22s} {row['config_b'][:22]:22s} "
            f"{row['n_a']:>3d} {row['n_b']:>3d} {_fmt(row['mean_diff'], 4):>10s} "
            f"{_fmt(row['p_permutation']):>8s} {_fmt(row['p_mannwhitney']):>8s} "
            f"{_fmt(row['p_fisher']):>8s} {_fmt(row['min_p_possible']):>8s} "
            f"{_fmt(row['q_value']):>8s} {sig:>4s}"
        )


def write_outputs(
    out_rows: list[dict[str, Any]],
    meta: dict[str, Any],
    out_prefix: Path,
) -> tuple[Path, Path]:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_prefix.with_suffix(".csv")
    json_path = out_prefix.with_suffix(".json")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(OUTPUT_COLUMNS))
        writer.writeheader()
        for row in out_rows:
            writer.writerow({k: row.get(k, "") for k in OUTPUT_COLUMNS})
    json_path.write_text(
        json.dumps({"meta": meta, "results": out_rows}, indent=2), encoding="utf-8"
    )
    return csv_path, json_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _split_csv_arg(raw: str | None, default: Sequence[str]) -> list[str]:
    if raw is None:
        return list(default)
    if raw.strip().lower() == "all":
        return ["all"]
    if not raw.strip():
        return list(default)
    return [part.strip() for part in raw.split(",") if part.strip()]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to benchmark_run_summary.csv (default: $BENCHMARK_RUN_SUMMARY_CSV_PATH or "
        "app_evals/outputs/benchmark_run_summary.csv).",
    )
    p.add_argument(
        "--config-cols",
        default=",".join(DEFAULT_CONFIG_COLS),
        help="Comma-separated columns defining a compared configuration "
        "(default: " + ",".join(DEFAULT_CONFIG_COLS) + ").",
    )
    p.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="Comma-separated continuous metric columns, or 'all' to auto-detect "
        "numeric columns (default: the gold geometry / OCR / policy / DeepEval score "
        "and duration means).",
    )
    p.add_argument(
        "--binary",
        default=",".join(DEFAULT_BINARY),
        help="Comma-separated binary true_ratio columns (default: "
        + ",".join(DEFAULT_BINARY)
        + ").",
    )
    p.add_argument(
        "--configs",
        default=None,
        help="Comma-separated config labels to restrict the comparison to (default: all).",
    )
    p.add_argument(
        "--min-runs",
        type=int,
        default=2,
        help="Minimum runs per config to run a pairwise test (default 2; with 1 vs 1 "
        "the permutation p is always 1.0).",
    )
    p.add_argument(
        "--alpha", type=float, default=0.05, help="Significance level for q-values."
    )
    p.add_argument(
        "--fdr-scope",
        choices=("metric", "all"),
        default="metric",
        help="Benjamini-Hochberg FDR scope: within each metric, or across all tests.",
    )
    p.add_argument(
        "--n-permutations",
        type=int,
        default=10000,
        help="Monte Carlo permutations when total runs > 22.",
    )
    p.add_argument(
        "--n-boot",
        type=int,
        default=10000,
        help="Bootstrap resamples for the CI of the mean diff.",
    )
    p.add_argument(
        "--seed", type=int, default=42, help="RNG seed for Monte Carlo / bootstrap."
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output prefix; writes <out>.csv and <out>.json "
        "(default: app_evals/outputs/benchmark_run_stats_comparison).",
    )
    p.add_argument(
        "--no-write",
        action="store_true",
        help="Print the tables only; do not write CSV/JSON.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    csv_path = (args.csv or default_csv_path()).resolve()
    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}", file=sys.stderr)
        return 2
    config_cols = _split_csv_arg(args.config_cols, DEFAULT_CONFIG_COLS)
    binary_cols = _split_csv_arg(args.binary, DEFAULT_BINARY)
    configs_filter = _split_csv_arg(args.configs, ()) or None
    if args.configs == "":
        configs_filter = None

    rows = load_rows(csv_path)
    header = list(rows[0].keys()) if rows else []
    metrics_arg = _split_csv_arg(args.metrics, DEFAULT_METRICS)
    if metrics_arg == ["all"]:
        metrics = detect_metric_columns(header, binary_cols)
    else:
        metrics = metrics_arg

    out_rows, meta, table = run_comparison(
        rows,
        header,
        config_cols=config_cols,
        metrics=metrics,
        binary_cols=binary_cols,
        configs_filter=configs_filter,
        min_runs=args.min_runs,
        n_permutations=args.n_permutations,
        n_boot=args.n_boot,
        seed=args.seed,
        alpha=args.alpha,
        fdr_scope=args.fdr_scope,
    )
    meta["csv"] = str(csv_path)
    print(
        f"Loaded {meta['n_rows']} run rows, {meta['n_configs']} configs: {meta['configs']}"
    )
    print(
        f"scipy: {'available' if meta['scipy_available'] else 'not available (stdlib exact fallbacks)'}"
    )
    if meta["missing_metrics_skipped"]:
        print(f"metrics not in CSV (skipped): {meta['missing_metrics_skipped']}")
    if meta["missing_binary_skipped"]:
        print(f"binary columns not in CSV (skipped): {meta['missing_binary_skipped']}")
    print()
    if table:
        print_config_summary(table, meta["metrics"], meta["binary_cols"])
    if out_rows:
        print_table(out_rows, args.alpha)
    else:
        print(f"No comparisons met --min-runs {args.min_runs}.")
    if not args.no_write:
        out_prefix = (
            args.out or (_EVAL_DIR / "outputs" / "benchmark_run_stats_comparison")
        ).resolve()
        csv_out, json_out = write_outputs(out_rows, meta, out_prefix)
        print()
        print(f"Wrote {csv_out}")
        print(f"Wrote {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
