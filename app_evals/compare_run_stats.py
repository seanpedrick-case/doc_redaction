#!/usr/bin/env python3
"""Statistically compare eval runs recorded in ``eval_run_summary.csv``.

Reads the append-only summary CSV written by ``eval_run_summary_csv.py`` (one row
per run), groups rows by task (``--task-col``, default ``document_name``) and by
run configuration (``--config-cols``, default ``run_source,model_name,
agent_orchestrator,ocr_method,chosen_local_ocr_model,chosen_ocr_model,
pii_method,pii_llm_model`` — i.e. run source/surface, orchestrator LLM +
framework for agentic runs, OCR engine, hybrid/VLM OCR model, PII method, and
PII-detector LLM model; any CSV column can be added, e.g. ``git_commit`` or
``app_version``), then tests whether configurations differ significantly on
each metric. Blank values read as ``-`` in the config label; columns absent
from the CSV header are a hard error (typos would otherwise silently collapse
all rows into one config).

Recommended tests (chosen for small-n, paired-by-task, bounded [0,1] scores
with ceiling effects such as many perfect 1.0s):

* **Continuous metrics** (default ``gold_geometry_f1/recall/precision``,
  ``ocr_gold_f1/recall/precision`` plus the position-aware
  ``ocr_gold_f1_iou75``/``ocr_gold_f1_cov90``), two configs:
  - **paired permutation (randomization) test** on the mean per-task difference
    — primary; exact for <= 16 tasks, Monte Carlo otherwise; no distribution
    assumptions and handles ties naturally;
  - **Wilcoxon signed-rank** (exact for small n) and **sign test** (exact
    binomial) as alternatives robust to magnitude outliers;
  - **bootstrap percentile CI** of the mean difference (resampling tasks) plus
    a probability-of-superiority effect size.
* **Continuous metrics, k >= 3 configs**: **Friedman test** per metric with
  post-hoc pairwise tests (all p-values FDR-adjusted within the metric).
* **Binary metrics** (default ``overall_pass``, ``policy_strict_pass``,
  ``task_completion_pass``, ``tool_correctness_pass``):
  **McNemar's exact test** on discordant task pairs (or a paired permutation
  test on pass-rate differences when a task/config has repeated runs);
  **Cochran's Q** for k >= 3 configs, restricted to strictly binary
  (single-run) cells — aggregated pass rates are not valid Cochran's Q input,
  so tasks with repeated runs per config are excluded from the omnibus and a
  note is emitted.
* Each metric is a separate test family; primary p-values are
  adjusted with **Benjamini–Hochberg FDR** within each metric
  (``--fdr-scope metric``, default) or across all tests (``--fdr-scope all``).

Design notes:

* Runs of the same (task, config) are aggregated first (mean for continuous
  metrics, pass-rate for binary) so each task contributes **one paired
  observation per config** — this avoids pseudoreplication from repeated runs.
* Rows with a truthy ``<metric>_skipped`` column or an unparseable score are
  dropped per metric; paired tests use only **complete task pairs** (tasks
  observed under both configs) and report ``n_pairs``.
* Every comparison reports ``min_p_possible`` — the smallest p-value the
  chosen test can return for that sample size (``2/2^n`` for exact tests).
  Comparisons whose ``min_p_possible`` exceeds ``--alpha`` can never be
  significant and trigger a warning; with few gold tasks (e.g. 3) no exact
  paired test can reach alpha=0.05.
* Requested task/config/metric columns are validated against the CSV header;
  unknown columns are a hard error rather than a silent ``-`` collapse.
* ``--exclude-workflow-incomplete`` drops rows whose ``workflow_incomplete``
  flag is truthy, so technical failures (crashes, timeouts) do not count as
  binary quality fails.
* ``--since`` / ``--until`` restrict rows to a UTC window on ``--time-col``
  (default ``run_timestamp_utc``). Date-only values denote whole days
  (``--until 2026-12-26`` includes all of Dec 26); datetime values are
  inclusive. When a window is active, rows with a missing/unparseable
  timestamp are dropped and counted.
* ``--filter COL=V1,V2`` (repeatable) keeps only rows matching every filter;
  comma-separated values are OR'ed within one filter and a blank value matches
  blank cells. Filter columns are validated against the CSV header.
* ``--within-cols`` (must be a subset of ``--config-cols``) stratifies the
  comparison: configs are grouped by those column values and only configs in
  the same group are compared (pairwise tests plus a per-group omnibus), e.g.
  ``--config-cols model_name,agent_orchestrator --within-cols model_name``
  tests langgraph vs pi within each model without confounded cross-model pairs.
* ``--unit run`` treats every CSV row as an independent observation blocked by
  task (stratified permutation test on the mean of within-task mean
  differences, labels shuffled within each task stratum). With one run per
  task x config cell it reduces exactly to the paired test above; with
  repeated runs it gains granularity (the exact floor becomes
  ``2 / product over tasks of C(n_task, n_a_task)`` instead of ``2/2^tasks``).
  Valid only when runs are independent executions, and the claim is limited
  to the fixed task set present in the CSV - it does not generalize to new
  tasks. Run-level omnibus (k >= 3 configs) is not implemented (pairwise
  only); ``--aggregate`` is ignored; ``--min-pairs`` is reinterpreted as the
  minimum number of task strata containing both configs; ``n_runs_a`` /
  ``n_runs_b`` output columns report the run counts behind each comparison.
* Historical rows may label the same model differently (e.g.
  ``llama-cpp/unsloth/X`` vs ``unsloth/X``); labels are used verbatim, so
  normalize upstream or choose a column set that separates them deliberately.
* scipy is used when available (Wilcoxon / Friedman / binomial exact); exact
  stdlib fallbacks (sign test, permutation test, McNemar, chi-square tail via
  incomplete gamma) keep the script working without scipy.

Examples — langgraph vs pi orchestrator comparison over a date window::

    # 1. Overall (pooled) control: config = orchestrator only, all agent
    #    surfaces, Dec 19-26 2026. Every task run under both orchestrators
    #    pairs up regardless of model/OCR/PII stack (confounded when the
    #    stacks differ between orchestrators).
    python app_evals/compare_run_stats.py \\
      --since 2026-12-19 --until 2026-12-26 \\
      --filter run_source=benchmark_agent,agent_gradio,benchmark_harness \\
      --config-cols agent_orchestrator \\
      --exclude-workflow-incomplete \\
      --out app_evals/outputs/run_stats_orchestrator_overall

    # 2. Same-model (intermediate) control: config = model + orchestrator,
    #    stratified by model so only same-model langgraph-vs-pi pairs are
    #    tested (PII/OCR stack still pooled within each model).
    python app_evals/compare_run_stats.py \\
      --since 2026-12-19 --until 2026-12-26 \\
      --filter run_source=benchmark_agent,agent_gradio,benchmark_harness \\
      --config-cols model_name,agent_orchestrator \\
      --within-cols model_name \\
      --exclude-workflow-incomplete \\
      --out app_evals/outputs/run_stats_orchestrator_by_model

    # 3. Full-stack control (finest grain): default config cols; only stacks
    #    run under both orchestrators on the same tasks produce pairs.
    python app_evals/compare_run_stats.py \\
      --since 2026-12-19 --until 2026-12-26 \\
      --filter run_source=benchmark_agent,agent_gradio,benchmark_harness \\
      --exclude-workflow-incomplete \\
      --out app_evals/outputs/run_stats_full_stack

    # 4. Run-level stats on the fixed gold benchmark: every run is an
    #    independent observation blocked by task. Use when runs are
    #    independent executions and the claim is about these specific gold
    #    tasks (with one run per cell this reduces to example 1's test;
    #    repeats add granularity). Pairwise only.
    python app_evals/compare_run_stats.py \\
      --unit run \\
      --since 2026-12-19 --until 2026-12-26 \\
      --filter run_source=benchmark_agent,agent_gradio,benchmark_harness \\
      --config-cols agent_orchestrator \\
      --exclude-workflow-incomplete \\
      --out app_evals/outputs/run_stats_orchestrator_run_level

    # 5. Run-level same-model control: per-model langgraph-vs-pi pairs at run
    #    level (task-blocked), combining the stratification of example 2 with
    #    the granularity of example 4. Add --metrics/--binary to narrow the
    #    output to specific scores.
    python app_evals/compare_run_stats.py \\
      --unit run \\
      --since 2026-12-19 --until 2026-12-26 \\
      --filter run_source=benchmark_agent,agent_gradio,benchmark_harness \\
      --config-cols model_name,agent_orchestrator \\
      --within-cols model_name \\
      --exclude-workflow-incomplete \\
      --out app_evals/outputs/run_stats_orchestrator_by_model_run_level

Without ``--since``/``--until``/``--filter`` every row in the CSV is compared.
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

try:  # optional — exact stdlib fallbacks below are used when unavailable
    from scipy import stats as _sp
except Exception:  # pragma: no cover
    _sp = None

_EVAL_DIR = Path(__file__).resolve().parent

DEFAULT_TASK_COL = "document_name"
#: Timestamp column used by ``--since``/``--until`` (ISO-8601 UTC; the writer
#: emits e.g. ``2026-12-26T18:16:34Z``).
DEFAULT_TIME_COL = "run_timestamp_utc"
#: Run source/surface first (main_app vs benchmark_agent vs agent_gradio rows
#: carry model identity in different columns), then orchestrator LLM +
#: framework (agentic runs), OCR engine label + local OCR engine id,
#: hybrid/VLM OCR model, PII method, and PII-detector LLM model — blank values
#: read as "-" in config labels. (``ocr_method`` is the UI label, identical
#: across local engines, so ``chosen_local_ocr_model`` distinguishes e.g.
#: tesseract vs paddle vs hybrid-paddle-vlm.) Any other CSV column (e.g.
#: ``git_commit``, ``app_version``, ``benchmark_suite_id``) can be appended via
#: ``--config-cols``.
DEFAULT_CONFIG_COLS = (
    "run_source",
    "model_name",
    "agent_orchestrator",
    "ocr_method",
    "chosen_local_ocr_model",
    "chosen_ocr_model",
    "pii_method",
    "pii_llm_model",
)
DEFAULT_METRICS = (
    "gold_geometry_f1",
    "gold_geometry_recall",
    "gold_geometry_precision",
    "ocr_gold_f1",
    "ocr_gold_recall",
    "ocr_gold_precision",
    "ocr_gold_f1_iou75",
    "ocr_gold_f1_cov90",
)
DEFAULT_BINARY = (
    "overall_pass",
    "policy_strict_pass",
    "task_completion_pass",
    "tool_correctness_pass",
)

#: Exhaustive sign-flip enumeration is used up to this many pairs (2^n masks).
EXHAUSTIVE_PERM_MAX_N = 16

#: Cap on distinct label assignments for exact enumeration in run-level
#: (stratified) permutation tests.
RUN_EXACT_CAP = 65536

OUTPUT_COLUMNS = (
    "metric",
    "kind",
    "scope",
    "config_a",
    "config_b",
    "n_pairs",
    "min_p_possible",
    "mean_a",
    "mean_b",
    "mean_diff",
    "effect_prob_superiority",
    "ci_low",
    "ci_high",
    "p_permutation",
    "p_wilcoxon",
    "p_sign",
    "p_mcnemar",
    "discordant_b",
    "discordant_c",
    "omnibus_p",
    "primary_test",
    "primary_p",
    "q_value",
    "significant_at_alpha",
    "method",
    "n_runs_a",
    "n_runs_b",
)


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _is_truthy(raw: str | None) -> bool:
    if not raw:
        return False
    text = raw.strip().lower()
    if text in {"1", "true", "yes", "y", "t", "pass"}:
        return True
    try:  # tolerate "1.0" written by older writers
        return float(text) == 1.0
    except ValueError:
        return False


def _parse_binary(raw: str | None) -> bool | None:
    if raw is None:
        return None
    text = raw.strip().lower()
    if not text:
        return None
    if text in {"1", "true", "yes", "y", "t", "pass"}:
        return True
    if text in {"0", "false", "no", "n", "f", "fail"}:
        return False
    return None


def _config_label(row: dict[str, str], config_cols: Sequence[str]) -> str:
    return " | ".join((row.get(c) or "").strip() or "-" for c in config_cols)


_SKIP_COL_OVERRIDES = {
    # Position-aware OCR coverage families: the writer names the skip column
    # after the family (``ocr_gold_iou75_skipped``), not after each metric, so
    # suffix-stripping alone would compute a non-existent column name.
    "ocr_gold_f1_iou75": "ocr_gold_iou75_skipped",
    "ocr_gold_recall_iou75": "ocr_gold_iou75_skipped",
    "ocr_gold_precision_iou75": "ocr_gold_iou75_skipped",
    "ocr_gold_f1_cov90": "ocr_gold_cov90_skipped",
    "ocr_gold_recall_cov90": "ocr_gold_cov90_skipped",
    "ocr_gold_precision_cov90": "ocr_gold_cov90_skipped",
}


def _skip_col_for(metric: str, row: dict[str, str]) -> str:
    """Skipped-flag column for a metric: ``<metric>_skipped`` when present, else
    an explicit override (iou75/cov90 families), else ``<base>_skipped`` with
    the score suffix stripped (``gold_geometry_f1`` -> ``gold_geometry_skipped``,
    ``ocr_gold_f1`` -> ``ocr_gold_skipped``)."""
    direct = f"{metric}_skipped"
    if direct in row:
        return direct
    override = _SKIP_COL_OVERRIDES.get(metric)
    if override is not None:
        return override
    base = metric
    for suffix in ("_f1", "_recall", "_precision", "_score", "_pass"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return f"{base}_skipped"


def default_csv_path() -> Path:
    custom = (os.environ.get("AGENT_EVAL_RUN_SUMMARY_CSV_PATH") or "").strip()
    if custom:
        path = Path(custom)
        if not path.is_absolute():
            path = (_EVAL_DIR.parent.parent / custom).resolve()
        return path
    return (_EVAL_DIR / "outputs" / "eval_run_summary.csv").resolve()


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _missing_columns(rows: list[dict[str, str]], columns: Sequence[str]) -> list[str]:
    """Requested columns absent from the CSV header.

    Without this check a typo'd column silently reads as ``-`` for every row,
    collapsing all configs into one and producing meaningless comparisons.
    """
    if not rows:
        return list(columns)
    header = set(rows[0].keys())
    return [c for c in columns if c not in header]


# --------------------------------------------------------------------------- #
# Row filtering: --filter / --since / --until
# --------------------------------------------------------------------------- #
def _parse_datetime(raw: str | None) -> datetime | None:
    """Parse an ISO-8601 date/datetime as UTC.

    Accepts ``YYYY-MM-DD`` (midnight UTC), naive datetimes (assumed UTC) and
    ``Z``/offset suffixes. Returns None for blank/unparseable values.
    """
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_since_until(
    since_raw: str | None, until_raw: str | None
) -> tuple[datetime | None, datetime | None]:
    """Parse ``--since``/``--until`` into a half-open UTC window [since, until).

    Date-only values denote whole days: ``--since 2026-12-19`` starts at 00:00
    UTC that day and ``--until 2026-12-26`` ends at 00:00 UTC the following day
    (i.e. all of Dec 26 is included). Datetime values are inclusive at both
    ends (the upper bound moves 1 microsecond past the given instant).
    Raises ValueError on unparseable input or when since >= until.
    """
    since = _parse_datetime(since_raw) if since_raw else None
    until = _parse_datetime(until_raw) if until_raw else None
    if since_raw and since is None:
        raise ValueError(f"unparseable --since value: {since_raw!r}")
    if until_raw and until is None:
        raise ValueError(f"unparseable --until value: {until_raw!r}")
    until_exclusive = until
    until_is_date_only = False
    if until is not None and until_raw:
        text = until_raw.strip()
        until_is_date_only = "T" not in text and " " not in text
        until_exclusive = until + (
            timedelta(days=1) if until_is_date_only else timedelta(microseconds=1)
        )
    if since is not None and until is not None:
        # Date-only --until denotes a whole day, so --since may equal its
        # start; datetime --until is an inclusive instant, so --since must
        # strictly precede it (equal instants would give a 1-microsecond
        # window, almost certainly a mistake).
        limit = until_exclusive if until_is_date_only else until
        if since >= limit:
            raise ValueError(
                f"--since ({since_raw!r}) must be before --until ({until_raw!r})"
            )
    return since, until_exclusive


def _parse_filter_arg(raw: str) -> tuple[str, list[str]]:
    """Parse one ``--filter COL=V1,V2`` argument into (column, values).

    Comma-separated values are OR'ed; a blank value matches blank cells.
    Raises ValueError on a missing ``=`` or empty column name.
    """
    col, sep, values = raw.partition("=")
    col = col.strip()
    if not sep or not col:
        raise ValueError(
            f"invalid --filter {raw!r}: expected COL=V1,V2 "
            "(e.g. run_source=benchmark_agent,agent_gradio)"
        )
    return col, [v.strip() for v in values.split(",")]


def apply_row_filters(
    rows: list[dict[str, str]], filters: dict[str, list[str]]
) -> tuple[list[dict[str, str]], int]:
    """Keep rows matching ALL filters (AND); values within a filter are OR'ed.

    Returns (kept_rows, n_excluded).
    """
    if not filters:
        return rows, 0
    kept: list[dict[str, str]] = []
    for row in rows:
        for col, values in filters.items():
            if (row.get(col) or "").strip() not in values:
                break
        else:
            kept.append(row)
    return kept, len(rows) - len(kept)


def apply_time_filter(
    rows: list[dict[str, str]],
    *,
    time_col: str,
    since: datetime | None,
    until_exclusive: datetime | None,
) -> tuple[list[dict[str, str]], int, int]:
    """Keep rows whose ``time_col`` falls in the half-open [since, until) window.

    Returns (kept_rows, n_out_of_window, n_unparseable_timestamp). Rows with a
    missing/unparseable timestamp are dropped (and counted) whenever a window
    bound is active.
    """
    if since is None and until_exclusive is None:
        return rows, 0, 0
    kept: list[dict[str, str]] = []
    out_of_window = 0
    unparseable = 0
    for row in rows:
        dt = _parse_datetime(row.get(time_col))
        if dt is None:
            unparseable += 1
        elif since is not None and dt < since:
            out_of_window += 1
        elif until_exclusive is not None and dt >= until_exclusive:
            out_of_window += 1
        else:
            kept.append(row)
    return kept, out_of_window, unparseable


# --------------------------------------------------------------------------- #
# Aggregation: rows -> table[task][config]
# --------------------------------------------------------------------------- #
def build_task_config_table(
    rows: list[dict[str, str]],
    *,
    task_col: str,
    config_cols: Sequence[str],
    metrics: Sequence[str],
    binary_cols: Sequence[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Aggregate runs into ``table[task][config]`` with per-metric value lists."""
    table: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        task = (row.get(task_col) or "").strip() or "(unknown)"
        config = _config_label(row, config_cols)
        cell = table.setdefault(task, {}).setdefault(
            config,
            {
                "n_runs": 0,
                "metrics": {m: [] for m in metrics},
                "binary": {b: [] for b in binary_cols},
            },
        )
        cell["n_runs"] += 1
        for metric in metrics:
            if _is_truthy(row.get(_skip_col_for(metric, row))):
                continue
            value = _parse_float(row.get(metric))
            if value is not None:
                cell["metrics"][metric].append(value)
        for col in binary_cols:
            if _is_truthy(row.get(_skip_col_for(col, row))):
                continue
            value = _parse_binary(row.get(col))
            if value is not None:
                cell["binary"][col].append(value)
    return table


def _aggregate(values: Sequence[float], how: str) -> float | None:
    if not values:
        return None
    if how == "median":
        ordered = sorted(values)
        n = len(ordered)
        mid = n // 2
        return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0
    return sum(values) / len(values)


def _config_value(
    cell: dict[str, Any] | None, kind: str, key: str, how: str
) -> float | None:
    if not cell:
        return None
    raw = cell[kind].get(key) or []
    return _aggregate([float(v) for v in raw], how)


def paired_series(
    table: dict[str, dict[str, dict[str, Any]]],
    *,
    kind: str,
    key: str,
    config_a: str,
    config_b: str,
    how: str,
) -> tuple[list[str], list[float], list[float]]:
    """Complete pairs (task, value_a, value_b) across the two configs."""
    tasks: list[str] = []
    va: list[float] = []
    vb: list[float] = []
    for task in sorted(table):
        xa = _config_value(table[task].get(config_a), kind, key, how)
        xb = _config_value(table[task].get(config_b), kind, key, how)
        if xa is None or xb is None:
            continue
        tasks.append(task)
        va.append(xa)
        vb.append(xb)
    return tasks, va, vb


# --------------------------------------------------------------------------- #
# Statistical tests (stdlib-exact; scipy when available)
# --------------------------------------------------------------------------- #
def sign_test_p(diffs: Sequence[float]) -> float:
    """Two-sided exact sign test on non-zero differences (X ~ Bin(n, 0.5))."""
    nonzero = [d for d in diffs if d != 0.0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    k = sum(1 for d in nonzero if d > 0)
    pmf = [math.comb(n, i) / (2.0**n) for i in range(n + 1)]
    p_le = sum(pmf[: k + 1])
    p_ge = sum(pmf[k:])
    return min(1.0, 2.0 * min(p_le, p_ge))


def permutation_test_p(
    diffs: Sequence[float],
    *,
    n_permutations: int,
    seed: int,
    exhaustive_max_n: int = EXHAUSTIVE_PERM_MAX_N,
) -> tuple[float, str]:
    """Paired permutation test on the mean difference (sign-flip randomization).

    Exact enumeration for n <= ``exhaustive_max_n``; otherwise Monte Carlo with
    the Phipson–Smyth +1 correction.
    """
    n = len(diffs)
    if n == 0:
        return 1.0, "na"
    obs = sum(diffs)
    # Tolerance so sums that are mathematically equal to |obs| (e.g. the all-plus
    # mask) are not lost to float summation-order rounding.
    tol = 1e-9 * max(1.0, abs(obs))
    if n <= exhaustive_max_n:
        total = 1 << n
        count = 0
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += diffs[i] if (mask >> i) & 1 else -diffs[i]
            if abs(s) >= abs(obs) - tol:
                count += 1
        return count / total, "exact"
    rng = random.Random(seed)
    count = 0
    for _ in range(n_permutations):
        s = 0.0
        for d in diffs:
            s += d if rng.random() < 0.5 else -d
        if abs(s) >= abs(obs) - tol:
            count += 1
    return (count + 1) / (n_permutations + 1), "monte_carlo"


def _min_p_possible_permutation(
    n_pairs: int, perm_method: str, n_permutations: int
) -> float:
    """Smallest p-value the paired permutation test can return for this n.

    Exact sign-flip enumeration always counts the observed mask and its
    negation, so the floor is ``2/2^n``; Monte Carlo uses the +1 correction
    floor ``1/(n_permutations + 1)``.
    """
    if n_pairs <= 0:
        return 1.0
    if perm_method == "exact":
        return 2.0 / (2.0**n_pairs)
    return 1.0 / (n_permutations + 1)


def bootstrap_mean_diff_ci(
    diffs: Sequence[float],
    *,
    n_boot: int,
    seed: int,
    alpha: float,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean paired difference (resample tasks)."""
    n = len(diffs)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[max(0, int((alpha / 2.0) * n_boot) - 1)]
    hi = means[min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))]
    return lo, hi


def wilcoxon_signed_rank_p(diffs: Sequence[float]) -> tuple[float, str]:
    """Two-sided Wilcoxon signed-rank p-value (zeros dropped)."""
    nz = [d for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0, "na"
    if _sp is not None:
        try:
            res = _sp.wilcoxon(
                nz,
                zero_method="wilcox",
                alternative="two-sided",
                method="exact" if n <= 25 else "approx",
            )
            return float(res.pvalue), "scipy"
        except Exception:
            pass
    # Exact randomization distribution of W+ via DP over doubled ranks (ties -> .5).
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    sorted_abs = [abs(nz[i]) for i in order]
    doubled = [0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_abs[j + 1] == sorted_abs[i]:
            j += 1
        avg_doubled = int(round((i + j + 2)))  # 2 * average rank, integral
        for m in range(i, j + 1):
            doubled[order[m]] = avg_doubled
        i = j + 1
    dist = {0: 1}
    for r in doubled:
        nxt = dict(dist)
        for s, c in dist.items():
            nxt[s + r] = nxt.get(s + r, 0) + c
        dist = nxt
    total = sum(doubled)
    w_obs = sum(r for r, d in zip(doubled, nz) if d > 0)
    mu = total / 2.0
    count = sum(c for s, c in dist.items() if abs(s - mu) >= abs(w_obs - mu))
    return count / (2.0**n), "exact-dp"


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    if _sp is not None:
        try:
            return float(_sp.binomtest(min(b, c), n, 0.5).pvalue)
        except Exception:
            pass
    k = min(b, c)
    pmf = [math.comb(n, i) / (2.0**n) for i in range(n + 1)]
    threshold = pmf[k]
    return min(1.0, sum(p for p in pmf if p <= threshold + 1e-12))


def _chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution (scipy, else incomplete gamma)."""
    if x <= 0:
        return 1.0
    if _sp is not None:
        return float(_sp.chi2.sf(x, df))
    a = df / 2.0
    z = x / 2.0
    if z < a + 1.0:  # series for P(a, z); Q = 1 - P
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(1000):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return min(1.0, max(0.0, 1.0 - p))
    # Lentz continued fraction for Q(a, z)
    tiny = 1e-300
    b = z + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q = math.exp(-z + a * math.log(z) - math.lgamma(a)) * h
    return min(1.0, max(0.0, q))


def _rank_block(values: Sequence[float]) -> list[float]:
    """Average ranks (1-based) within one block, ties handled."""
    k = len(values)
    order = sorted(range(k), key=lambda j: values[j])
    ranks = [0.0] * k
    j = 0
    while j < k:
        l_num = j
        while l_num + 1 < k and values[order[l_num + 1]] == values[order[j]]:
            l_num += 1
        avg = (j + l_num) / 2.0 + 1.0
        for m in range(j, l_num + 1):
            ranks[order[m]] = avg
        j = l_num + 1
    return ranks


def friedman_test(columns: Sequence[Sequence[float]]) -> tuple[float | None, str]:
    """Friedman repeated-measures test across k >= 3 configs (complete blocks)."""
    k = len(columns)
    n = len(columns[0]) if columns else 0
    if k < 3 or n < 2:
        return None, "na"
    if _sp is not None:
        try:
            res = _sp.friedmanchisquare(*columns)
            return float(res.pvalue), "scipy"
        except Exception:
            pass
    rank_sums = [0.0] * k
    for i in range(n):
        ranks = _rank_block([col[i] for col in columns])
        for j in range(k):
            rank_sums[j] += ranks[j]
    q = 12.0 / (n * k * (k + 1)) * sum(r * r for r in rank_sums) - 3.0 * n * (k + 1)
    return _chi2_sf(q, k - 1), "chi2-approx"


def cochran_q_test(columns: Sequence[Sequence[float]]) -> tuple[float | None, str]:
    """Cochran's Q for k >= 3 binary (0/1 or rate) columns over the same tasks."""
    k = len(columns)
    n = len(columns[0]) if columns else 0
    if k < 3 or n < 2:
        return None, "na"
    col_sums = [sum(col) for col in columns]
    row_sums = [sum(columns[j][i] for j in range(k)) for i in range(n)]
    total = sum(col_sums)
    if total == 0 or total == n * k:
        return 1.0, "degenerate"
    denominator = k * total - sum(l_num * l_num for l_num in row_sums)
    if denominator == 0:
        return 1.0, "degenerate"
    q = (k - 1) * (k * sum(g * g for g in col_sums) - total * total) / denominator
    return _chi2_sf(q, k - 1), "chi2-approx"


def prob_superiority(diffs: Sequence[float]) -> float | None:
    """P(diff > 0) + 0.5 * P(diff == 0) — common-language effect size."""
    n = len(diffs)
    if n == 0:
        return None
    wins = sum(1 for d in diffs if d > 0.0)
    ties = sum(1 for d in diffs if d == 0.0)
    return (wins + 0.5 * ties) / n


# --------------------------------------------------------------------------- #
# Multiple-testing adjustment
# --------------------------------------------------------------------------- #
def bh_adjust(pvals: Sequence[float | None]) -> list[float | None]:
    """Benjamini–Hochberg FDR-adjusted q-values (None stays None)."""
    m = len(pvals)
    order = sorted(
        range(m),
        key=lambda i: (pvals[i] is None, pvals[i] if pvals[i] is not None else 0.0),
    )
    adjusted: list[float | None] = [None] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        p = pvals[i]
        if p is None:
            continue
        q = min(1.0, prev, p * m / rank)
        adjusted[i] = q
        prev = q
    return adjusted


# --------------------------------------------------------------------------- #
# Comparison driver
# --------------------------------------------------------------------------- #
def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def compare_metric(
    table: dict[str, dict[str, dict[str, Any]]],
    *,
    metric: str,
    kind: str,
    configs: Sequence[str],
    aggregate: str,
    min_pairs: int,
    n_permutations: int,
    n_boot: int,
    seed: int,
    alpha: float,
    notes: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configs = sorted(configs)

    # Omnibus test across all k configs (complete blocks only).
    if len(configs) >= 3:
        blocks: list[list[float]] = []
        repeated_run_tasks = 0
        for task in sorted(table):
            vals: list[float] = []
            for config in configs:
                cell = table[task].get(config)
                if kind == "binary" and cell is not None and cell.get("n_runs", 0) > 1:
                    # Cochran's Q assumes dichotomous 0/1 responses; cells
                    # aggregated over repeated runs hold pass rates, which are
                    # not valid input — exclude the task from the omnibus.
                    repeated_run_tasks += 1
                    vals = []
                    break
                v = _config_value(cell, kind, metric, aggregate)
                if v is None or (kind == "binary" and v not in (0.0, 1.0)):
                    vals = []
                    break
                vals.append(v)
            if vals:
                blocks.append(vals)
        if kind == "binary" and repeated_run_tasks and len(blocks) < min_pairs:
            notes.append(
                f"{metric}: binary omnibus (Cochran's Q) skipped - "
                f"{repeated_run_tasks} task(s) have repeated runs per config, "
                "so their cells hold pass rates rather than 0/1 responses. "
                "Run single-repeat suites or rely on the pairwise tests."
            )
        if len(blocks) >= min_pairs:
            columns = [[block[j] for block in blocks] for j in range(len(configs))]
            if kind == "metrics":
                p, method = friedman_test(columns)
                test_name = "friedman"
            else:
                p, method = cochran_q_test(columns)
                test_name = "cochran_q"
            if p is not None:
                rows.append(
                    {
                        "metric": metric,
                        "kind": kind,
                        "scope": "omnibus",
                        "config_a": "ALL_CONFIGS",
                        "config_b": "",
                        "n_pairs": len(blocks),
                        "min_p_possible": None,  # asymptotic chi-square: no exact floor
                        "mean_a": None,
                        "mean_b": None,
                        "mean_diff": None,
                        "effect_prob_superiority": None,
                        "ci_low": None,
                        "ci_high": None,
                        "p_permutation": None,
                        "p_wilcoxon": None,
                        "p_sign": None,
                        "p_mcnemar": None,
                        "discordant_b": None,
                        "discordant_c": None,
                        "omnibus_p": p,
                        "primary_test": test_name,
                        "primary_p": p,
                        "q_value": None,
                        "significant_at_alpha": None,
                        "method": method,
                    }
                )

    # Pairwise comparisons.
    for i, config_a in enumerate(configs):
        for config_b in configs[i + 1 :]:
            tasks, va, vb = paired_series(
                table,
                kind=kind,
                key=metric,
                config_a=config_a,
                config_b=config_b,
                how=aggregate,
            )
            if len(tasks) < min_pairs:
                continue
            diffs = [x - y for x, y in zip(va, vb)]
            row: dict[str, Any] = {
                "metric": metric,
                "kind": kind,
                "scope": "pairwise",
                "config_a": config_a,
                "config_b": config_b,
                "n_pairs": len(tasks),
                "min_p_possible": None,
                "mean_a": _mean(va),
                "mean_b": _mean(vb),
                "mean_diff": _mean(diffs),
                "effect_prob_superiority": prob_superiority(diffs),
                "ci_low": None,
                "ci_high": None,
                "p_permutation": None,
                "p_wilcoxon": None,
                "p_sign": None,
                "p_mcnemar": None,
                "discordant_b": None,
                "discordant_c": None,
                "omnibus_p": None,
                "primary_test": "",
                "primary_p": None,
                "q_value": None,
                "significant_at_alpha": None,
                "method": "",
            }
            if kind == "metrics":
                p_perm, perm_method = permutation_test_p(
                    diffs, n_permutations=n_permutations, seed=seed
                )
                p_w, w_method = wilcoxon_signed_rank_p(diffs)
                lo, hi = bootstrap_mean_diff_ci(
                    diffs, n_boot=n_boot, seed=seed, alpha=alpha
                )
                row.update(
                    p_permutation=p_perm,
                    p_wilcoxon=p_w,
                    p_sign=sign_test_p(diffs),
                    ci_low=lo,
                    ci_high=hi,
                    min_p_possible=_min_p_possible_permutation(
                        len(tasks), perm_method, n_permutations
                    ),
                    primary_test="paired_permutation",
                    primary_p=p_perm,
                    method=f"perm={perm_method};wilcoxon={w_method}",
                )
            else:
                row["p_sign"] = sign_test_p(diffs)
                if all(v in (0.0, 1.0) for v in va + vb):
                    b = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
                    c = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
                    p_m = mcnemar_exact_p(b, c)
                    n_discordant = b + c
                    row.update(
                        p_mcnemar=p_m,
                        discordant_b=b,
                        discordant_c=c,
                        min_p_possible=(
                            2.0 / (2.0**n_discordant) if n_discordant else 1.0
                        ),
                        primary_test="mcnemar_exact",
                        primary_p=p_m,
                        method="exact_binomial",
                    )
                else:
                    p_perm, perm_method = permutation_test_p(
                        diffs, n_permutations=n_permutations, seed=seed
                    )
                    lo, hi = bootstrap_mean_diff_ci(
                        diffs, n_boot=n_boot, seed=seed, alpha=alpha
                    )
                    row.update(
                        p_permutation=p_perm,
                        ci_low=lo,
                        ci_high=hi,
                        min_p_possible=_min_p_possible_permutation(
                            len(tasks), perm_method, n_permutations
                        ),
                        primary_test="paired_permutation_on_pass_rate",
                        primary_p=p_perm,
                        method=f"perm={perm_method}",
                    )
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Run-level analysis (--unit run): each CSV row is an independent observation,
# blocked by task. With one run per task x config cell the stratified test
# below reduces exactly to the paired permutation test above.
# --------------------------------------------------------------------------- #
def _run_value(row: dict[str, str], metric: str, kind: str) -> float | None:
    """Per-row value for run-level analysis (None when skipped/unparseable)."""
    if _is_truthy(row.get(_skip_col_for(metric, row))):
        return None
    if kind == "binary":
        parsed = _parse_binary(row.get(metric))
        return None if parsed is None else (1.0 if parsed else 0.0)
    return _parse_float(row.get(metric))


def build_run_strata(
    rows: list[dict[str, str]],
    *,
    task_col: str,
    config_cols: Sequence[str],
    metric: str,
    kind: str,
    configs: Sequence[str],
) -> dict[str, dict[str, list[float]]]:
    """Group run-level observations by task, then config label.

    Returns ``strata[task][config] -> [values]`` for the given config labels.
    """
    wanted = set(configs)
    strata: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        config = _config_label(row, config_cols)
        if config not in wanted:
            continue
        value = _run_value(row, metric, kind)
        if value is None:
            continue
        task = (row.get(task_col) or "").strip() or "(unknown)"
        strata.setdefault(task, {}).setdefault(config, []).append(value)
    return strata


def _stratified_stat(
    pairs: Sequence[tuple[Sequence[float], Sequence[float]]],
) -> float:
    """Mean of within-task mean differences (unweighted across task strata).

    With one run per cell this equals the paired mean difference.
    """
    if not pairs:
        return 0.0
    return sum(sum(a) / len(a) - sum(b) / len(b) for a, b in pairs) / len(pairs)


def stratified_permutation_p(
    pairs: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    n_permutations: int,
    seed: int,
    exact_cap: int = RUN_EXACT_CAP,
) -> tuple[float, str, float, float]:
    """Blocked (by task) permutation test for two configs at run level.

    ``pairs`` holds one ``(values_a, values_b)`` tuple per task stratum where
    both configs have at least one run. Config labels are shuffled within
    each stratum (cell sizes preserved); the statistic is the mean of
    within-task mean differences. Exact enumeration when the number of
    distinct assignments is <= ``exact_cap``, else Monte Carlo with the
    Phipson-Smyth +1 correction.

    Returns ``(p, method, min_p_possible, observed_stat)``.
    """
    if not pairs:
        return 1.0, "na", 1.0, 0.0
    obs = _stratified_stat(pairs)
    tol = 1e-9 * max(1.0, abs(obs))
    total = 1
    for a, b in pairs:
        total *= math.comb(len(a) + len(b), len(a))
    n_strata = len(pairs)
    if total <= exact_cap:
        per_stratum = []
        for a, b in pairs:
            combined = list(a) + list(b)
            n = len(combined)
            na = len(a)
            total_sum = sum(combined)
            sum_a_list = [
                sum(combined[i] for i in combo)
                for combo in itertools.combinations(range(n), na)
            ]
            per_stratum.append((total_sum, n, na, sum_a_list))
        count = 0
        for choice in itertools.product(*[range(len(x[3])) for x in per_stratum]):
            s = 0.0
            for (total_sum, n, na, sum_a_list), ci in zip(per_stratum, choice):
                sa = sum_a_list[ci]
                s += sa / na - (total_sum - sa) / (n - na)
            if abs(s / n_strata) >= abs(obs) - tol:
                count += 1
        # The global label swap maps every assignment to one with the negated
        # statistic, so the two-sided floor is 2/total.
        return count / total, "exact", 2.0 / total, obs
    rng = random.Random(seed)
    count = 0
    for _ in range(n_permutations):
        s = 0.0
        for a, b in pairs:
            combined = list(a) + list(b)
            rng.shuffle(combined)
            na = len(a)
            s += sum(combined[:na]) / na - sum(combined[na:]) / (len(combined) - na)
        if abs(s / n_strata) >= abs(obs) - tol:
            count += 1
    return (
        (count + 1) / (n_permutations + 1),
        "monte_carlo",
        1.0 / (n_permutations + 1),
        obs,
    )


def stratified_bootstrap_ci(
    pairs: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    n_boot: int,
    seed: int,
    alpha: float,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the stratified statistic (resamples runs
    with replacement within each task x config cell)."""
    if not pairs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for a, b in pairs:
            sa = [a[rng.randrange(len(a))] for _ in range(len(a))]
            sb = [b[rng.randrange(len(b))] for _ in range(len(b))]
            s += sum(sa) / len(sa) - sum(sb) / len(sb)
        stats.append(s / len(pairs))
    stats.sort()
    lo = stats[max(0, int((alpha / 2.0) * n_boot) - 1)]
    hi = stats[min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))]
    return lo, hi


def compare_metric_run_level(
    rows: list[dict[str, str]],
    *,
    task_col: str,
    config_cols: Sequence[str],
    metric: str,
    kind: str,
    configs: Sequence[str],
    min_strata: int,
    n_permutations: int,
    n_boot: int,
    seed: int,
    alpha: float,
    notes: list[str],
) -> list[dict[str, Any]]:
    """Run-level pairwise comparisons: stratified permutation test per pair.

    ``n_pairs`` in the output rows holds the number of task strata containing
    both configs; ``n_runs_a``/``n_runs_b`` hold the run counts behind them.
    """
    out_rows: list[dict[str, Any]] = []
    configs = sorted(configs)
    if len(configs) >= 3:
        notes.append(
            f"{metric}: run-level omnibus (k >= 3 configs) is not implemented "
            "- pairwise comparisons only in --unit run mode; use --unit task "
            "for the Friedman/Cochran omnibus."
        )
    strata = build_run_strata(
        rows,
        task_col=task_col,
        config_cols=config_cols,
        metric=metric,
        kind=kind,
        configs=configs,
    )
    for i, config_a in enumerate(configs):
        for config_b in configs[i + 1 :]:
            pairs = []
            for task in sorted(strata):
                cell = strata[task]
                a = cell.get(config_a)
                b = cell.get(config_b)
                if a and b:
                    pairs.append((a, b))
            if len(pairs) < min_strata:
                continue
            p, perm_method, min_p, obs = stratified_permutation_p(
                pairs, n_permutations=n_permutations, seed=seed
            )
            lo, hi = stratified_bootstrap_ci(
                pairs, n_boot=n_boot, seed=seed, alpha=alpha
            )
            va = [v for a, _ in pairs for v in a]
            vb = [v for _, b in pairs for v in b]
            diffs = [sum(a) / len(a) - sum(b) / len(b) for a, b in pairs]
            out_rows.append(
                {
                    "metric": metric,
                    "kind": kind,
                    "scope": "pairwise",
                    "config_a": config_a,
                    "config_b": config_b,
                    "n_pairs": len(pairs),
                    "n_runs_a": len(va),
                    "n_runs_b": len(vb),
                    "min_p_possible": min_p,
                    "mean_a": _mean(va),
                    "mean_b": _mean(vb),
                    "mean_diff": obs,
                    "effect_prob_superiority": prob_superiority(diffs),
                    "ci_low": lo,
                    "ci_high": hi,
                    "p_permutation": p,
                    "p_wilcoxon": None,
                    "p_sign": None,
                    "p_mcnemar": None,
                    "discordant_b": None,
                    "discordant_c": None,
                    "omnibus_p": None,
                    "primary_test": "stratified_permutation_run_level",
                    "primary_p": p,
                    "q_value": None,
                    "significant_at_alpha": None,
                    "method": f"perm={perm_method};unit=run",
                }
            )
    return out_rows


def run_comparison(
    rows: list[dict[str, str]],
    *,
    task_col: str,
    config_cols: Sequence[str],
    metrics: Sequence[str],
    binary_cols: Sequence[str],
    configs_filter: Sequence[str] | None,
    within_cols: Sequence[str] = (),
    unit: str = "task",
    aggregate: str,
    min_pairs: int,
    n_permutations: int,
    n_boot: int,
    seed: int,
    alpha: float,
    fdr_scope: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if unit == "run":
        table = None
        all_configs = sorted({_config_label(r, config_cols) for r in rows})
        n_tasks = len({(r.get(task_col) or "").strip() or "(unknown)" for r in rows})
    else:
        table = build_task_config_table(
            rows,
            task_col=task_col,
            config_cols=config_cols,
            metrics=metrics,
            binary_cols=binary_cols,
        )
        all_configs = sorted({config for cells in table.values() for config in cells})
        n_tasks = len(table)
    if configs_filter:
        wanted = {c for c in configs_filter}
        missing = wanted - set(all_configs)
        all_configs = [c for c in all_configs if c in wanted]
        if missing:
            raise SystemExit(
                f"--configs not found in CSV: {sorted(missing)}\nAvailable: {all_configs}"
            )

    # Optional stratification (--within-cols): group configs by those column
    # values so only configs sharing them are compared (e.g. langgraph vs pi
    # within each model). Within cols must be a subset of config cols so the
    # group key is well-defined by the config label.
    config_groups: list[tuple[str, list[str]]] = [("", list(all_configs))]
    if within_cols:
        not_in_config = [c for c in within_cols if c not in config_cols]
        if not_in_config:
            raise SystemExit(
                "--within-cols must be a subset of --config-cols; "
                f"not in --config-cols: {not_in_config}"
            )
        key_of: dict[str, str] = {}
        for row in rows:
            label = _config_label(row, config_cols)
            key_of.setdefault(label, _config_label(row, within_cols))
        grouped: dict[str, list[str]] = {}
        for config in all_configs:
            grouped.setdefault(key_of.get(config, "-"), []).append(config)
        config_groups = [(key, grouped[key]) for key in sorted(grouped)]

    out_rows: list[dict[str, Any]] = []
    notes: list[str] = []

    def _compare(kind: str, metric: str) -> None:
        for group_key, group_configs in config_groups:
            if unit == "run":
                new_rows = compare_metric_run_level(
                    rows,
                    task_col=task_col,
                    config_cols=config_cols,
                    metric=metric,
                    kind=kind,
                    configs=group_configs,
                    min_strata=min_pairs,
                    n_permutations=n_permutations,
                    n_boot=n_boot,
                    seed=seed,
                    alpha=alpha,
                    notes=notes,
                )
            else:
                assert table is not None
                new_rows = compare_metric(
                    table,
                    metric=metric,
                    kind=kind,
                    configs=group_configs,
                    aggregate=aggregate,
                    min_pairs=min_pairs,
                    n_permutations=n_permutations,
                    n_boot=n_boot,
                    seed=seed,
                    alpha=alpha,
                    notes=notes,
                )
            if group_key:
                for r in new_rows:
                    if r["scope"] == "omnibus":
                        r["config_a"] = f"ALL_CONFIGS[{group_key}]"
            out_rows.extend(new_rows)

    for metric in metrics:
        _compare("metrics", metric)
    for col in binary_cols:
        _compare("binary", col)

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
        "task_col": task_col,
        "config_cols": list(config_cols),
        "metrics": list(metrics),
        "binary_cols": list(binary_cols),
        "configs": all_configs,
        "within_cols": list(within_cols),
        "n_config_groups": len(config_groups),
        "unit": unit,
        "n_tasks": n_tasks,
        "n_rows": len(rows),
        "aggregate": aggregate,
        "min_pairs": min_pairs,
        "alpha": alpha,
        "fdr_scope": fdr_scope,
        "n_permutations": n_permutations,
        "n_boot": n_boot,
        "seed": seed,
        "scipy_available": _sp is not None,
        "notes": notes,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return out_rows, meta


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.{digits}g}"
    return str(value)


def print_table(out_rows: list[dict[str, Any]], alpha: float) -> None:
    header = (
        f"{'metric':28s} {'scope':8s} {'config_a':24s} {'config_b':24s} "
        f"{'n':>3s} {'runs':>9s} {'min_p':>7s} {'mean_diff':>10s} {'p_perm':>8s} {'p_wilc':>8s} "
        f"{'p_sign':>8s} {'p_mcnem':>8s} {'q':>8s} {'sig':>4s}"
    )
    print(header)
    print("-" * len(header))
    for row in out_rows:
        min_p = row.get("min_p_possible")
        runs = ""
        if row.get("n_runs_a") is not None:
            runs = f"{row['n_runs_a']}/{row['n_runs_b']}"
        sig = ""
        if row["significant_at_alpha"] is True:
            sig = f"p<{alpha}"
        elif row["significant_at_alpha"] is False:
            # "np" = not possible: even the best-case p exceeds alpha.
            sig = "np" if (min_p is not None and min_p > alpha) else "ns"
        print(
            f"{row['metric'][:28]:28s} {row['scope'][:8]:8s} "
            f"{row['config_a'][:24]:24s} {row['config_b'][:24]:24s} "
            f"{row['n_pairs']:>3d} {runs:>9s} {_fmt(min_p, 3):>7s} "
            f"{_fmt(row['mean_diff'], 4):>10s} "
            f"{_fmt(row['p_permutation']):>8s} {_fmt(row['p_wilcoxon']):>8s} "
            f"{_fmt(row['p_sign']):>8s} {_fmt(row['p_mcnemar']):>8s} "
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
    if not raw:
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
        help="Path to eval_run_summary.csv (default: $AGENT_EVAL_RUN_SUMMARY_CSV_PATH or "
        "app_evals/outputs/eval_run_summary.csv).",
    )
    p.add_argument(
        "--task-col",
        default=DEFAULT_TASK_COL,
        help="Column identifying the task/gold case.",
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
        help="Comma-separated continuous metric columns (default: the six gold geometry + OCR gold scores).",
    )
    p.add_argument(
        "--binary",
        default=",".join(DEFAULT_BINARY),
        help="Comma-separated binary pass columns (default: overall_pass,policy_strict_pass).",
    )
    p.add_argument(
        "--configs",
        default=None,
        help="Comma-separated config labels to restrict the comparison to (default: all).",
    )
    p.add_argument(
        "--since",
        default=None,
        help="Only include rows at/after this UTC time on --time-col "
        "(YYYY-MM-DD or ISO datetime; date-only means the whole day).",
    )
    p.add_argument(
        "--until",
        default=None,
        help="Only include rows up to this UTC time on --time-col "
        "(YYYY-MM-DD includes the whole day; datetimes are inclusive).",
    )
    p.add_argument(
        "--time-col",
        default=DEFAULT_TIME_COL,
        help="Timestamp column for --since/--until (default: "
        + DEFAULT_TIME_COL
        + ").",
    )
    p.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="COL=V1,V2",
        help="Keep only rows matching this column filter (repeatable; "
        "comma-separated values are OR'ed, repeated filters are AND'ed; a "
        "blank value matches blank cells). E.g. "
        "--filter run_source=benchmark_agent,agent_gradio.",
    )
    p.add_argument(
        "--within-cols",
        default=None,
        help="Comma-separated config columns to stratify by: only configs "
        "sharing these values are compared (must be a subset of --config-cols). "
        "E.g. --config-cols model_name,agent_orchestrator "
        "--within-cols model_name.",
    )
    p.add_argument(
        "--unit",
        choices=("task", "run"),
        default="task",
        help="Analysis unit. 'task' (default): repeated runs of a task x config "
        "cell are aggregated into one paired observation per task. 'run': every "
        "CSV row is an independent observation blocked by task (stratified "
        "permutation test) - valid when runs are independent executions and the "
        "claim is limited to the fixed task set; with one run per cell it "
        "reduces exactly to the task-level paired test. Run-level omnibus "
        "(k >= 3 configs) is not implemented (pairwise only).",
    )
    p.add_argument(
        "--exclude-workflow-incomplete",
        action="store_true",
        help="Drop rows with a truthy workflow_incomplete flag before comparing, "
        "so technical failures (crashes, timeouts) do not count as binary fails.",
    )
    p.add_argument(
        "--aggregate",
        choices=("mean", "median"),
        default="mean",
        help="Aggregate repeated runs of the same (task, config) before pairing.",
    )
    p.add_argument(
        "--min-pairs",
        type=int,
        default=3,
        help="Minimum complete task pairs (task mode) or task strata containing "
        "both configs (run mode) required to run a test.",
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
        help="Monte Carlo permutations when n > 16 pairs.",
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
        "(default: app_evals/outputs/run_stats_comparison).",
    )
    p.add_argument(
        "--no-write",
        action="store_true",
        help="Print the table only; do not write CSV/JSON.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    csv_path = (args.csv or default_csv_path()).resolve()
    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}", file=sys.stderr)
        return 2
    config_cols = _split_csv_arg(args.config_cols, DEFAULT_CONFIG_COLS)
    metrics = _split_csv_arg(args.metrics, DEFAULT_METRICS)
    binary_cols = _split_csv_arg(args.binary, DEFAULT_BINARY)
    configs_filter = _split_csv_arg(args.configs, ()) or None
    within_cols = _split_csv_arg(args.within_cols, ())
    filters: dict[str, list[str]] = {}
    for raw_filter in args.filter:
        try:
            col, values = _parse_filter_arg(raw_filter)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        filters.setdefault(col, []).extend(values)
    try:
        since, until_exclusive = _parse_since_until(args.since, args.until)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    rows = load_rows(csv_path)
    if not rows:
        print(f"CSV has no data rows: {csv_path}", file=sys.stderr)
        return 2
    required_cols = [args.task_col, *config_cols, *metrics, *binary_cols]
    required_cols += list(filters)
    if since is not None or until_exclusive is not None:
        required_cols.append(args.time_col)
    missing = _missing_columns(rows, required_cols)
    if missing:
        print(
            "Requested column(s) not found in CSV header: "
            + ", ".join(missing)
            + "\nAvailable columns: "
            + ", ".join(sorted(rows[0].keys())),
            file=sys.stderr,
        )
        return 2
    excluded_by_filter = 0
    if filters:
        rows, excluded_by_filter = apply_row_filters(rows, filters)
    excluded_out_of_window = 0
    excluded_unparseable_time = 0
    if since is not None or until_exclusive is not None:
        rows, excluded_out_of_window, excluded_unparseable_time = apply_time_filter(
            rows,
            time_col=args.time_col,
            since=since,
            until_exclusive=until_exclusive,
        )
    if not rows:
        print("No rows remain after --filter/--since/--until.", file=sys.stderr)
        return 2
    excluded_incomplete = 0
    if args.exclude_workflow_incomplete:
        before = len(rows)
        rows = [r for r in rows if not _is_truthy(r.get("workflow_incomplete"))]
        excluded_incomplete = before - len(rows)
    out_rows, meta = run_comparison(
        rows,
        task_col=args.task_col,
        config_cols=config_cols,
        metrics=metrics,
        binary_cols=binary_cols,
        configs_filter=configs_filter,
        within_cols=within_cols,
        unit=args.unit,
        aggregate=args.aggregate,
        min_pairs=args.min_pairs,
        n_permutations=args.n_permutations,
        n_boot=args.n_boot,
        seed=args.seed,
        alpha=args.alpha,
        fdr_scope=args.fdr_scope,
    )
    meta["csv"] = str(csv_path)
    meta["excluded_workflow_incomplete_rows"] = excluded_incomplete
    meta["filters"] = filters
    meta["excluded_by_filter_rows"] = excluded_by_filter
    meta["since"] = args.since
    meta["until"] = args.until
    meta["time_col"] = args.time_col
    meta["excluded_out_of_window_rows"] = excluded_out_of_window
    meta["excluded_unparseable_timestamp_rows"] = excluded_unparseable_time
    print(
        f"Loaded {meta['n_rows']} rows, {meta['n_tasks']} tasks, configs: {meta['configs']}"
    )
    if excluded_by_filter:
        print(f"Excluded {excluded_by_filter} row(s) by --filter.")
    if excluded_out_of_window or excluded_unparseable_time:
        print(
            f"Excluded {excluded_out_of_window} row(s) outside the "
            f"--since/--until window on {args.time_col} and "
            f"{excluded_unparseable_time} row(s) with a missing/unparseable "
            "timestamp."
        )
    if excluded_incomplete:
        print(f"Excluded {excluded_incomplete} workflow_incomplete row(s).")
    print(
        f"scipy: {'available' if meta['scipy_available'] else 'not available (stdlib exact fallbacks)'}"
    )
    print()
    if out_rows:
        print_table(out_rows, args.alpha)
        underpowered = [
            r
            for r in out_rows
            if r.get("min_p_possible") is not None and r["min_p_possible"] > args.alpha
        ]
        if underpowered:
            print()
            print(
                f"WARNING: {len(underpowered)} comparison(s) cannot reach "
                f"alpha={args.alpha} (min possible p exceeds alpha - see min_p "
                "column, 'np' rows). Add gold tasks or single-run repeats; "
                "with 3 tasks the exact paired floor is p=0.25.",
                file=sys.stderr,
            )
    else:
        print("No comparisons met --min-pairs.")
    for note in meta.get("notes", []):
        print(f"NOTE: {note}", file=sys.stderr)
    if not args.no_write:
        out_prefix = (
            args.out or (_EVAL_DIR / "outputs" / "run_stats_comparison")
        ).resolve()
        csv_out, json_out = write_outputs(out_rows, meta, out_prefix)
        print()
        print(f"Wrote {csv_out}")
        print(f"Wrote {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
