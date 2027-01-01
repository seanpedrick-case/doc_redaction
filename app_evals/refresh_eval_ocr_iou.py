#!/usr/bin/env python3
"""Back-calculate position-aware OCR scores for past runs.

For every run dir containing ``ocr_gold.json`` under the runs root, recompute
the gold-vs-run OCR word comparison at ``bbox_iou_threshold=0.75`` (write
``ocr_gold_iou75.json``), at text-only matching gated on >= 0.90 gold-box
coverage (write ``ocr_gold_cov90.json``), and at text-only matching gated on
>= 0.90 ink-pixel coverage inside the gold word box (write
``ocr_gold_ink90.json``; needs the source document, resolved from the gold
case manifest or the benchmark case dir). Then rebuild
``eval_run_summary.csv`` and refresh the metric columns of
``benchmark_run_summary.csv`` in place (base columns such as git_commit /
settings are preserved), adding the ``ocr_gold_*_iou75`` / ``ocr_gold_*_cov90``
/ ``ocr_gold_*_ink90`` columns for all historical runs.

Example::

    python app_evals/refresh_eval_ocr_iou.py
    python app_evals/refresh_eval_ocr_iou.py --run-id bench_20261223_211824_2da8380
    python app_evals/refresh_eval_ocr_iou.py --no-rebuild-csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

IOU75_THRESHOLD = 0.75
COV90_THRESHOLD = 0.90
INK90_THRESHOLD = 0.90


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _iter_run_dirs(runs_root: Path, run_id: str | None) -> list[Path]:
    if run_id:
        # run_id may be a bench_* suite dir; refresh every eval run dir inside it.
        base = (runs_root / run_id).resolve()
        if base.is_dir():
            return sorted(base.rglob("ocr_gold.json"))
        return []
    if not runs_root.is_dir():
        return []
    return sorted(runs_root.rglob("ocr_gold.json"))


def _refresh_run_ocr_report(
    ocr_json: Path,
    repo_root: Path,
    out_name: str,
    bbox_iou_threshold: float | None,
    gold_coverage_threshold: float | None,
    ink_coverage_threshold: float | None = None,
) -> dict | None:
    from compare_ocr_words_csvs import compare_ocr_gold_for_run
    from refresh_eval_geometry import _gold_case_from_run, _resolve_gold_case_dir

    run_dir = ocr_json.parent.resolve()
    gold_dir = _resolve_gold_case_dir(repo_root, _gold_case_from_run(run_dir))
    if gold_dir is None:
        report = {
            "skipped": True,
            "skip_reason": "no resolvable gold_case dir",
            "bbox_iou_threshold": bbox_iou_threshold,
            "gold_coverage_threshold": gold_coverage_threshold,
            "ink_coverage_threshold": ink_coverage_threshold,
        }
    else:
        report = compare_ocr_gold_for_run(
            gold_case_dir=gold_dir,
            run_dir=run_dir,
            bbox_iou_threshold=bbox_iou_threshold,
            gold_coverage_threshold=gold_coverage_threshold,
            ink_coverage_threshold=ink_coverage_threshold,
        ).to_dict()
    (run_dir / out_name).write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return report


def refresh_run_ocr_iou75(ocr_json: Path, repo_root: Path) -> dict | None:
    return _refresh_run_ocr_report(
        ocr_json, repo_root, "ocr_gold_iou75.json", IOU75_THRESHOLD, None
    )


def refresh_run_ocr_cov90(ocr_json: Path, repo_root: Path) -> dict | None:
    return _refresh_run_ocr_report(
        ocr_json, repo_root, "ocr_gold_cov90.json", 0, COV90_THRESHOLD
    )


def refresh_run_ocr_ink90(ocr_json: Path, repo_root: Path) -> dict | None:
    return _refresh_run_ocr_report(
        ocr_json, repo_root, "ocr_gold_ink90.json", 0, None, INK90_THRESHOLD
    )


def _refresh_benchmark_run_summary(benchmark_csv: Path, eval_csv: Path) -> int:
    """Recompute metric columns of benchmark_run_summary.csv from eval_run_summary.csv.

    Base/identity columns already on each row are kept; only ``<metric>`` /
    ``<metric>__n`` fields are refreshed, so new columns (e.g. ocr_gold_*_iou75)
    appear for historical runs too.
    """
    from run_benchmark_suite import _normalize_benchmark_surface, _suite_summary_rows

    if not benchmark_csv.is_file() or not eval_csv.is_file():
        return 0
    with benchmark_csv.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    # suite rows keyed by (suite_id, repeat) -> surface -> metric rows
    suite_rows: dict[tuple[str, str], dict[str, dict[str, dict]]] = {}
    for r in rows:
        key = (
            (r.get("benchmark_suite_id") or "").strip(),
            (r.get("repeat") or "1").strip(),
        )
        if not key[0]:
            continue
        agg = _suite_summary_rows(eval_csv, key[0], repeat=int(key[1]))
        surf_map: dict[str, dict[str, dict]] = {}
        for a in agg:
            surf = _normalize_benchmark_surface(str(a.get("surface") or ""))
            if surf:
                surf_map.setdefault(surf, {})[str(a.get("metric") or "")] = a
        suite_rows[key] = surf_map

    # Ensure newer base columns exist on historical rows (blank when the run
    # did not record them).
    for col in ("model_quant", "model_temperature"):
        if col not in fieldnames:
            fieldnames.append(col)
            for r in rows:
                r.setdefault(col, "")

    touched = 0
    for r in rows:
        suite = (r.get("benchmark_suite_id") or "").strip()
        rep = (r.get("repeat") or "1").strip()
        surface = (r.get("surface") or "").strip()
        if not suite or not surface:
            continue
        metrics = suite_rows.get((suite, rep), {}).get(surface)
        if metrics is None:
            continue
        touched += 1
        for metric, a in metrics.items():
            kind = str(a.get("kind") or "")
            value = a.get("true_ratio") if kind == "bool" else a.get("mean")
            r[metric] = "" if value is None else value
            if not metric.endswith("_skipped"):
                r[f"{metric}__n"] = a.get("n") or ""
            for key in (metric, f"{metric}__n"):
                if key not in fieldnames:
                    fieldnames.append(key)

    with benchmark_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return touched


def _build_parser() -> argparse.ArgumentParser:
    repo = _repo_root()
    p = argparse.ArgumentParser(
        description=(
            "Back-fill ocr_gold_iou75.json (word IoU>=0.75), ocr_gold_cov90.json "
            "(>=0.90 gold-box coverage) and ocr_gold_ink90.json (>=0.90 ink-pixel "
            "coverage) and rebuild CSVs."
        )
    )
    p.add_argument(
        "--runs-root",
        type=Path,
        default=repo / "app_evals" / "runs",
        help="Root searched for run dirs containing ocr_gold.json.",
    )
    p.add_argument(
        "--run-id",
        type=str,
        default="",
        help="Refresh only this run/suite dir name under --runs-root.",
    )
    p.add_argument(
        "--csv-out",
        type=Path,
        default=repo / "app_evals" / "outputs" / "eval_run_summary.csv",
        help="Rebuild eval_run_summary.csv to this path.",
    )
    p.add_argument(
        "--benchmark-csv",
        type=Path,
        default=repo / "app_evals" / "outputs" / "benchmark_run_summary.csv",
        help="benchmark_run_summary.csv whose metric columns are refreshed in place.",
    )
    p.add_argument(
        "--no-rebuild-csv",
        action="store_true",
        help="Only write ocr_gold_iou75.json / ocr_gold_cov90.json / ocr_gold_ink90.json per run.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo_root = _repo_root()

    run_dirs = _iter_run_dirs(
        args.runs_root.resolve(), (args.run_id or "").strip() or None
    )
    updated = 0
    skipped = 0
    for ocr_json in run_dirs:
        report = refresh_run_ocr_iou75(ocr_json, repo_root)
        cov90 = refresh_run_ocr_cov90(ocr_json, repo_root)
        ink90 = refresh_run_ocr_ink90(ocr_json, repo_root)
        if report is None or cov90 is None or ink90 is None:
            continue
        if report.get("skipped"):
            skipped += 1
            print(
                f"{ocr_json.parent.name}: skipped ({report.get('skip_reason')})",
                file=sys.stderr,
            )
        else:
            updated += 1
            ink90_txt = (
                f"f1_ink90={ink90.get('f1'):.4f} "
                if not ink90.get("skipped")
                else f"ink90 skipped ({ink90.get('skip_reason')}) "
            )
            print(
                f"{ocr_json.parent.name}: f1_iou75={report.get('f1'):.4f} "
                f"recall={report.get('recall'):.4f} precision={report.get('precision'):.4f} "
                f"f1_cov90={cov90.get('f1'):.4f} recall_cov90={cov90.get('recall'):.4f} "
                f"precision_cov90={cov90.get('precision'):.4f} {ink90_txt}"
            )

    if not args.no_rebuild_csv:
        from eval_run_summary_csv import rebuild_eval_run_summary_csv

        count = rebuild_eval_run_summary_csv(
            search_root=args.runs_root.resolve(),
            dest=args.csv_out.resolve(),
        )
        print(f"Rebuilt {args.csv_out} ({count} rows from eval_summary.json).")
        touched = _refresh_benchmark_run_summary(
            args.benchmark_csv.resolve(), args.csv_out.resolve()
        )
        print(f"Refreshed metric columns on {touched} rows of {args.benchmark_csv}.")

    return 0 if (updated or skipped) else 1


if __name__ == "__main__":
    raise SystemExit(main())
