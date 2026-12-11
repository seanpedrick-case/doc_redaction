"""Page-slice gold benchmark cases so only the selected pages are scored.

For each gold case with a page range (``page_min``/``page_max`` in
``app_eval_settings.json``; 0/0 = whole document), filter
``ideal_review_file.csv`` and ``ocr_results_with_words.csv`` down to rows whose
``page`` column is inside the range, and stamp the range into ``manifest.json``
(``page_min`` / ``page_max`` / ``page_slice``) so the gold folder itself shows
that only those pages are considered. Idempotent: rerunning changes nothing.
Originals are backed up next to the file as ``<name>.bak`` on first change.

Usage:
    python app_evals/page_slice_gold.py --gold-root app_evals/gold
    python app_evals/page_slice_gold.py --gold-root app_evals/gold --case difficult_ocr_baseline_easy_page --dry-run
    python app_evals/page_slice_gold.py --gold-root app_evals/gold --case my_case --page-min 2 --page-max 3
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

_SLICED_FILES = ("ideal_review_file.csv", "ocr_results_with_words.csv")


def _page_range(case_dir: Path, page_min: int | None, page_max: int | None) -> tuple[int, int]:
    """Effective 1-based page range; (0, 0) means the whole document."""
    if page_min is not None or page_max is not None:
        return (page_min or 0, page_max or 0)
    settings_path = case_dir / "app_eval_settings.json"
    pmin, pmax = 0, 0
    if settings_path.is_file():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
            pmin = int(data.get("page_min") or 0)
            pmax = int(data.get("page_max") or 0)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pmin, pmax = 0, 0
    return pmin, pmax


def _slice_csv(path: Path, pmin: int, pmax: int, dry_run: bool) -> int:
    """Keep only rows whose ``page`` is in [pmin, pmax] (0/0 = keep all).
    Returns the number of rows removed."""
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if "page" not in fieldnames:
        return 0
    if pmin <= 0 and pmax <= 0:
        return 0
    kept = [
        r
        for r in rows
        if not str(r.get("page") or "").strip().isdigit()
        or pmin <= int(r["page"]) <= pmax
    ]
    removed = len(rows) - len(kept)
    if removed and not dry_run:
        if not path.with_suffix(path.suffix + ".bak").exists():
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept)
    return removed


def _stamp_manifest(case_dir: Path, pmin: int, pmax: int, dry_run: bool) -> bool:
    manifest_path = case_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return False
    changed = False
    if int(data.get("page_min") or 0) != pmin:
        data["page_min"] = pmin
        changed = True
    if int(data.get("page_max") or 0) != pmax:
        data["page_max"] = pmax
        changed = True
    if pmin > 0 or pmax > 0:
        if data.get("page_slice") is not True:
            data["page_slice"] = True
            changed = True
    if changed and not dry_run:
        if not manifest_path.with_suffix(".json.bak").exists():
            shutil.copy2(manifest_path, manifest_path.with_suffix(".json.bak"))
        manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return changed


def slice_case(
    case_dir: Path,
    *,
    page_min: int | None = None,
    page_max: int | None = None,
    dry_run: bool = False,
) -> dict[str, int | bool]:
    """Slice one gold case; returns per-file removed-row counts + manifest change."""
    pmin, pmax = _page_range(case_dir, page_min, page_max)
    result: dict[str, int | bool] = {"page_min": pmin, "page_max": pmax}
    for name in _SLICED_FILES:
        result[name] = _slice_csv(case_dir / name, pmin, pmax, dry_run)
    result["manifest_changed"] = _stamp_manifest(case_dir, pmin, pmax, dry_run)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gold-root",
        default=str(Path(__file__).resolve().parent / "gold"),
        help="Gold cases root (default: app_evals/gold).",
    )
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        help="Limit to this case folder name (repeatable). Default: all cases.",
    )
    parser.add_argument("--page-min", type=int, default=None, help="Override page_min.")
    parser.add_argument("--page-max", type=int, default=None, help="Override page_max.")
    parser.add_argument("--dry-run", action="store_true", help="Report only; write nothing.")
    args = parser.parse_args(argv)

    gold_root = Path(args.gold_root).resolve()
    if not gold_root.is_dir():
        print(f"gold root not found: {gold_root}", file=sys.stderr)
        return 2
    case_dirs = (
        [gold_root / c for c in args.cases]
        if args.cases
        else sorted(p for p in gold_root.iterdir() if p.is_dir())
    )
    sliced = 0
    for case_dir in case_dirs:
        if not case_dir.is_dir():
            print(f"  skip {case_dir.name}: not a directory")
            continue
        result = slice_case(
            case_dir,
            page_min=args.page_min,
            page_max=args.page_max,
            dry_run=args.dry_run,
        )
        pmin, pmax = result["page_min"], result["page_max"]
        scope = f"pages {pmin}-{pmax}" if (pmin > 0 or pmax > 0) else "whole document"
        removed = sum(int(result[f]) for f in _SLICED_FILES)
        action = "would slice" if args.dry_run else "sliced"
        print(
            f"  {case_dir.name}: {scope}; removed {removed} row(s)"
            + ("; manifest stamped" if result["manifest_changed"] else "")
            + ("" if removed or result["manifest_changed"] else " (no change)")
        )
        if removed or result["manifest_changed"]:
            sliced += 1
    print(
        f"{'Would update' if args.dry_run else 'Updated'} {sliced} of {len(case_dirs)} case(s)"
        f" under {gold_root}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
