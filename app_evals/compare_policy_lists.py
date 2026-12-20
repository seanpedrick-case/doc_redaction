#!/usr/bin/env python3
"""Compare gold vs agent policy phrase lists (must_redact / must_not_redact / deny_list).

Scores **policy extraction**: did the agent derive the right phrases from free-text
instructions? Separate from box-coverage ([`run_policy_gate.py`](run_policy_gate.py)).

Observed lists usually come from recorded tool args::

    {
      "tool_calls": [
        {"tool": "doc_redact", "args": {"deny_list": ["Alice"]}},
        {"tool": "verify_coverage", "args": {"must_redact": ["Alice"], "must_not_redact": ["Council"]}}
      ]
    }

Example::

    python app_evals/compare_policy_lists.py \\
      --gold app_evals/gold/example_smoke \\
      --observed app_evals/gold/example_smoke/tool_args.json \\
      --min-must-redact-recall 0.9
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


def normalize_phrase(raw: str) -> str:
    """Normalize a policy phrase for set comparison."""
    text = (raw or "").strip()
    if not text:
        return ""
    # Drop surrounding quotes; collapse whitespace; casefold.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    # Unescape common trivial regex spaces so Alice\s+Example ≈ alice example
    text = text.replace(r"\s+", " ")
    text = re.sub(r"\s+", " ", text)
    return text.casefold()


def load_phrase_file(path: Path | None) -> list[str]:
    if path is None or not path.is_file():
        return []
    out: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        out.append(line)
    return out


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        # Pipe-separated single string (tool parity).
        if "|" in text and "\n" not in text:
            return [p.strip() for p in text.split("|") if p.strip()]
        return [text]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(_as_str_list(item))
        return out
    return [str(value)]


def load_observed_tool_args(path: Path) -> dict[str, Any]:
    """Load a tool-args JSON recording (dict with tool_calls or top-level lists)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Observed tool args must be a JSON object: {path}")
    return data


_POLICY_COMMAND_HINTS = ("verify_redaction_coverage", "doc_redact", "redact_document")


def _scan_balanced_json(text: str, start: int) -> str | None:
    """Return the balanced ``{...}`` block starting at ``text[start]``, else None."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _strip_matching_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        return text[1:-1]
    return text


def extract_lists_from_command(command: str) -> dict[str, Any]:
    """
    Pull policy lists from a shell command (Pi ``bash`` tool calls).

    Pi agents invoke coverage/redaction through the shell rather than structured
    tools, per the repo skills. Handles the two recorded forms:
      - curl JSON bodies (``-d '{...}'`` / ``--data``) posted to
        ``/agent/verify_redaction_coverage`` or doc_redact endpoints
      - CLI flags ``--must-redact`` / ``--must-not-redact`` (repeatable) on
        ``tools/verify_redaction_coverage.py``

    Returns must_redact / must_not_redact / deny_list lists plus a ``kind`` hint
    ("verify" | "doc_redact" | None).
    """
    result: dict[str, Any] = {
        "must_redact": [],
        "must_not_redact": [],
        "deny_list": [],
        "kind": None,
    }
    if not command or not any(hint in command for hint in _POLICY_COMMAND_HINTS):
        return result
    result["kind"] = (
        "verify" if "verify_redaction_coverage" in command else "doc_redact"
    )

    # curl --data JSON request bodies.
    for match in re.finditer(
        r"(?<![\w-])(?:-d|--data(?:-raw|-binary)?|--json)(?![\w-])\s*['\"]?", command
    ):
        i = match.end()
        while i < len(command) and command[i] in " \t":
            i += 1
        block = _scan_balanced_json(command, i)
        if block is None:
            continue
        try:
            body = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(body, dict):
            continue
        result["must_redact"].extend(_as_str_list(body.get("must_redact")))
        result["must_not_redact"].extend(_as_str_list(body.get("must_not_redact")))
        result["deny_list"].extend(
            _as_str_list(body.get("deny_list") or body.get("deny"))
        )

    # CLI inline flags (repeatable, optionally quoted).
    for flag, key in (
        ("--must-not-redact", "must_not_redact"),
        ("--must-redact", "must_redact"),
    ):
        pattern = re.escape(flag) + r"(?![\w-])\s+('[^']*'|\"[^\"]*\"|\S+)"
        for match in re.finditer(pattern, command):
            value = _strip_matching_quotes(match.group(1))
            result[key].extend(_as_str_list(value))
    return result


# Redaction operations a Pi agent invokes indirectly through its native tools
# (bash curl/CLI calls, or helper scripts it writes and then runs). Maps
# operation-name hints found in command text or script content to the redaction
# tool name that tool-correctness scoring expects.
_PI_OPERATION_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("verify_coverage", ("verify_redaction_coverage", "verify_coverage")),
    ("review_apply", ("apply_review_redactions", "review_apply")),
    ("doc_redact", ("call_doc_redact", "doc_redact", "redact_document", "cli_redact")),
    ("find_duplicate_pages", ("find_duplicate_pages",)),
    ("find_duplicate_tabular", ("find_duplicate_tabular",)),
    ("summarise_document", ("summarise_document", "pdf_summarise")),
    ("combine_review_csvs", ("combine_review_csvs",)),
    ("combine_review_pdfs", ("combine_review_pdfs",)),
    ("word_level_ocr_text_search", ("word_level_ocr_text_search",)),
    ("tabular_redact", ("tabular_redact",)),
    ("redact_data", ("redact_data",)),
    ("preview_boxes", ("preview_boxes",)),
    ("agentic_redact", ("agentic_redact",)),
    ("load_and_prepare_documents_or_data", ("load_and_prepare_documents_or_data",)),
    (
        "page_redaction_review_image",
        ("page_redaction_review_image", "export_review_redaction_overlay"),
    ),
    (
        "page_ocr_review_image",
        ("page_ocr_review_image", "export_review_page_ocr_visualisation"),
    ),
)


def _redaction_ops_in_text(text: str) -> list[str]:
    """Redaction tool names whose operation hints appear in ``text``.

    Hints match on word boundaries so names like ``DOC_REDACTION_GRADIO_URL``
    don't false-positive as a ``doc_redact`` invocation.
    """
    lowered = (text or "").lower()
    found: list[str] = []
    for tool_name, hints in _PI_OPERATION_HINTS:
        for hint in hints:
            # Underscore-tolerant left boundary (matches run_doc_redact.py)
            # but a word-character right boundary, so DOC_REDACTION_GRADIO_URL
            # still doesn't false-positive as doc_redact.
            if re.search(r"(?<![a-z0-9])" + re.escape(hint) + r"(?![\w])", lowered):
                found.append(tool_name)
                break
    return found


def expand_pi_native_tool_calls(calls: Any) -> list[dict[str, Any]]:
    """Expand Pi native tool calls with the redaction tools they invoke.

    Pi agents drive the redaction app through native ``bash``/``write``/``read``
    calls (curl to ``/agent`` endpoints, ``cli_redact.py``, or helper scripts
    they write and then run), so recorded tool names never match the redaction
    tool names tool-correctness scoring expects. Returns the original calls
    plus synthetic mapped calls (``mapped_from`` marks the native tool);
    LangGraph-style recordings pass through unchanged. Policy-list extraction
    keeps reading the original calls, so nothing double-counts there.
    """
    if not isinstance(calls, list):
        return []
    # Script content written earlier in the session, keyed by basename, so a
    # `python run_initial.py` bash call can be correlated with what the script
    # actually does (e.g. call_doc_redact, api_name="/review_apply").
    written_scripts: dict[str, str] = {}
    for call in calls:
        if not isinstance(call, dict):
            continue
        if str(call.get("tool") or call.get("name") or "").strip().lower() != "write":
            continue
        args = call.get("args")
        if not isinstance(args, dict):
            continue
        path = str(args.get("path") or "").replace("\\", "/")
        content = args.get("content")
        if path and isinstance(content, str):
            written_scripts[path.rsplit("/", 1)[-1]] = content

    expanded: list[dict[str, Any]] = list(calls)
    for call in calls:
        if not isinstance(call, dict):
            continue
        tool = str(call.get("tool") or call.get("name") or "").strip()
        args = call.get("args")
        args = args if isinstance(args, dict) else {}
        native = tool.lower()
        mapped: list[str] = []
        if native == "bash":
            command = str(args.get("command") or "")
            if "<<" in command:
                # Heredoc: the body is executed code (e.g. `python - << 'PY'`
                # with httpx/curl calls inside), so scan the whole command.
                mapped.extend(_redaction_ops_in_text(command))
                if re.search(r"\bpython[\w.]*\s+-\s*<<", command, re.IGNORECASE):
                    mapped.append("run_workspace_python_script")
            else:
                # Only execution segments count: `ls`/`sed`/`cat` of a tool
                # script path is an existence check, not an invocation.
                # Segments may carry env-var prefixes (KEY=value, export),
                # `timeout N`, or absolute interpreter paths.
                for segment in re.split(r";|&&|\|\||\||\n", command):
                    seg = segment.strip()
                    if not seg or "--help" in seg:
                        continue
                    if not re.match(
                        r"^(?:(?:export\s+)?[\w]+=\S*\s+)*(?:timeout\s+\d+\s+)?"
                        r"(?:\S*[/\\])?(?:python[\w.]*|py|curl)\b",
                        seg,
                        re.IGNORECASE,
                    ):
                        continue
                    mapped.extend(_redaction_ops_in_text(seg))
                    for fname, content in written_scripts.items():
                        if re.search(
                            r"(?<![\w.-])" + re.escape(fname) + r"(?![\w])", seg
                        ):
                            mapped.extend(_redaction_ops_in_text(content))
                    if re.search(r"\bpython[\w.]*\s+\S+\.py\b", seg, re.IGNORECASE):
                        mapped.append("run_workspace_python_script")
            if not mapped and re.search(r"(^|[\s;&|])(ls|dir|find)(\s|$)", command):
                mapped.append("list_workspace_files")
        elif native == "write":
            mapped.append("write_workspace_text")
        elif native == "read":
            path = str(args.get("path") or "").replace("\\", "/")
            if ".pi/skills/" not in path and not path.endswith("SKILL.md"):
                mapped.append("read_workspace_text")
        for name in dict.fromkeys(mapped):
            if name and name != tool:
                expanded.append({"tool": name, "args": args, "mapped_from": tool})
    return expanded


def extract_lists_from_tool_calls(
    payload: dict[str, Any],
    *,
    aggregate: str = "union",
) -> dict[str, list[str]]:
    """
    Pull must_redact / must_not_redact / deny_list from recorded tool calls.

    Structured app-tool calls (LangGraph) are read from ``args``; Pi ``bash``
    calls are parsed for curl JSON bodies and CLI flags via
    :func:`extract_lists_from_command`.

    ``aggregate``:
      - ``union`` — merge all matching tool calls (default)
      - ``last`` — last verify_coverage (must_*) / last doc_redact (deny_list);
        shell commands only update ``last`` when they carry non-empty lists
    """
    calls = payload.get("tool_calls")
    if calls is None and any(
        k in payload for k in ("must_redact", "must_not_redact", "deny_list")
    ):
        return {
            "must_redact": _as_str_list(payload.get("must_redact")),
            "must_not_redact": _as_str_list(payload.get("must_not_redact")),
            "deny_list": _as_str_list(payload.get("deny_list")),
        }
    if not isinstance(calls, list):
        return {"must_redact": [], "must_not_redact": [], "deny_list": []}

    must_redact: list[str] = []
    must_not: list[str] = []
    deny: list[str] = []
    last_must: list[str] = []
    last_must_not: list[str] = []
    last_deny: list[str] = []

    for call in calls:
        if not isinstance(call, dict):
            continue
        name = str(call.get("tool") or call.get("name") or "").strip().lower()
        args = call.get("args") if isinstance(call.get("args"), dict) else {}
        if name in {"verify_coverage", "run_verify_coverage"}:
            mr = _as_str_list(args.get("must_redact"))
            mn = _as_str_list(args.get("must_not_redact"))
            must_redact.extend(mr)
            must_not.extend(mn)
            last_must = mr
            last_must_not = mn
        elif name in {"doc_redact", "run_doc_redact"}:
            d = _as_str_list(args.get("deny_list") or args.get("deny"))
            deny.extend(d)
            last_deny = d
        else:
            # Pi agents invoke coverage/redaction via shell commands (curl/CLI);
            # parse policy lists out of the command text.
            command = args.get("command")
            if isinstance(command, str) and command:
                extracted = extract_lists_from_command(command)
                kind = extracted["kind"]
                mr = extracted["must_redact"]
                mn = extracted["must_not_redact"]
                d = extracted["deny_list"]
                if kind == "verify":
                    must_redact.extend(mr)
                    must_not.extend(mn)
                    if mr or mn:
                        last_must = mr
                        last_must_not = mn
                elif kind == "doc_redact":
                    deny.extend(d)
                    if d:
                        last_deny = d
                else:
                    must_redact.extend(mr)
                    must_not.extend(mn)
                    deny.extend(d)

    if aggregate == "last":
        return {
            "must_redact": last_must,
            "must_not_redact": last_must_not,
            "deny_list": last_deny,
        }
    # union + stable unique by normalized form (keep first surface form)
    return {
        "must_redact": _unique_preserve(must_redact),
        "must_not_redact": _unique_preserve(must_not),
        "deny_list": _unique_preserve(deny),
    }


def _unique_preserve(phrases: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for p in phrases:
        key = normalize_phrase(p)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(p.strip())
    return out


@dataclass
class ListCompareReport:
    """Set precision / recall / F1 for one policy list type."""

    list_name: str
    gold_count: int = 0
    observed_count: int = 0
    matched: int = 0
    missing_gold: list[str] = field(default_factory=list)
    extra_observed: list[str] = field(default_factory=list)
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    soft_match: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractionReport:
    must_redact: ListCompareReport
    must_not_redact: ListCompareReport
    deny_list: ListCompareReport | None = None
    guardrail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "must_redact": self.must_redact.to_dict(),
            "must_not_redact": self.must_not_redact.to_dict(),
            "deny_list": self.deny_list.to_dict() if self.deny_list else None,
            "guardrail": self.guardrail,
        }


def _phrases_match(gold: str, observed: str, *, soft: bool) -> bool:
    g = normalize_phrase(gold)
    o = normalize_phrase(observed)
    if not g or not o:
        return False
    if g == o:
        return True
    if soft and (g in o or o in g):
        return True
    return False


def compare_phrase_lists(
    gold: list[str],
    observed: list[str],
    *,
    list_name: str,
    soft_match: bool = False,
) -> ListCompareReport:
    """Greedy one-to-one match of gold phrases to observed phrases."""
    gold_items = list(gold)
    obs_items = list(observed)
    matched = 0
    used_obs: set[int] = set()
    missing: list[str] = []

    for g in gold_items:
        found = False
        for oi, o in enumerate(obs_items):
            if oi in used_obs:
                continue
            if _phrases_match(g, o, soft=soft_match):
                used_obs.add(oi)
                matched += 1
                found = True
                break
        if not found:
            missing.append(g)

    extras = [o for oi, o in enumerate(obs_items) if oi not in used_obs]
    g_n = len(gold_items)
    o_n = len(obs_items)
    recall = (matched / g_n) if g_n else 1.0
    precision = (matched / o_n) if o_n else (1.0 if g_n == 0 else 0.0)
    if precision + recall <= 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return ListCompareReport(
        list_name=list_name,
        gold_count=g_n,
        observed_count=o_n,
        matched=matched,
        missing_gold=missing,
        extra_observed=extras,
        precision=precision,
        recall=recall,
        f1=f1,
        soft_match=soft_match,
    )


def policy_args_guardrail(
    observed: dict[str, list[str]],
    *,
    expect_must_redact: bool = True,
    expect_deny_list: bool = False,
    expect_must_not_redact: bool = False,
) -> dict[str, Any]:
    """
    Completeness checks: non-empty policy tool args when expected.

    Does not prove phrases are correct — only that extraction was attempted.
    """
    must = observed.get("must_redact") or []
    must_not = observed.get("must_not_redact") or []
    deny = observed.get("deny_list") or []
    issues: list[str] = []
    if expect_must_redact and not must:
        issues.append("verify_coverage must_redact is empty")
    if expect_must_not_redact and not must_not:
        issues.append("verify_coverage must_not_redact is empty")
    if expect_deny_list and not deny:
        issues.append("doc_redact deny_list is empty")
    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "must_redact_count": len(must),
        "must_not_redact_count": len(must_not),
        "deny_list_count": len(deny),
    }


def compare_policy_extraction(
    *,
    gold_must_redact: list[str],
    gold_must_not_redact: list[str],
    observed_must_redact: list[str],
    observed_must_not_redact: list[str],
    gold_deny_list: list[str] | None = None,
    observed_deny_list: list[str] | None = None,
    soft_match: bool = False,
    expect_must_redact: bool = True,
    expect_deny_list: bool = False,
    expect_must_not_redact: bool = False,
) -> ExtractionReport:
    observed_bundle = {
        "must_redact": observed_must_redact,
        "must_not_redact": observed_must_not_redact,
        "deny_list": observed_deny_list or [],
    }
    deny_report = None
    if gold_deny_list is not None:
        deny_report = compare_phrase_lists(
            gold_deny_list,
            observed_deny_list or [],
            list_name="deny_list",
            soft_match=soft_match,
        )
    return ExtractionReport(
        must_redact=compare_phrase_lists(
            gold_must_redact,
            observed_must_redact,
            list_name="must_redact",
            soft_match=soft_match,
        ),
        must_not_redact=compare_phrase_lists(
            gold_must_not_redact,
            observed_must_not_redact,
            list_name="must_not_redact",
            soft_match=soft_match,
        ),
        deny_list=deny_report,
        guardrail=policy_args_guardrail(
            observed_bundle,
            expect_must_redact=expect_must_redact,
            expect_deny_list=expect_deny_list,
            expect_must_not_redact=expect_must_not_redact,
        ),
    )


def _discover_gold_case(gold_case_dir: Path) -> dict[str, Path | None]:
    root = gold_case_dir.resolve()

    def first(*names: str) -> Path | None:
        for name in names:
            p = root / name
            if p.is_file():
                return p
        return None

    return {
        "must_redact": first("must_redact.txt"),
        "must_not_redact": first("must_not_redact.txt"),
        "deny_list": first("expected_deny_list.txt", "deny_list.txt"),
        "tool_args": first("tool_args.json", "observed_tool_args.json"),
        "instructions": first("instructions.txt"),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare gold vs observed policy phrase lists (extraction F1)."
    )
    p.add_argument(
        "--gold",
        "--fixture",
        type=Path,
        dest="gold_case_dir",
        help="Gold case directory",
    )
    p.add_argument("--gold-must-redact", type=Path)
    p.add_argument("--gold-must-not-redact", type=Path)
    p.add_argument("--gold-deny-list", type=Path)
    p.add_argument(
        "--observed",
        type=Path,
        help="JSON with tool_calls or top-level must_redact/must_not_redact/deny_list",
    )
    p.add_argument(
        "--aggregate",
        choices=("union", "last"),
        default="union",
        help="How to combine multiple tool calls (default: union)",
    )
    p.add_argument(
        "--soft-match",
        action="store_true",
        help="Allow substring matches between gold and observed phrases",
    )
    p.add_argument("--min-must-redact-f1", type=float, default=None)
    p.add_argument("--min-must-redact-recall", type=float, default=None)
    p.add_argument("--min-must-not-redact-f1", type=float, default=None)
    p.add_argument("--min-must-not-redact-recall", type=float, default=None)
    p.add_argument("--min-deny-list-f1", type=float, default=None)
    p.add_argument(
        "--require-guardrail",
        action="store_true",
        help="Fail if completeness guardrail fails (empty must_redact when expected)",
    )
    p.add_argument(
        "--expect-deny-list",
        action="store_true",
        help="Guardrail also requires non-empty doc_redact deny_list",
    )
    p.add_argument(
        "--expect-must-not-redact",
        action="store_true",
        help="Guardrail requires non-empty must_not_redact",
    )
    p.add_argument(
        "--no-expect-must-redact",
        action="store_true",
        help="Do not require non-empty must_redact in guardrail",
    )
    p.add_argument("--json-out", type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    gold_must_path = args.gold_must_redact
    gold_not_path = args.gold_must_not_redact
    gold_deny_path = args.gold_deny_list
    observed_path = args.observed

    if args.gold_case_dir:
        disc = _discover_gold_case(args.gold_case_dir)
        gold_must_path = gold_must_path or disc["must_redact"]
        gold_not_path = gold_not_path or disc["must_not_redact"]
        gold_deny_path = gold_deny_path or disc["deny_list"]
        observed_path = observed_path or disc["tool_args"]

    if observed_path is None or not Path(observed_path).is_file():
        print(
            "Observed tool args JSON required (--observed or fixture tool_args.json)",
            file=sys.stderr,
        )
        return 2

    payload = load_observed_tool_args(Path(observed_path))
    observed = extract_lists_from_tool_calls(payload, aggregate=args.aggregate)
    gold_must = load_phrase_file(gold_must_path)
    gold_not = load_phrase_file(gold_not_path)
    gold_deny = load_phrase_file(gold_deny_path) if gold_deny_path else None

    report = compare_policy_extraction(
        gold_must_redact=gold_must,
        gold_must_not_redact=gold_not,
        observed_must_redact=observed["must_redact"],
        observed_must_not_redact=observed["must_not_redact"],
        gold_deny_list=gold_deny,
        observed_deny_list=observed["deny_list"],
        soft_match=args.soft_match,
        expect_must_redact=not args.no_expect_must_redact,
        expect_deny_list=args.expect_deny_list,
        expect_must_not_redact=args.expect_must_not_redact,
    )

    summary = {
        "must_redact_f1": round(report.must_redact.f1, 4),
        "must_redact_recall": round(report.must_redact.recall, 4),
        "must_not_redact_f1": round(report.must_not_redact.f1, 4),
        "must_not_redact_recall": round(report.must_not_redact.recall, 4),
        "deny_list_f1": (round(report.deny_list.f1, 4) if report.deny_list else None),
        "guardrail_pass": report.guardrail.get("pass"),
        "guardrail_issues": report.guardrail.get("issues"),
    }
    print(json.dumps(summary, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report.to_dict(), indent=2), encoding="utf-8"
        )

    failed = False
    checks = [
        (args.min_must_redact_f1, report.must_redact.f1, "must_redact F1"),
        (args.min_must_redact_recall, report.must_redact.recall, "must_redact recall"),
        (args.min_must_not_redact_f1, report.must_not_redact.f1, "must_not_redact F1"),
        (
            args.min_must_not_redact_recall,
            report.must_not_redact.recall,
            "must_not_redact recall",
        ),
    ]
    if report.deny_list is not None:
        checks.append(
            (args.min_deny_list_f1, report.deny_list.f1, "deny_list F1"),
        )
    for threshold, value, label in checks:
        if threshold is not None and value < threshold:
            print(f"{label} {value:.4f} below {threshold}", file=sys.stderr)
            failed = True
    if args.require_guardrail and not report.guardrail.get("pass"):
        print(
            f"guardrail failed: {report.guardrail.get('issues')}",
            file=sys.stderr,
        )
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
