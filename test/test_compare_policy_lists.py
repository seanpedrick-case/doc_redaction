"""Tests for app_evals/compare_policy_lists.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from compare_policy_lists import (  # noqa: E402
    compare_phrase_lists,
    compare_policy_extraction,
    extract_lists_from_tool_calls,
    normalize_phrase,
    policy_args_guardrail,
)
from compare_policy_lists import (
    main as compare_main,
)

_GOLD = _EVAL / "gold" / "example_smoke"


def test_normalize_phrase():
    assert normalize_phrase(r"Alice\s+Example") == "alice example"
    assert normalize_phrase('  "Lambeth"  ') == "lambeth"


def test_compare_phrase_lists_exact():
    report = compare_phrase_lists(
        ["Alice", "Bob"],
        ["alice", "Bob"],
        list_name="must_redact",
    )
    assert report.f1 == 1.0
    assert report.missing_gold == []


def test_compare_phrase_lists_soft_substring():
    hard = compare_phrase_lists(
        ["Lambeth"],
        ["Lambeth Council"],
        list_name="must_redact",
        soft_match=False,
    )
    assert hard.recall == 0.0
    soft = compare_phrase_lists(
        ["Lambeth"],
        ["Lambeth Council"],
        list_name="must_redact",
        soft_match=True,
    )
    assert soft.recall == 1.0


def test_extract_lists_from_tool_calls_union():
    payload = {
        "tool_calls": [
            {"tool": "doc_redact", "args": {"deny_list": ["Alice"]}},
            {
                "tool": "verify_coverage",
                "args": {"must_redact": ["Alice"], "must_not_redact": ["Council"]},
            },
            {
                "tool": "verify_coverage",
                "args": {"must_redact": ["Bob"], "must_not_redact": []},
            },
        ]
    }
    lists = extract_lists_from_tool_calls(payload, aggregate="union")
    assert set(normalize_phrase(x) for x in lists["must_redact"]) == {"alice", "bob"}
    assert lists["deny_list"] == ["Alice"]
    last = extract_lists_from_tool_calls(payload, aggregate="last")
    assert last["must_redact"] == ["Bob"]


def test_guardrail_empty_must_redact():
    g = policy_args_guardrail(
        {"must_redact": [], "must_not_redact": [], "deny_list": []},
        expect_must_redact=True,
    )
    assert g["pass"] is False
    assert g["issues"]


def test_fixture_extraction_cli():
    code = compare_main(
        [
            "--fixture",
            str(_GOLD),
            "--min-must-redact-recall",
            "0.9",
            "--min-must-not-redact-recall",
            "0.9",
            "--require-guardrail",
            "--expect-must-not-redact",
            "--expect-deny-list",
            "--min-deny-list-f1",
            "0.9",
        ]
    )
    assert code == 0


def test_compare_policy_extraction_report():
    report = compare_policy_extraction(
        gold_must_redact=["Alice"],
        gold_must_not_redact=["Example Council"],
        observed_must_redact=["Alice"],
        observed_must_not_redact=["Example Council"],
        gold_deny_list=["Alice"],
        observed_deny_list=["Alice"],
        expect_must_redact=True,
        expect_deny_list=True,
    )
    assert report.must_redact.f1 == 1.0
    assert report.guardrail["pass"] is True
    assert "must_redact" in report.to_dict()


def test_cli_fails_on_missing_extraction(tmp_path: Path):
    observed = tmp_path / "empty.json"
    observed.write_text(
        json.dumps({"tool_calls": [{"tool": "verify_coverage", "args": {}}]}),
        encoding="utf-8",
    )
    gold = tmp_path / "must.txt"
    gold.write_text("Alice\n", encoding="utf-8")
    code = compare_main(
        [
            "--gold-must-redact",
            str(gold),
            "--observed",
            str(observed),
            "--min-must-redact-recall",
            "0.9",
            "--require-guardrail",
        ]
    )
    assert code == 1


def test_extract_lists_from_bash_curl_json_body():
    payload = {
        "tool_calls": [
            {
                "tool": "bash",
                "args": {
                    "command": (
                        "curl -s -m 120 -X POST "
                        "http://localhost:7861/agent/verify_redaction_coverage "
                        "-H 'Content-Type: application/json' "
                        '-d \'{"review_csv_path": "/x.csv", '
                        '"must_redact": ["hyde", "lauren"], '
                        '"must_not_redact": ["kornbluth"]}\' | tee coverage.json'
                    )
                },
            }
        ]
    }
    lists = extract_lists_from_tool_calls(payload)
    assert [normalize_phrase(x) for x in lists["must_redact"]] == ["hyde", "lauren"]
    assert [normalize_phrase(x) for x in lists["must_not_redact"]] == ["kornbluth"]


def test_extract_lists_from_bash_cli_flags():
    payload = {
        "tool_calls": [
            {
                "tool": "bash",
                "args": {
                    "command": (
                        "python tools/verify_redaction_coverage.py review.csv ocr.csv "
                        "--must-redact 'hyde|lauren' --must-redact university "
                        "--must-not-redact kornbluth"
                    )
                },
            }
        ]
    }
    lists = extract_lists_from_tool_calls(payload)
    assert {normalize_phrase(x) for x in lists["must_redact"]} == {
        "hyde",
        "lauren",
        "university",
    }
    assert [normalize_phrase(x) for x in lists["must_not_redact"]] == ["kornbluth"]


def test_extract_lists_from_bash_doc_redact_deny_list():
    payload = {
        "tool_calls": [
            {
                "tool": "bash",
                "args": {
                    "command": (
                        "curl -s -X POST http://localhost:7861/agent/redact_document "
                        '-d \'{"document_file": "/x.pdf", "deny_list": ["Alice"]}\''
                    )
                },
            }
        ]
    }
    lists = extract_lists_from_tool_calls(payload)
    assert lists["deny_list"] == ["Alice"]


def test_extract_lists_ignores_non_policy_commands():
    payload = {"tool_calls": [{"tool": "bash", "args": {"command": "ls -la; echo hi"}}]}
    lists = extract_lists_from_tool_calls(payload)
    assert lists == {"must_redact": [], "must_not_redact": [], "deny_list": []}


def test_extract_lists_bash_malformed_json_no_crash():
    payload = {
        "tool_calls": [
            {
                "tool": "bash",
                "args": {
                    "command": (
                        "curl -X POST http://x/agent/verify_redaction_coverage "
                        "-d '{invalid'"
                    )
                },
            }
        ]
    }
    lists = extract_lists_from_tool_calls(payload)
    assert lists["must_redact"] == []


def test_extract_lists_bash_help_command_does_not_reset_last():
    payload = {
        "tool_calls": [
            {
                "tool": "verify_coverage",
                "args": {"must_redact": ["Alice"], "must_not_redact": []},
            },
            {
                "tool": "bash",
                "args": {"command": "python tools/verify_redaction_coverage.py --help"},
            },
        ]
    }
    last = extract_lists_from_tool_calls(payload, aggregate="last")
    assert last["must_redact"] == ["Alice"]


def _names(calls):
    from compare_policy_lists import expand_pi_native_tool_calls

    return [
        str(c.get("tool"))
        for c in expand_pi_native_tool_calls(calls)
        if isinstance(c, dict)
    ]


def test_expand_pi_bash_curl_endpoint_maps_to_redaction_tool():
    calls = [
        {
            "tool": "bash",
            "args": {
                "command": "curl -X POST http://x/agent/verify_redaction_coverage -d '{}'"
            },
        }
    ]
    names = _names(calls)
    assert "verify_coverage" in names
    # Original call preserved
    assert "bash" in names


def test_expand_pi_bash_ls_of_tool_script_is_not_an_invocation():
    calls = [
        {
            "tool": "bash",
            "args": {
                "command": 'ls "../../tools/verify_redaction_coverage.py" 2>/dev/null'
            },
        }
    ]
    names = _names(calls)
    assert "verify_coverage" not in names


def test_expand_pi_bash_help_invocation_is_not_counted():
    calls = [
        {
            "tool": "bash",
            "args": {
                "command": 'python "C:/repo/tools/verify_redaction_coverage.py" --help'
            },
        }
    ]
    names = _names(calls)
    assert "verify_coverage" not in names


def test_expand_pi_bash_python_script_execution_maps_verify_coverage():
    calls = [
        {
            "tool": "bash",
            "args": {
                "command": "cd ../.. && python tools/verify_redaction_coverage.py "
                '"ws/review.csv" --must-redact "Hyde" 2>&1 | tail -60'
            },
        }
    ]
    names = _names(calls)
    assert "verify_coverage" in names
    assert "run_workspace_python_script" in names


def test_expand_pi_write_then_run_script_correlates_content():
    calls = [
        {
            "tool": "write",
            "args": {
                "path": "run_initial.py",
                "content": (
                    "import os\n"
                    'os.environ.setdefault("DOC_REDACTION_GRADIO_URL","http://x")\n'
                    "from remote_redaction import call_doc_redact\n"
                    "call_doc_redact('a.pdf', dest)\n"
                ),
            },
        },
        {
            "tool": "bash",
            "args": {"command": "timeout 3000 python run_initial.py 2>&1 | tail -50"},
        },
    ]
    names = _names(calls)
    assert "doc_redact" in names
    assert "run_workspace_python_script" in names
    assert "write_workspace_text" in names


def test_expand_pi_env_var_name_does_not_false_positive_doc_redact():
    # DOC_REDACTION_GRADIO_URL contains "doc_redact" as a substring but is
    # not a doc_redact invocation.
    calls = [
        {
            "tool": "write",
            "args": {
                "path": "run_apply.py",
                "content": (
                    "import os\n"
                    'os.environ.setdefault("DOC_REDACTION_GRADIO_URL","http://x")\n'
                    'raw=client.predict(a, b, None, api_name="/review_apply")\n'
                ),
            },
        },
        {
            "tool": "bash",
            "args": {"command": "timeout 1200 python run_apply.py 2>&1 | tail -30"},
        },
    ]
    names = _names(calls)
    assert "review_apply" in names
    assert "doc_redact" not in names


def test_expand_pi_env_prefix_and_absolute_python_path():
    calls = [
        {
            "tool": "bash",
            "args": {
                "command": (
                    "export PYTHONPATH=../.pi/helpers DOC_REDACTION_GRADIO_URL=http://x "
                    "| /c/Users/Sean/miniconda3/envs/redaction/python "
                    "../.pi/helpers/run_doc_redact.py --pdf a.pdf"
                )
            },
        }
    ]
    names = _names(calls)
    assert "doc_redact" in names


def test_expand_pi_heredoc_httpx_call_maps_verify_coverage():
    calls = [
        {
            "tool": "bash",
            "args": {
                "command": (
                    "python - << 'PY'\n"
                    "import httpx\n"
                    'r=httpx.post("http://x/agent/verify_redaction_coverage", json={})\n'
                    "PY"
                )
            },
        }
    ]
    names = _names(calls)
    assert "verify_coverage" in names
    assert "run_workspace_python_script" in names


def test_expand_pi_read_skill_file_not_mapped_but_workspace_read_is():
    calls = [
        {
            "tool": "read",
            "args": {"path": "C:/repo/workspace/.pi/skills/doc-redaction-app/SKILL.md"},
        },
        {"tool": "read", "args": {"path": "redact/doc/review/agent_review_file.csv"}},
    ]
    names = _names(calls)
    assert names.count("read_workspace_text") == 1


def test_expand_pi_ls_only_command_maps_list_workspace_files():
    calls = [{"tool": "bash", "args": {"command": "pwd; ls -R redact | head -40"}}]
    names = _names(calls)
    assert "list_workspace_files" in names


def test_expand_pi_langgraph_calls_pass_through_unchanged():
    calls = [
        {"tool": "doc_redact", "args": {"pdf_relative_path": "a.pdf"}},
        {"tool": "verify_coverage", "args": {"must_redact": ["Alice"]}},
        {"tool": "review_apply", "args": {}},
    ]
    from compare_policy_lists import expand_pi_native_tool_calls

    expanded = expand_pi_native_tool_calls(calls)
    assert expanded == calls  # no synthetic calls added
