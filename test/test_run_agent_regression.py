"""Tests for app_evals/run_agent_regression.py (offline gates)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from run_agent_regression import main as regression_main  # noqa: E402
from run_agent_regression import run_regression  # noqa: E402

_GOLD = _EVAL / "gold" / "example_smoke"


def test_run_regression_gates_only_example_smoke():
    summary, run_dir = run_regression(
        gold_case_dir=_GOLD,
        gates_only=True,
        orchestrator="langgraph",
    )
    assert run_dir.is_dir()
    assert summary.exit_code == 0
    assert summary.policy_gate is not None
    assert summary.policy_gate.get("pass_strict") is True


def test_regression_cli_gates_only():
    code = regression_main(["--gold", str(_GOLD), "--gates-only"])
    assert code == 0


def test_consume_prompt_events_times_out_when_stream_stalls():
    """A runtime whose event generator blocks forever must still hit the
    deadline (the old per-event deadline check could never fire)."""
    import time

    from run_agent_regression import _consume_prompt_events, _ensure_agent_imports

    _ensure_agent_imports()  # puts agent-redact runtime modules on sys.path

    class StuckRuntime:
        orchestrator = "pi"
        aborted = False

        def prompt_events(self, prompt):
            # simulate a hung LLM/tool stream: block until aborted, then stop
            while not self.aborted:
                time.sleep(0.05)
            return
            yield  # pragma: no cover - makes this a generator

        def abort(self):
            self.aborted = True

    rt = StuckRuntime()
    t0 = time.monotonic()
    result = _consume_prompt_events(rt, "hello", timeout_s=0.5)
    elapsed = time.monotonic() - t0
    assert result.error == "Timed out after 0.5s"
    assert rt.aborted is True
    assert elapsed < 5.0  # did not hang


def test_consume_prompt_events_completes_on_done_event():
    from run_agent_regression import _consume_prompt_events, _ensure_agent_imports

    _ensure_agent_imports()  # puts agent-redact runtime modules on sys.path
    import agent_runtime

    class DoneRuntime:
        orchestrator = "pi"

        def prompt_events(self, prompt):
            yield agent_runtime.AgentStreamEvent(kind="message", text="hi")
            yield agent_runtime.AgentStreamEvent(kind="done", text="")

        def abort(self):  # pragma: no cover
            raise AssertionError("abort must not be called on a clean finish")

    result = _consume_prompt_events(DoneRuntime(), "hello", timeout_s=30.0)
    assert result.error is None
    assert len(result.events) == 2


def test_write_run_artifacts_never_copies_gold_in_real_runs(tmp_path, monkeypatch):
    """Real agent runs (gates_only=False) must not fall back to gold artifacts:
    that made missing agent output compare gold-vs-gold and score 1.0."""
    import json as _json

    from run_agent_regression import write_run_artifacts

    gold = tmp_path / "gold_case"
    gold.mkdir()
    (gold / "ideal_review_file.csv").write_text("gold,review\n", encoding="utf-8")
    (gold / "ocr_results_with_words.csv").write_text(
        "page,text\n1,hello\n", encoding="utf-8"
    )
    (gold / "redacted.pdf").write_bytes(b"%PDF-gold")
    (gold / "manifest.json").write_text(
        _json.dumps({"ocr_method": "AWS Textract"}), encoding="utf-8"
    )
    # _discover_gold_case_files looks for these names in the gold dir
    (gold / "agent_review_file.csv").write_text("gold,review\n", encoding="utf-8")

    run_dir = tmp_path / "run"
    monkeypatch.delenv("AGENT_PIN_OCR_METHOD", raising=False)
    paths = write_run_artifacts(
        run_dir,
        turn=None,
        discovered={"review_csv": None, "ocr_words_csv": None, "redacted_pdf": None},
        gold_case_dir=gold,
        gates_only=False,
    )
    assert not (run_dir / "agent_review_file.csv").exists()
    assert not (run_dir / "ocr_results_with_words.csv").exists()
    assert not (run_dir / "redacted.pdf").exists()
    assert paths["review_csv"] is None and paths["ocr_words_csv"] is None
    # manifest is still copied as provenance
    assert (run_dir / "manifest.json").is_file()

    # gates-only runs keep the fallback
    run_dir2 = tmp_path / "run_gates"
    write_run_artifacts(
        run_dir2,
        turn=None,
        discovered={"review_csv": None, "ocr_words_csv": None, "redacted_pdf": None},
        gold_case_dir=gold,
        gates_only=True,
    )
    assert (run_dir2 / "ocr_results_with_words.csv").is_file()


def test_write_run_artifacts_stamps_pinned_ocr_method_on_manifest(
    tmp_path, monkeypatch
):
    import json as _json

    from run_agent_regression import write_run_artifacts

    gold = tmp_path / "gold_case"
    gold.mkdir()
    (gold / "manifest.json").write_text(
        _json.dumps({"ocr_method": "AWS Textract"}), encoding="utf-8"
    )
    run_dir = tmp_path / "run"
    monkeypatch.setenv("AGENT_PIN_OCR_METHOD", "hybrid-paddle-inference-server")
    write_run_artifacts(
        run_dir,
        turn=None,
        discovered={"review_csv": None, "ocr_words_csv": None, "redacted_pdf": None},
        gold_case_dir=gold,
        gates_only=False,
    )
    data = _json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert data["ocr_method"] == "hybrid-paddle-inference-server"
    assert data.get("run_ocr_method_pinned") is True


def test_deterministic_gates_marks_self_scored_artifacts_skipped(tmp_path):
    """A run whose artifacts are byte-identical to gold must not score 1.0:
    gold_geometry / ocr_gold are marked skipped instead."""
    import json as _json

    from run_agent_regression import run_deterministic_gates

    gold = tmp_path / "gold"
    gold.mkdir()
    review = "page,line,text\n1,1,hello\n"
    ocr = "page,text\n1,hello\n"
    (gold / "ideal_review_file.csv").write_text(review, encoding="utf-8")
    (gold / "ocr_results_with_words.csv").write_text(ocr, encoding="utf-8")
    (gold / "must_redact.txt").write_text("hello\n", encoding="utf-8")
    (gold / "must_not_redact.txt").write_text("", encoding="utf-8")

    run = tmp_path / "run"
    run.mkdir()
    # agent produced nothing; artifacts are copies of gold (self-score)
    (run / "agent_review_file.csv").write_text(review, encoding="utf-8")
    (run / "ocr_results_with_words.csv").write_text(ocr, encoding="utf-8")
    (run / "tool_args.json").write_text(
        _json.dumps({"tool_calls": []}), encoding="utf-8"
    )

    summary = run_deterministic_gates(run, gold, allow_gold_fallback=False)
    geo = _json.loads((run / "gold_geometry.json").read_text(encoding="utf-8"))
    ocrj = _json.loads((run / "ocr_gold.json").read_text(encoding="utf-8"))
    assert geo.get("skipped") is True
    assert ocrj.get("skipped") is True
    assert any("self-score" in m for m in summary.messages)


def test_deterministic_gates_no_gold_fallback_in_real_runs(tmp_path):
    """allow_gold_fallback=False: missing run artifacts must not silently use gold."""
    from run_agent_regression import run_deterministic_gates

    gold = tmp_path / "gold"
    gold.mkdir()
    (gold / "ideal_review_file.csv").write_text(
        "page,line,text\n1,1,hello\n", encoding="utf-8"
    )
    (gold / "ocr_results_with_words.csv").write_text(
        "page,text\n1,hello\n", encoding="utf-8"
    )
    (gold / "must_redact.txt").write_text("hello\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()  # no artifacts at all

    summary = run_deterministic_gates(run, gold, allow_gold_fallback=False)
    assert summary.exit_code == 2
    assert any("Missing review CSV" in m for m in summary.messages)
    assert not (run / "gold_geometry.json").exists()


def test_discover_artifacts_finds_page_ranged_suffixes(tmp_path):
    """Page-ranged runs write ``*_review_file_1_1.csv`` / ``*_redacted_1_1.pdf``;
    discovery must still find them or the geometry compare is skipped."""
    from run_agent_regression import discover_artifacts

    (tmp_path / "Doc_review_file_1_1.csv").write_text("x", encoding="utf-8")
    (tmp_path / "Doc_redacted_1_1.pdf").write_text("x", encoding="utf-8")
    (tmp_path / "Doc_ocr_results_with_words_textract_1_1.csv").write_text(
        "x", encoding="utf-8"
    )
    found = discover_artifacts(tmp_path)
    assert (
        found["review_csv"] is not None
        and found["review_csv"].name == "Doc_review_file_1_1.csv"
    )
    assert (
        found["redacted_pdf"] is not None
        and found["redacted_pdf"].name == "Doc_redacted_1_1.pdf"
    )
    assert found["ocr_words_csv"] is not None

    # unsuffixed names still win when both exist (newest mtime)
    import os
    import time

    plain = tmp_path / "Doc_review_file.csv"
    plain.write_text("x", encoding="utf-8")
    os.utime(plain, (time.time() + 10, time.time() + 10))
    found = discover_artifacts(tmp_path)
    assert found["review_csv"].name == "Doc_review_file.csv"


def _write_gold_with_boxes(gold, boxes_csv: str) -> None:
    gold.mkdir(parents=True, exist_ok=True)
    (gold / "ideal_review_file.csv").write_text(boxes_csv, encoding="utf-8")


_BOXES_CSV = (
    "image,page,label,color,xmin,ymin,xmax,ymax,id,text\n"
    'img.png,1,CUSTOM,"(128, 128, 128)",0.1,0.1,0.2,0.2,abc,Friendship City\n'
)
_EMPTY_CSV = "image,page,label,color,xmin,ymin,xmax,ymax,id,text\n"


def test_geometry_skip_when_gold_has_no_boxes(tmp_path) -> None:
    from run_agent_regression import geometry_skip_reason

    gold = tmp_path / "gold"
    _write_gold_with_boxes(gold, _EMPTY_CSV)
    run = tmp_path / "run"
    run.mkdir()
    reason = geometry_skip_reason(run, gold)
    assert reason is not None and "no redaction boxes" in reason


def test_geometry_skip_when_only_custom_entities(tmp_path) -> None:
    import json as _json

    from run_agent_regression import geometry_skip_reason

    gold = tmp_path / "gold"
    _write_gold_with_boxes(gold, _BOXES_CSV)
    run = tmp_path / "run"
    run.mkdir()
    (run / "app_eval_settings.json").write_text(
        _json.dumps({"merged_entities": ["CUSTOM"]}), encoding="utf-8"
    )
    reason = geometry_skip_reason(run, gold)
    assert reason is not None and "CUSTOM/CUSTOM_FUZZY-only" in reason


def test_geometry_not_skipped_with_deny_list_or_other_entities(tmp_path) -> None:
    import json as _json

    from run_agent_regression import geometry_skip_reason

    gold = tmp_path / "gold"
    _write_gold_with_boxes(gold, _BOXES_CSV)
    run = tmp_path / "run"
    run.mkdir()
    # CUSTOM only, but a deny list is present -> still scored
    (run / "app_eval_settings.json").write_text(
        _json.dumps({"merged_entities": ["CUSTOM"], "deny_list": ["Sister"]}),
        encoding="utf-8",
    )
    assert geometry_skip_reason(run, gold) is None
    # non-deterministic entity present -> still scored
    (run / "app_eval_settings.json").write_text(
        _json.dumps({"merged_entities": ["CUSTOM", "PERSON"]}), encoding="utf-8"
    )
    assert geometry_skip_reason(run, gold) is None
