"""Benchmark stack overrides must reach the agent surface (prompt + hard pin)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "agent-redact" / "eval"
_SHARED = _REPO / "agent-redact" / "shared"
for _p in (str(_REPO), str(_EVAL), str(_SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_stack import (  # noqa: E402
    BenchmarkStackOverrides,
    agent_ocr_tool_value,
)

_LOCAL_OCR = "Local OCR model - PDFs without selectable text"


def _overrides(**kwargs) -> BenchmarkStackOverrides:
    return BenchmarkStackOverrides(**kwargs)


def test_agent_ocr_tool_value_none_without_overrides():
    assert agent_ocr_tool_value(None) is None
    assert agent_ocr_tool_value(_overrides()) is None


def test_agent_ocr_tool_value_local_engine_names():
    for name in (
        "tesseract",
        "paddle",
        "hybrid-paddle-inference-server",
        "inference-server",
    ):
        ov = _overrides(text_extraction_method=_LOCAL_OCR, chosen_local_ocr_model=name)
        assert agent_ocr_tool_value(ov) == name


def test_agent_ocr_tool_value_engine_only_uses_local_ocr_method():
    ov = _overrides(chosen_local_ocr_model="paddle")
    assert agent_ocr_tool_value(ov) == "paddle"


def test_agent_ocr_tool_value_selectable_text_and_textract_labels():
    ov = _overrides(text_extraction_method="Local model - selectable text")
    assert agent_ocr_tool_value(ov) == "Local text"
    ov = _overrides(text_extraction_method="AWS Textract service - all PDF types")
    assert agent_ocr_tool_value(ov) == "AWS Textract"


def test_harness_defaults_pin_stack_when_overrides_set(tmp_path, monkeypatch):
    import run_benchmark_suite as rbs

    case_dir = tmp_path / "case"
    case_dir.mkdir()
    (case_dir / "manifest.json").write_text(
        '{"ocr_method": "Local text", "pii_method": "Local"}', encoding="utf-8"
    )
    defaults = rbs._harness_defaults_from_gold(
        case_dir, _overrides(chosen_local_ocr_model="tesseract")
    )
    assert defaults.pin_stack is True
    assert defaults.ocr_method == "tesseract"
    defaults_no_pin = rbs._harness_defaults_from_gold(case_dir, None)
    assert defaults_no_pin.pin_stack is False


def test_harness_doc_redact_pin_overrides_agent_args(tmp_path, monkeypatch):
    import tools.simplified_api as simplified_api
    from tools.agentcore_harness import HarnessRunDefaults, HarnessSession

    captured: dict[str, object] = {}

    def fake_doc_redact_api(**kwargs):
        captured.update(kwargs)
        return [], "ok"

    monkeypatch.setattr(simplified_api, "doc_redact_api", fake_doc_redact_api)

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    session_dir = tmp_path / "session"
    session_dir.mkdir()

    session = HarnessSession.__new__(HarnessSession)
    session.defaults = HarnessRunDefaults(
        ocr_method="paddle", pii_method="Local", pin_stack=True
    )
    session.session_dir = session_dir
    session.session_hash = "test"
    session._pdf_arg = lambda args: str(pdf)  # type: ignore[method-assign]
    session.rel = lambda p: str(p)  # type: ignore[method-assign]

    session.doc_redact({"ocr_method": "AWS Textract", "pii_method": "AWS Comprehend"})
    assert captured["ocr_method"] == "paddle"
    assert captured["pii_method"] == "Local"

    # Without pin_stack the agent's own values are respected (defaults fill gaps).
    session.defaults = HarnessRunDefaults(ocr_method="paddle", pii_method="Local")
    session.doc_redact({"ocr_method": "tesseract"})
    assert captured["ocr_method"] == "tesseract"
    assert captured["pii_method"] == "Local"


def test_turn_result_has_token_fields_and_turn_meta_persists_them(tmp_path):
    import run_agent_regression as rar

    turn = rar.TurnResult(
        orchestrator="pi",
        session_hash="s",
        workspace=tmp_path,
        llm_input_tokens=123,
        llm_output_tokens=45,
    )
    rar.write_run_artifacts(
        tmp_path / "out", turn=turn, discovered={}, gold_case_dir=tmp_path
    )
    meta = json.loads((tmp_path / "out" / "turn_meta.json").read_text(encoding="utf-8"))
    assert meta["llm_input_tokens"] == 123
    assert meta["llm_output_tokens"] == 45


def test_summary_csv_records_agent_tokens_from_turn_meta(tmp_path, monkeypatch):
    import eval_run_summary_csv as ers

    monkeypatch.setenv("AGENT_EVAL_RUN_SUMMARY_CSV", "1")
    csv_path = tmp_path / "eval_run_summary.csv"
    monkeypatch.setenv("AGENT_EVAL_RUN_SUMMARY_CSV_PATH", str(csv_path))
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    (run_dir / "turn_meta.json").write_text(
        json.dumps({"llm_input_tokens": 1000, "llm_output_tokens": 250}),
        encoding="utf-8",
    )
    gates = rar_gate_summary()
    ers.append_regression_run_row(
        gates=gates,
        run_dir=run_dir,
        gold_case_dir=tmp_path,
        orchestrator="pi",
        run_source="benchmark_agent",
    )
    assert "agent_llm_input_tokens" in ers.SUMMARY_CSV_COLUMNS
    assert "agent_llm_output_tokens" in ers.SUMMARY_CSV_COLUMNS
    import csv as _csv

    with csv_path.open(encoding="utf-8") as fh:
        row = next(_csv.DictReader(fh))
    assert row["agent_llm_input_tokens"] == "1000"
    assert row["agent_llm_output_tokens"] == "250"


def rar_gate_summary():
    import run_agent_regression as rar

    return rar.GateSummary(exit_code=0, policy_gate={"pass_strict": True})


def test_latest_usage_tokens_for_doc_reads_usage_log(tmp_path, monkeypatch):
    import eval_run_summary_csv as ers

    log = tmp_path / "usage" / "usage_log.csv"
    log.parent.mkdir(parents=True)
    log.write_text(
        "session_hash_textbox,doc_full_file_name_textbox,task,vlm_total_input_tokens,"
        "vlm_total_output_tokens,llm_total_input_tokens,llm_total_output_tokens,id,timestamp\n"
        "s1,other.pdf,redact,1,2,3,4,x,2026-01-01\n"
        "s2,cv-doc.pdf,redact,5000,900,1200,300,y,2026-01-02\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ers, "_usage_log_candidates", lambda: [log])
    tokens = ers.latest_usage_tokens_for_doc("cv-doc.pdf")
    assert tokens == {
        "vlm_total_input_tokens": 5000,
        "vlm_total_output_tokens": 900,
        "llm_total_input_tokens": 1200,
        "llm_total_output_tokens": 300,
    }
    assert ers.latest_usage_tokens_for_doc("missing.pdf") == {}
    for field in ers.USAGE_TOKEN_FIELDS:
        assert field in ers.SUMMARY_CSV_COLUMNS


def test_call_doc_redact_pin_env_overrides_agent_value(tmp_path, monkeypatch):
    import remote_redaction

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    captured: dict[str, object] = {}

    class FakeClient:
        def predict(self, **kwargs):
            captured.update(kwargs)
            return ([], "ok")

    monkeypatch.setattr(remote_redaction, "make_redaction_client", lambda: FakeClient())
    monkeypatch.setattr(
        remote_redaction, "fetch_redaction_files", lambda paths, dest: []
    )
    monkeypatch.setenv("AGENT_PIN_OCR_METHOD", "hybrid-paddle-inference-server")
    monkeypatch.setenv("AGENT_PIN_PII_METHOD", "Local")

    remote_redaction.call_doc_redact(
        pdf, tmp_path / "out", ocr_method="AWS Textract", pii_method="AWS Comprehend"
    )
    assert captured["ocr_method"] == "hybrid-paddle-inference-server"
    assert captured["pii_method"] == "Local"
