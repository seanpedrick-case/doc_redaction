"""Tests for run_benchmark_suite._apply_agent_env_for_agentic_surfaces."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "app_evals"
for _p in (str(_REPO), str(_EVAL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest  # noqa: E402
import run_benchmark_suite as rbs  # noqa: E402

FLAG = (
    "AGENT_EVAL_DEEPEVAL_TRACING"  # =1 in config/agent.env, =0 in config/app_config.env
)
# Neutral key for the "real env wins" contract (not an eval switch): =true in
# config/agent.env.
NEUTRAL_FLAG = "AGENT_COMPACTION_ENABLED"


@pytest.fixture
def fake_agent_env_repo(tmp_path, monkeypatch):
    """Hermetic stand-in for the repo: config/agent.env is gitignored (secrets),
    so CI checkouts do not have it — point _repo_root at a tmp config dir."""
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "agent.env").write_text(
        "AGENT_EVAL_DEEPEVAL_TRACING=1\n"
        "APP_EVAL_DEEPEVAL_METRICS=1\n"
        "AGENT_COMPACTION_ENABLED=true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(rbs, "_repo_root", lambda: tmp_path)
    return tmp_path


def test_agentic_surface_applies_agent_env_over_config(
    monkeypatch, fake_agent_env_repo
):
    monkeypatch.setenv(FLAG, "0")  # simulates app_config.env having populated it
    monkeypatch.delitem(rbs._PRISTINE_ENV, FLAG, raising=False)
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ[FLAG] == "1"


def test_harness_surface_also_applies_agent_env(monkeypatch, fake_agent_env_repo):
    monkeypatch.setenv(FLAG, "0")
    monkeypatch.delitem(rbs._PRISTINE_ENV, FLAG, raising=False)
    rbs._apply_agent_env_for_agentic_surfaces({"harness"})
    assert os.environ[FLAG] == "1"


def test_main_only_surface_leaves_env_alone(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    rbs._apply_agent_env_for_agentic_surfaces({"main"})
    assert os.environ[FLAG] == "0"


def test_real_env_wins_over_agent_env(monkeypatch, fake_agent_env_repo):
    monkeypatch.setenv(NEUTRAL_FLAG, "0")
    monkeypatch.setitem(rbs._PRISTINE_ENV, NEUTRAL_FLAG, "0")  # real shell env
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ[NEUTRAL_FLAG] == "0"


def test_deepeval_switches_apply_even_if_in_pristine_env(
    monkeypatch, fake_agent_env_repo
):
    # In child processes tools.config may load app_config.env (AGENT_EVAL_*=0)
    # before _PRISTINE_ENV is snapshotted; the eval switches must still come
    # from agent.env for agentic surfaces.
    monkeypatch.setenv(FLAG, "0")
    monkeypatch.setitem(rbs._PRISTINE_ENV, FLAG, "0")
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ[FLAG] == "1"


def test_already_agent_type_skips(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    monkeypatch.setitem(rbs._PRISTINE_ENV, "APP_TYPE", "agent")
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ[FLAG] == "0"


AGENT_LLM_KEYS = (
    "BENCHMARK_LLM_BASE_URL",
    "AGENT_LLAMA_BASE_URL",
    "DEEPEVAL_OPENAI_BASE_URL",
)


@pytest.fixture
def fake_config_env_files(tmp_path, monkeypatch):
    """Hermetic app/agent config files: agent.env carries an agent-only
    AGENT_LLAMA_BASE_URL that must not leak into main-only flag defaults."""
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "app_config.env").write_text(
        "DEFAULT_PII_DETECTION_MODEL=spacy\n", encoding="utf-8"
    )
    (cfg / "agent.env").write_text(
        "AGENT_LLAMA_BASE_URL=http://localhost:8006/v1\n"
        "AGENT_DEFAULT_PROVIDER=llama-cpp\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(rbs, "_app_config_env_file", lambda: cfg / "app_config.env")
    monkeypatch.setattr(rbs, "_agent_config_env_file", lambda: cfg / "agent.env")
    for key in AGENT_LLM_KEYS + ("BENCHMARK_PROVIDER", "AGENT_DEFAULT_PROVIDER"):
        monkeypatch.delitem(rbs._PRISTINE_ENV, key, raising=False)
    return cfg


def test_main_only_parser_ignores_agent_env(fake_config_env_files):
    args = rbs._build_parser(include_agent_env=False).parse_args(["--surfaces", "main"])
    assert args.llm_base_url is None
    assert args.provider is None


def test_agentic_parser_reads_agent_env(fake_config_env_files):
    args = rbs._build_parser(include_agent_env=True).parse_args(
        ["--surfaces", "agent,main"]
    )
    assert args.llm_base_url == "http://localhost:8006/v1"
    assert args.provider == "llama-cpp"


def test_env_file_values_excludes_agent_layer(fake_config_env_files):
    with_agent = rbs._env_file_values(include_agent_env=True)
    without_agent = rbs._env_file_values(include_agent_env=False)
    assert with_agent["AGENT_LLAMA_BASE_URL"] == "http://localhost:8006/v1"
    assert "AGENT_LLAMA_BASE_URL" not in without_agent
    # app config still applies in both cases
    assert without_agent["DEFAULT_PII_DETECTION_MODEL"] == "spacy"


def test_preparse_surfaces():
    assert rbs._preparse_surfaces(["--surfaces", "main"]) == {"main"}
    assert rbs._preparse_surfaces(["--surfaces=main"]) == {"main"}
    assert rbs._preparse_surfaces(["--surfaces", "main,harness"]) == {"main", "harness"}
    assert rbs._preparse_surfaces([]) == {"agent", "main"}
    # unparseable input falls back to the safe default (agentic) so the full
    # parser can report the real error
    assert rbs._preparse_surfaces(["--surfaces", "bogus"]) == {"agent", "main"}


def test_parse_pii_method_by_case():
    pairs = [
        "difficult_ocr_professor_email_llm_pii=LLM (AWS Bedrock)",
        "some_case=AWS Comprehend",
    ]
    assert rbs._parse_pii_method_by_case(pairs) == {
        "difficult_ocr_professor_email_llm_pii": "LLM (AWS Bedrock)",
        "some_case": "AWS Comprehend",
    }
    assert rbs._parse_pii_method_by_case([]) == {}
    assert rbs._parse_pii_method_by_case(None) == {}
    with pytest.raises(ValueError):
        rbs._parse_pii_method_by_case(["missing-equals"])
    with pytest.raises(ValueError):
        rbs._parse_pii_method_by_case(["=AWS Comprehend"])


def test_pii_method_case_flag_parses():
    args = rbs._build_parser(include_agent_env=False).parse_args(
        [
            "--surfaces",
            "main",
            "--pii-method-case",
            "difficult_ocr_professor_email_llm_pii=LLM (AWS Bedrock)",
        ]
    )
    assert rbs._parse_pii_method_by_case(args.pii_method_case) == {
        "difficult_ocr_professor_email_llm_pii": "LLM (AWS Bedrock)"
    }


def test_apply_per_case_pii_method():
    from dataclasses import replace

    from derive_app_eval_instructions import AppEvalRedactionSettings

    base = AppEvalRedactionSettings(pii_identification_method="AWS Comprehend")
    mapping = {"case_a": "LLM (AWS Bedrock)"}
    overridden = rbs._apply_per_case_pii_method(base, "case_a", mapping)
    assert overridden.pii_identification_method == "LLM (AWS Bedrock)"
    # original untouched (frozen dataclass semantics via replace)
    assert base.pii_identification_method == "AWS Comprehend"
    # other cases keep the suite-wide method
    kept = rbs._apply_per_case_pii_method(base, "case_b", mapping)
    assert kept.pii_identification_method == "AWS Comprehend"
    # no mapping -> unchanged object
    assert rbs._apply_per_case_pii_method(base, "case_a", None) is base
    assert replace(base).pii_identification_method == "AWS Comprehend"


def _fake_validator(bad_urls):
    def validate(url, *, timeout_s=5.0):
        return None if url not in bad_urls else f"unreachable: {url}"

    return validate


def test_repair_openai_base_url_swaps_unreachable_shell_value(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://llama-inference:8080/v1")
    monkeypatch.setenv("AGENT_LLAMA_BASE_URL", "http://localhost:8001/v1")
    written = rbs._repair_deepeval_openai_base_url_for_host(
        include_agent_env=True,
        validator=_fake_validator({"http://llama-inference:8080/v1"}),
    )
    assert written == "http://localhost:8001/v1"
    assert os.environ["DEEPEVAL_OPENAI_BASE_URL"] == "http://localhost:8001/v1"


def test_repair_openai_base_url_keeps_reachable_value(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("AGENT_LLAMA_BASE_URL", "http://localhost:8001/v1")
    written = rbs._repair_deepeval_openai_base_url_for_host(
        include_agent_env=True, validator=_fake_validator(set())
    )
    assert written is None
    assert os.environ["DEEPEVAL_OPENAI_BASE_URL"] == "http://localhost:8001/v1"


def test_repair_openai_base_url_noop_for_main_only(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://llama-inference:8080/v1")
    monkeypatch.setenv("AGENT_LLAMA_BASE_URL", "http://localhost:8001/v1")
    written = rbs._repair_deepeval_openai_base_url_for_host(
        include_agent_env=False,
        validator=_fake_validator({"http://llama-inference:8080/v1"}),
    )
    assert written is None
    assert os.environ["DEEPEVAL_OPENAI_BASE_URL"] == "http://llama-inference:8080/v1"


def test_repair_openai_base_url_noop_when_both_unreachable(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://llama-inference:8080/v1")
    monkeypatch.setenv("AGENT_LLAMA_BASE_URL", "http://localhost:9999/v1")
    written = rbs._repair_deepeval_openai_base_url_for_host(
        include_agent_env=True,
        validator=_fake_validator(
            {"http://llama-inference:8080/v1", "http://localhost:9999/v1"}
        ),
    )
    assert written is None
    assert os.environ["DEEPEVAL_OPENAI_BASE_URL"] == "http://llama-inference:8080/v1"


def test_parser_accepts_openai_base_url_flag():
    parser = rbs._build_parser(include_agent_env=True)
    args = parser.parse_args(["--deepeval-openai-base-url", "http://localhost:8001/v1"])
    assert args.deepeval_openai_base_url == "http://localhost:8001/v1"


def test_openai_base_url_override_forces_env(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://llama-inference:8080/v1")
    # Reachable loopback URL passes validation without network dependence.
    err = rbs._apply_deepeval_openai_base_url_override(
        "http://127.0.0.1:9/v1", explicit=True
    )
    # Port 9 is almost certainly closed -> validation error, env untouched.
    assert err is not None
    assert os.environ["DEEPEVAL_OPENAI_BASE_URL"] == "http://llama-inference:8080/v1"


def test_openai_base_url_override_noop_when_not_explicit(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://llama-inference:8080/v1")
    err = rbs._apply_deepeval_openai_base_url_override(
        "http://localhost:8001/v1", explicit=False
    )
    assert err is None
    assert os.environ["DEEPEVAL_OPENAI_BASE_URL"] == "http://llama-inference:8080/v1"


def test_openai_base_url_override_sets_env_on_success(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_OPENAI_BASE_URL", "http://llama-inference:8080/v1")
    monkeypatch.setattr(
        rbs, "_validate_llm_base_url", lambda url, *, timeout_s=5.0: None
    )
    err = rbs._apply_deepeval_openai_base_url_override(
        "http://localhost:8001/v1", explicit=True
    )
    assert err is None
    assert os.environ["DEEPEVAL_OPENAI_BASE_URL"] == "http://localhost:8001/v1"


def test_parser_accepts_openai_model_flag():
    parser = rbs._build_parser(include_agent_env=True)
    args = parser.parse_args(["--deepeval-openai-model", "unsloth/Qwen3.8-27B-GGUF"])
    assert args.deepeval_openai_model == "unsloth/Qwen3.8-27B-GGUF"


def test_openai_model_override_forces_env(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_OPENAI_MODEL_NAME", "unsloth/Qwen4-35B-A3B-GGUF")
    rbs._apply_deepeval_openai_model_override("unsloth/Qwen3.8-27B-GGUF", explicit=True)
    assert os.environ["DEEPEVAL_OPENAI_MODEL_NAME"] == "unsloth/Qwen3.8-27B-GGUF"


def test_openai_model_override_noop_when_not_explicit(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_OPENAI_MODEL_NAME", "unsloth/Qwen4-35B-A3B-GGUF")
    rbs._apply_deepeval_openai_model_override(
        "unsloth/Qwen3.8-27B-GGUF", explicit=False
    )
    assert os.environ["DEEPEVAL_OPENAI_MODEL_NAME"] == "unsloth/Qwen4-35B-A3B-GGUF"


def test_warn_judge_model_mismatch(monkeypatch, capsys):
    monkeypatch.setenv("DEEPEVAL_OPENAI_MODEL_NAME", "unsloth/Qwen4-35B-A3B-GGUF")
    monkeypatch.setenv("AGENT_DEFAULT_MODEL", "unsloth/Qwen3.8-27B-GGUF")
    rbs._warn_judge_model_mismatch()
    out = capsys.readouterr().out
    assert (
        "Qwen4-35B" in out and "Qwen3.8-27B" in out and "--deepeval-openai-model" in out
    )


def test_warn_judge_model_mismatch_silent_when_aligned(monkeypatch, capsys):
    monkeypatch.setenv("DEEPEVAL_OPENAI_MODEL_NAME", "unsloth/Qwen3.8-27B-GGUF")
    monkeypatch.setenv("AGENT_DEFAULT_MODEL", "unsloth/Qwen3.8-27B-GGUF")
    rbs._warn_judge_model_mismatch()
    assert capsys.readouterr().out == ""


def test_wait_for_http_models_ready():
    class FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    calls = []

    def opener(url, timeout=5):
        calls.append(url)
        return FakeResp()

    assert (
        rbs._wait_for_http_models(
            "http://localhost:8001/v1", timeout_s=5, opener=opener
        )
        is None
    )
    assert calls == ["http://localhost:8001/v1/models"]


def test_wait_for_http_models_retries_until_deadline():
    def opener(url, timeout=5):
        raise OSError("connection refused")

    err = rbs._wait_for_http_models(
        "http://localhost:8001/v1", timeout_s=0.1, opener=opener
    )
    assert err is not None and "not ready" in err and "connection refused" in err


def test_flag_set_env_key_survives_agent_env_apply(fake_agent_env_repo, monkeypatch):
    """An explicitly typed CLI flag (recorded post-snapshot) must not be
    clobbered by config/agent.env's value for the same key."""
    (fake_agent_env_repo / "config" / "agent.env").write_text(
        "AGENT_LLAMA_BASE_URL=http://localhost:8001/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(rbs, "_FLAG_SET_ENV_KEYS", set())
    monkeypatch.setenv("AGENT_LLAMA_BASE_URL", "http://localhost:8002/v1")
    rbs._flag_set("AGENT_LLAMA_BASE_URL")
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ["AGENT_LLAMA_BASE_URL"] == "http://localhost:8002/v1"


def test_agent_env_apply_still_overrides_non_flag_keys(
    fake_agent_env_repo, monkeypatch
):
    (fake_agent_env_repo / "config" / "agent.env").write_text(
        "AGENT_LLAMA_BASE_URL=http://localhost:8001/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(rbs, "_FLAG_SET_ENV_KEYS", set())
    monkeypatch.delenv("AGENT_LLAMA_BASE_URL", raising=False)
    rbs._apply_agent_env_for_agentic_surfaces({"agent"})
    assert os.environ["AGENT_LLAMA_BASE_URL"] == "http://localhost:8001/v1"


def test_fail_fast_skipped_for_harness_only_surface() -> None:
    # Harness drives the AgentCore Bedrock agent (AGENTCORE_HARNESS_ARN), never
    # AGENT_LLAMA_BASE_URL — an unreachable local URL must not fail the run.
    assert (
        rbs._should_fail_fast_on_llm_base_url(
            {"harness"}, "http://localhost:8006/v1", False
        )
        is False
    )


def test_fail_fast_applies_for_agent_surface() -> None:
    assert (
        rbs._should_fail_fast_on_llm_base_url(
            {"agent"}, "http://localhost:8006/v1", False
        )
        is True
    )
    assert (
        rbs._should_fail_fast_on_llm_base_url(
            {"agent", "harness"}, "http://localhost:8006/v1", False
        )
        is True
    )


def test_fail_fast_applies_for_explicit_flag_and_main_only() -> None:
    assert (
        rbs._should_fail_fast_on_llm_base_url(
            {"harness"}, "http://localhost:8006/v1", True
        )
        is True
    )
    assert (
        rbs._should_fail_fast_on_llm_base_url(
            {"main"}, "http://localhost:8006/v1", False
        )
        is False
    )
    assert rbs._should_fail_fast_on_llm_base_url({"agent"}, None, False) is False


def test_ocr_bbox_iou_threshold_flag_recorded_and_typed() -> None:
    parser = rbs._build_parser(include_agent_env=False)
    args = parser.parse_args(["--surfaces", "main", "--ocr-bbox-iou-threshold", "0.5"])
    assert args.ocr_bbox_iou_threshold == 0.5
    assert "--ocr-bbox-iou-threshold" in (args._explicit_flags or set())


def test_ocr_bbox_iou_threshold_defaults_to_env(monkeypatch) -> None:
    monkeypatch.setitem(rbs._PRISTINE_ENV, "AGENT_EVAL_OCR_IOU_THRESHOLD", "0.3")
    parser = rbs._build_parser(include_agent_env=False)
    args = parser.parse_args(["--surfaces", "main"])
    assert args.ocr_bbox_iou_threshold == 0.3
    assert "--ocr-bbox-iou-threshold" not in (
        getattr(args, "_explicit_flags", None) or set()
    )


def test_ocr_bbox_iou_threshold_unset_by_default(monkeypatch) -> None:
    monkeypatch.delitem(
        rbs._PRISTINE_ENV, "AGENT_EVAL_OCR_IOU_THRESHOLD", raising=False
    )
    parser = rbs._build_parser(include_agent_env=False)
    args = parser.parse_args(["--surfaces", "main"])
    assert args.ocr_bbox_iou_threshold is None


def test_model_quant_temperature_flags_parse() -> None:
    parser = rbs._build_parser(include_agent_env=False)
    args = parser.parse_args(
        [
            "--surfaces",
            "main",
            "--model-quant",
            "UD-IQ4_XS",
            "--model-temperature",
            "1.0",
        ]
    )
    assert args.model_quant == "UD-IQ4_XS"
    assert args.model_temperature == "1.0"


def test_resolve_model_quant_prefers_explicit() -> None:
    assert (
        rbs._resolve_model_quant(
            "UD-Q5_K_XL", "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS", None
        )
        == "UD-Q5_K_XL"
    )


def test_resolve_model_quant_from_model_suffix() -> None:
    assert (
        rbs._resolve_model_quant(None, "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS", None)
        == "UD-IQ4_XS"
    )
    assert (
        rbs._resolve_model_quant(None, None, "unsloth/Muse-Glimmer-1.5-30B-GGUF") == ""
    )
    assert rbs._resolve_model_quant("", "", "") == ""


def test_parse_llama_server_cmd_suffix_and_hf_file_and_temp() -> None:
    cmd = [
        "-hf",
        "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
        "--mmproj-url",
        "https://example/mmproj.gguf",
        "--temp",
        "1.0",
        "--top-k",
        "20",
    ]
    parsed = rbs._parse_llama_server_cmd(cmd)
    assert parsed["model_repo"] == "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"
    assert parsed["quant"] == "UD-IQ4_XS"
    assert parsed["temp"] == "1.0"


def test_parse_llama_server_cmd_hf_file_fallback() -> None:
    cmd = [
        "-hf",
        "unsloth/Qwen3.8-27B-GGUF",
        "--hf-file",
        "Qwen3.8-27B-UD-Q4_K_XL.gguf",
        "--temp",
        "0.6",
    ]
    parsed = rbs._parse_llama_server_cmd(cmd)
    assert parsed["quant"] == "Qwen3.8-27B-UD-Q4_K_XL"
    assert parsed["hf_file"] == "Qwen3.8-27B-UD-Q4_K_XL.gguf"
    assert parsed["temp"] == "0.6"


def test_detect_running_llama_server_prefers_matching_repo(monkeypatch) -> None:
    import json as _json
    import subprocess as _sp

    class _R:
        def __init__(self, stdout):
            self.stdout = stdout

    def fake_run(args, **kwargs):
        if args[:2] == ["docker", "ps"]:
            return _R("abc123 ghcr.io/ggml-org/llama.cpp:server-cuda13\n")
        if args[:2] == ["docker", "inspect"]:
            return _R(
                _json.dumps(
                    [
                        {
                            "Config": {
                                "Cmd": [
                                    "-hf",
                                    "unsloth/Qwen3.8-27B-GGUF",
                                    "--hf-file",
                                    "Qwen3.8-27B-UD-Q4_K_XL.gguf",
                                    "--temp",
                                    "0.6",
                                ]
                            },
                        }
                    ]
                )
            )
        raise AssertionError(args)

    monkeypatch.setattr(_sp, "run", fake_run)
    det = rbs._detect_running_llama_server(prefer_repo="unsloth/Qwen3.8-27B-GGUF")
    assert det["quant"] == "Qwen3.8-27B-UD-Q4_K_XL"
    assert det["temp"] == "0.6"


def test_detect_running_llama_server_no_docker(monkeypatch) -> None:
    import subprocess as _sp

    def fake_run(args, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(_sp, "run", fake_run)
    assert rbs._detect_running_llama_server() == {}
