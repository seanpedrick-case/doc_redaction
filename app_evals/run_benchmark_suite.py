#!/usr/bin/env python3
"""Run standardized benchmark: gold cases on LangGraph agent, main app, and/or AgentCore harness.

Surfaces partition the gold set by folder suffix: agent/harness run only on
``*_agentic`` cases; main runs all other eligible cases.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

# Snapshot the process environment before any project import can populate config
# defaults into os.environ (tools.config's get_or_create_env_var writes defaults
# back). Stack-flag fallbacks read this snapshot plus the app config env file, so an
# unset knob never becomes a code-default "override" of the per-case gold settings.
_PRISTINE_ENV = dict(os.environ)

# Env keys written by this module's own CLI-flag application in main() (after the
# _PRISTINE_ENV snapshot). config/agent.env must NOT clobber these — an explicitly
# typed flag outranks every env file.
_FLAG_SET_ENV_KEYS: set[str] = set()


def _flag_set(key: str) -> None:
    """Record an env key written by a CLI flag application (post-snapshot)."""
    _FLAG_SET_ENV_KEYS.add(key)


SurfaceChoice = Literal["agent", "main", "harness"]

_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from benchmark_cases import (  # noqa: E402
    CaseReadiness,
    audit_benchmark_gold_cases,
    case_readiness,
    default_gold_root,
    discover_benchmark_gold_cases,
)
from benchmark_stack import (  # noqa: E402
    BenchmarkStackOverrides,
    agent_ocr_tool_value,
    apply_benchmark_overrides,
    effective_ocr_method_label,
    llm_pii_skip_reason,
    overrides_from_argv,
)
from derive_app_eval_instructions import (  # noqa: E402
    AppEvalRedactionSettings,
    settings_from_json,
)
from run_agent_regression import (  # noqa: E402
    _ensure_agent_imports,
    resolve_gold_case_pdf,
    run_regression,
)


def _repo_root() -> Path:
    repo, _, _ = _ensure_agent_imports()
    return repo


def _app_config_env_file() -> Path:
    raw = (_PRISTINE_ENV.get("APP_CONFIG_PATH") or "").strip()
    repo = Path(__file__).resolve().parents[1]
    if raw:
        candidate = Path(raw).expanduser()
        return candidate if candidate.is_absolute() else (repo / candidate)
    return repo / "config" / "app_config.env"


def _agent_config_env_file() -> Path:
    """Agent config file (config/agent.env, legacy pi_agent.env)."""
    config_dir = Path(__file__).resolve().parents[1] / "config"
    for name in ("agent.env", "pi_agent.env"):
        candidate = config_dir / name
        if candidate.is_file():
            return candidate
    return config_dir / "agent.env"


def _env_file_values(*, include_agent_env: bool = True) -> dict[str, str]:
    """
    Values from the config env files: the app config file (APP_CONFIG_PATH or
    config/app_config.env) first, then config/agent.env (legacy pi_agent.env) as a
    lower-priority layer for agent-side variables like DOC_REDACTION_GRADIO_URL.
    ``include_agent_env=False`` drops the agent.env layer entirely — used when the
    selected surfaces are main-only, so agent-side defaults (e.g.
    AGENT_LLAMA_BASE_URL) never leak into a run that will not use the agent LLM.
    """
    try:
        from dotenv import dotenv_values
    except ImportError:
        return {}
    paths = [_app_config_env_file()]
    if include_agent_env:
        paths.append(_agent_config_env_file())
    values: dict[str, str] = {}
    for path in paths:
        try:
            if not path.is_file():
                continue
            for key, value in dotenv_values(str(path)).items():
                if value is not None and key not in values:
                    values[key] = value or ""
        except Exception:
            continue
    return values


def _env_first(*names: str) -> str:
    """First non-empty live env value among ``names`` (new names before legacy)."""
    for name in names:
        raw = (os.environ.get(name) or "").strip()
        if raw:
            return raw
    return ""


def _env_default(*names: str, include_agent_env: bool = True) -> str | None:
    """
    Fallback value for a CLI flag: the first non-empty of ``names`` found in the
    real process environment (snapshot taken before project imports), then in the
    config env files (app config, then agent.env unless ``include_agent_env`` is
    False). Returns None when unset, so per-case gold settings stay in charge
    unless the user explicitly sets a flag or env var.
    """
    for name in names:
        value = (_PRISTINE_ENV.get(name) or "").strip()
        if value:
            return value
    file_values = _env_file_values(include_agent_env=include_agent_env)
    for name in names:
        value = (file_values.get(name) or "").strip()
        if value:
            return value
    return None


_PII_LLM_MODEL_ENV_KEYS = (
    "CLOUD_LLM_PII_MODEL_CHOICE",
    "CLOUD_LLM_PII_CUSTOM_INSTRUCTIONS_MODEL_CHOICE",
    "INFERENCE_SERVER_LLM_PII_MODEL_CHOICE",
)


def _export_pii_llm_model_env(model: str) -> dict[str, str | None]:
    """Point the LLM PII model env vars at *model*; returns previous values.

    ``--pii-llm-model`` maps to cli_redact's ``--llm_model_choice`` /
    ``--inference_server_pii_model``, but the Bedrock PII route reads its model
    from ``CLOUD_LLM_PII_MODEL_CHOICE`` / ``CLOUD_LLM_PII_CUSTOM_INSTRUCTIONS_MODEL_CHOICE``
    and the inference-server PII route from ``INFERENCE_SERVER_LLM_PII_MODEL_CHOICE``
    at import time (tools/llm_entity_detection.py, tools/file_redaction.py). Those
    load with ``load_dotenv(override=False)``, so a real env var wins over config
    files — set them before tools.config is imported and the flag actually
    controls the model used (subprocess runs; in-process runs rebind the constants
    via cli_redact's override helpers).
    """
    prev = {k: os.environ.get(k) for k in _PII_LLM_MODEL_ENV_KEYS}
    for key in _PII_LLM_MODEL_ENV_KEYS:
        os.environ[key] = model
    return prev


def _restore_env(prev: dict[str, str | None]) -> None:
    for key, value in prev.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _export_vlm_model_env(model: str) -> dict[str, str | None]:
    """Point the cloud/hybrid VLM OCR model env var at *model*; returns previous.

    Same import-time binding as the PII LLM vars: the Bedrock/hybrid OCR route
    reads ``CLOUD_VLM_MODEL_CHOICE`` when tools.config is imported, and
    ``load_dotenv(override=False)`` keeps a real env var over config files.
    Only applies to non-inference-server OCR routes (those use
    ``inference_server_vlm_model`` instead — see ``_settings_to_cli_args``).
    """
    prev = {"CLOUD_VLM_MODEL_CHOICE": os.environ.get("CLOUD_VLM_MODEL_CHOICE")}
    os.environ["CLOUD_VLM_MODEL_CHOICE"] = model
    return prev


def _inference_server_ocr_route(
    overrides: BenchmarkStackOverrides | None,
    settings: Any = None,
) -> bool:
    """True when the effective OCR route is an inference-server engine (local or
    text-extraction label), which uses ``inference_server_vlm_model`` rather than
    ``CLOUD_VLM_MODEL_CHOICE`` for its VLM second pass."""
    local = (
        (getattr(settings, "chosen_local_ocr_model", "") if settings else "")
        or (overrides.chosen_local_ocr_model if overrides else "")
        or ""
    ).casefold()
    text = (
        (getattr(settings, "text_extraction_method", "") if settings else "")
        or (overrides.text_extraction_method if overrides else "")
        or ""
    ).casefold()
    return (
        "inference-server" in local
        or "inference server" in local
        or "inference-server" in text
        or "inference server" in text
    )


def _apply_gradio_url_env(url: str | None) -> None:
    """
    Point the agent surface at a given main-app URL by setting
    ``DOC_REDACTION_GRADIO_URL`` (read on each call by the agent tools, so setting
    it here — before ``run_regression`` imports the agent stack — takes effect).
    None/empty is a no-op.
    """
    value = (url or "").strip().rstrip("/")
    if value:
        os.environ["DOC_REDACTION_GRADIO_URL"] = value
        _flag_set("DOC_REDACTION_GRADIO_URL")


def _apply_llm_base_url_env(
    url: str | None, *, force_openai_base_url: bool = False
) -> None:
    """
    Point the OpenAI-compatible agent orchestrator LLM (Pi ``llama-cpp`` provider,
    LangGraph ``ChatOpenAI``, DeepEval judge) at a given inference-server URL by
    setting ``AGENT_LLAMA_BASE_URL`` (``/v1`` is appended by the consumers when
    missing). ``DEEPEVAL_OPENAI_BASE_URL`` is set too unless already configured — or is
    forced when the flag was given explicitly on the command line
    (*force_openai_base_url*), so a stale ``DEEPEVAL_OPENAI_BASE_URL`` from the shell/config
    (e.g. an in-network ``llama-inference`` alias) cannot send the DeepEval judge
    to an unreachable host. This runs in ``main()`` before ``run_regression``
    imports the agent stack; if ``pi_agent_config`` was already imported (it
    resolves the URL at import time), its constant is updated as well.
    None/empty is a no-op.
    """
    value = (url or "").strip().rstrip("/")
    if not value:
        return
    os.environ["AGENT_LLAMA_BASE_URL"] = value
    _flag_set("AGENT_LLAMA_BASE_URL")
    # The huggingface provider reads AGENT_HF_BASE_URL (LangGraph _build_llm /
    # pi resolve_hf_base_url), not AGENT_LLAMA_BASE_URL; mirror the flag there so
    # --llm-base-url also selects the endpoint for --provider huggingface runs.
    # Only HF-provider code paths read this variable.
    os.environ["AGENT_HF_BASE_URL"] = value
    _flag_set("AGENT_HF_BASE_URL")
    # Pass 2 VLM tool (vlm_page_review) reads AGENT_VLM_BASE_URL and appends
    # /v1/chat/completions itself. Default it to the same host-reachable inference
    # server as the agent LLM (stripping a trailing /v1); an explicitly set
    # AGENT_VLM_BASE_URL (e.g. the in-network llama-inference alias in Docker) wins.
    vlm_base = value[:-3] if value.endswith("/v1") else value
    os.environ.setdefault("AGENT_VLM_BASE_URL", vlm_base)
    if force_openai_base_url:
        os.environ["DEEPEVAL_OPENAI_BASE_URL"] = value
        _flag_set("DEEPEVAL_OPENAI_BASE_URL")
    else:
        os.environ.setdefault("DEEPEVAL_OPENAI_BASE_URL", value)
    try:
        import pi_agent_config

        pi_agent_config.LLAMA_BASE_URL = (
            value if value.endswith("/v1") else f"{value}/v1"
        )
    except ImportError:
        pass


def _should_fail_fast_on_llm_base_url(
    surfaces: set[str], llm_base_url: str | None, explicit: bool
) -> bool:
    """Whether the agent-LLM base URL must pass the TCP fail-fast check.

    Only the ``agent`` surface (langgraph/pi orchestrator) calls
    ``AGENT_LLAMA_BASE_URL``, and an explicitly typed ``--llm-base-url`` is always
    validated. Main-only runs inherit ``DEEPEVAL_OPENAI_BASE_URL`` from the app config
    (judge / app VLM, not an agent endpoint), and harness-only runs drive the AgentCore
    Bedrock agent (``AGENTCORE_HARNESS_ARN``), which never uses the URL — neither should
    be connection-checked.
    """
    return bool(llm_base_url) and ("agent" in surfaces or explicit)


def _validate_llm_base_url(url: str, *, timeout_s: float = 5.0) -> str | None:
    """
    Fail-fast check for ``--llm-base-url``: the host must resolve and accept a TCP
    connection, because the agent orchestrator LLM and the DeepEval judge both use
    this URL. Returns an error message, or None when reachable.
    """
    import socket
    from urllib.parse import urlparse

    raw = (url or "").strip()
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = parsed.hostname
    if not host:
        return f"--llm-base-url {raw!r} has no host"
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        return f"--llm-base-url {raw!r} has an invalid port ({exc})"
    # create_connection resolves host+port itself and accepts IPv4/IPv6 alike
    # (passing a raw getaddrinfo sockaddr breaks on 4-tuple IPv6 addresses).
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return None
    except socket.gaierror as exc:
        return (
            f"--llm-base-url {raw!r}: host {host!r} does not resolve ({exc}); "
            "the agent LLM and DeepEval judge cannot use this URL"
        )
    except OSError as exc:
        return (
            f"--llm-base-url {raw!r}: cannot connect to {host}:{port} ({exc}); "
            "the agent LLM and DeepEval judge cannot use this URL"
        )


def _wait_for_http_models(
    url: str, *, timeout_s: float = 180.0, opener=None
) -> str | None:
    """
    Wait until the OpenAI-compatible server answers HTTP 200 on ``/v1/models``.

    A bare TCP connect succeeds as soon as the container's port is published,
    while the model may still be loading — connections then fail later with
    ``ConnectError('All connection attempts failed')``. Returns an error
    message, or None once the endpoint answers.
    """
    import time
    import urllib.request

    base = (url or "").strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    models_url = f"{base}/v1/models"
    open_url = opener or urllib.request.urlopen
    deadline = time.monotonic() + timeout_s
    last_error = ""
    while time.monotonic() < deadline:
        try:
            with open_url(models_url, timeout=5) as resp:
                if resp.status == 200:
                    return None
                last_error = f"HTTP {resp.status}"
        except Exception as exc:  # noqa: BLE001 - report and retry until deadline
            last_error = str(exc)
        time.sleep(2.0)
    return f"{models_url} not ready after {timeout_s:.0f}s ({last_error})"


def _apply_deepeval_openai_base_url_override(
    openai_base_url: str | None, *, explicit: bool
) -> str | None:
    """
    Force ``DEEPEVAL_OPENAI_BASE_URL`` when ``--deepeval-openai-base-url`` was typed explicitly.

    Returns a validation error string (unreachable host) or None. The value is
    written to ``os.environ`` unconditionally, so it beats the shell environment
    and both config env files.
    """
    if not (openai_base_url and explicit):
        return None
    url_error = _validate_llm_base_url(openai_base_url)
    if url_error:
        return url_error
    os.environ["DEEPEVAL_OPENAI_BASE_URL"] = openai_base_url.strip()
    _flag_set("DEEPEVAL_OPENAI_BASE_URL")
    return None


def _apply_deepeval_openai_model_override(
    openai_model: str | None, *, explicit: bool
) -> None:
    """Force ``DEEPEVAL_OPENAI_MODEL_NAME`` when ``--deepeval-openai-model`` was typed explicitly.

    ``config/app_config.env`` is loaded into the process env before agent.env is
    applied, and agent.env only fills keys absent from the real env — so a stale
    model pinned in app_config.env otherwise wins. An explicit flag overrides all.
    """
    if openai_model and explicit:
        os.environ["DEEPEVAL_OPENAI_MODEL_NAME"] = openai_model.strip()
        _flag_set("DEEPEVAL_OPENAI_MODEL_NAME")


def _warn_judge_model_mismatch() -> None:
    """Note when the judge model differs from the agent orchestrator model."""
    judge_model = _env_first("DEEPEVAL_OPENAI_MODEL_NAME", "OPENAI_MODEL_NAME")
    agent_model = (
        os.environ.get("AGENT_DEFAULT_MODEL")
        or os.environ.get("AGENT_LLAMA_MODEL_ID")
        or ""
    ).strip()
    if judge_model and agent_model and judge_model != agent_model:
        print(
            f"Note: DeepEval judge model DEEPEVAL_OPENAI_MODEL_NAME={judge_model} differs "
            f"from agent model {agent_model}; pass --deepeval-openai-model to align them.",
            flush=True,
        )


def _repair_deepeval_openai_base_url_for_host(
    *,
    include_agent_env: bool,
    validator=_validate_llm_base_url,
) -> str | None:
    """
    The DeepEval judge (``USE_DEEPEVAL_OPENAI_MODEL=1``) prefers ``DEEPEVAL_OPENAI_BASE_URL``. A
    stale shell-exported value — e.g. the in-network ``llama-inference`` alias,
    which only resolves inside the compose network — makes every judge call
    fail with ``Connection error. (cause: ConnectError('All connection
    attempts failed'))`` on host runs. On agentic runs, if ``DEEPEVAL_OPENAI_BASE_URL``
    is unreachable from the host but ``AGENT_LLAMA_BASE_URL`` is reachable, aim
    the judge at the latter. Returns the URL written, or None.
    """
    if not include_agent_env:
        return None
    openai_url = _env_first("DEEPEVAL_OPENAI_BASE_URL", "OPENAI_BASE_URL")
    agent_url = (os.environ.get("AGENT_LLAMA_BASE_URL") or "").strip()
    if (
        openai_url
        and agent_url
        and openai_url.rstrip("/") != agent_url.rstrip("/")
        and validator(openai_url)
        and not validator(agent_url)
    ):
        os.environ["DEEPEVAL_OPENAI_BASE_URL"] = agent_url
        print(
            f"DEEPEVAL_OPENAI_BASE_URL {openai_url} is unreachable from the host; "
            f"pointing the DeepEval judge at AGENT_LLAMA_BASE_URL={agent_url}",
            flush=True,
        )
        return agent_url
    return None


def _is_hf_router_host(url: str) -> bool:
    """True when *url* points at Hugging Face's inference router host."""
    try:
        from urllib.parse import urlparse

        host = (urlparse(str(url)).hostname or "").lower()
    except Exception:
        return False
    return host == "router.huggingface.co" or host.endswith(".huggingface.co")


def _apply_vlm_endpoint_env(llm_base_url: str | None, model: str | None) -> None:
    """
    When ``--llm-base-url`` points at an OpenAI-compatible inference server, also aim
    the main app's inference-server VLM (custom ``CUSTOM_VLM_*`` passes and hybrid OCR
    second pass) at the same server: ``INFERENCE_SERVER_API_URL`` gets the base URL
    with any trailing ``/v1`` stripped (the engine appends ``/v1/...`` itself), and the
    VLM model name gets ``--model``. Must run before ``tools.config`` is first imported
    (it reads ``os.environ`` via ``get_or_create_env_var``); the subprocess main leg
    inherits these through the copied environment and ``load_dotenv(override=False)``.
    """
    value = (llm_base_url or "").strip().rstrip("/")
    if not value:
        return
    base = value[:-3] if value.endswith("/v1") else value
    os.environ["INFERENCE_SERVER_API_URL"] = base
    _flag_set("INFERENCE_SERVER_API_URL")
    # HF router endpoints authenticate with a bearer token. When the benchmark
    # already runs with HF_TOKEN set (e.g. for the agent surface), reuse it for
    # the main-app inference-server routes (PII LLM / hybrid OCR) unless
    # INFERENCE_SERVER_API_KEY was set explicitly — scoped to HF router hosts so
    # the token is never sent to any other endpoint.
    if (
        _is_hf_router_host(base)
        and not (os.environ.get("INFERENCE_SERVER_API_KEY") or "").strip()
        and (os.environ.get("HF_TOKEN") or "").strip()
    ):
        os.environ["INFERENCE_SERVER_API_KEY"] = os.environ["HF_TOKEN"].strip()
        _flag_set("INFERENCE_SERVER_API_KEY")
    if (model or "").strip():
        os.environ["DEFAULT_INFERENCE_SERVER_VLM_MODEL"] = model.strip()
        os.environ["INFERENCE_SERVER_MODEL_NAME"] = model.strip()
        _flag_set("DEFAULT_INFERENCE_SERVER_VLM_MODEL")
        _flag_set("INFERENCE_SERVER_MODEL_NAME")


def _git_commit_short() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=_repo_root(),
            timeout=10,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def _new_suite_id() -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    sha = _git_commit_short()
    return f"bench_{stamp}_{sha}" if sha else f"bench_{stamp}"


def _parse_surfaces(raw: str) -> set[SurfaceChoice]:
    parts = {p.strip().lower() for p in raw.split(",") if p.strip()}
    allowed = {"agent", "main", "harness"}
    bad = parts - allowed
    if bad:
        raise ValueError(f"Unknown surfaces: {bad}; use agent, main, harness")
    if not parts:
        parts = allowed
    return parts  # type: ignore[return-value]


def resolve_benchmark_runs_root(eval_dir: Path, suite_id: str) -> Path:
    """
    Writable directory for per-suite artifacts (``eval/runs`` in dev).

    Docker ``redaction-app-llama`` mounts ``eval/outputs`` but often not
    ``eval/runs`` (image tree may be root-owned). Fall back to
    ``eval/outputs/benchmark_runs``, then ``OUTPUT_FOLDER``.
    """
    eval_dir = eval_dir.resolve()
    custom = (os.environ.get("BENCHMARK_RUNS_ROOT") or "").strip()
    if custom:
        base = Path(custom)
        if not base.is_absolute():
            base = (_repo_root() / custom).resolve()
        target = base / suite_id
        target.mkdir(parents=True, exist_ok=True)
        return target

    for base in (
        eval_dir / "runs",
        eval_dir / "outputs" / "benchmark_runs",
    ):
        try:
            base.mkdir(parents=True, exist_ok=True)
            probe = base / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except OSError:
            continue
        target = base / suite_id
        try:
            target.mkdir(parents=True, exist_ok=True)
            return target
        except OSError:
            continue

    fallback_base: Path
    try:
        from tools.config import OUTPUT_FOLDER

        fallback_base = Path(OUTPUT_FOLDER) / "benchmark_runs"
    except ImportError:
        fallback_base = Path("/tmp/doc_redaction_benchmark_runs")
    target = fallback_base / suite_id
    target.mkdir(parents=True, exist_ok=True)
    return target


def _parse_llama_server_cmd(cmd: list[str]) -> dict[str, str]:
    """Extract model repo / quant / hf-file / temperature from a llama.cpp
    server command list (as shown in docker-compose_llama_agentic.yml)."""
    out = {"model_repo": "", "quant": "", "hf_file": "", "temp": ""}
    args = [str(a) for a in cmd]
    for i, a in enumerate(args):
        nxt = args[i + 1] if i + 1 < len(args) else ""
        if a == "-hf" and nxt:
            out["model_repo"] = nxt
            if ":" in nxt:
                out["quant"] = nxt.rsplit(":", 1)[1]
        elif a == "--hf-file" and nxt:
            out["hf_file"] = nxt
            if not out["quant"]:
                out["quant"] = nxt.rsplit(".", 1)[0]
        elif a == "--temp" and nxt:
            out["temp"] = nxt
    return out


def _detect_running_llama_server(prefer_repo: str = "") -> dict[str, str]:
    """Best-effort read of a running llama.cpp container's command via docker.

    Returns the parsed ``_parse_llama_server_cmd`` dict for the running model
    server (preferring one whose repo matches *prefer_repo*), or {} when docker
    is unavailable or no llama.cpp container is running. Never raises.
    """
    import subprocess

    try:
        ps = subprocess.run(
            ["docker", "ps", "--format", "{{.ID}} {{.Image}}"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    ids = [
        line.split()[0]
        for line in (ps.stdout or "").splitlines()
        if line.split() and "llama.cpp" in line
    ]
    if not ids:
        return {}
    try:
        insp = subprocess.run(
            ["docker", "inspect", *ids], capture_output=True, text=True, timeout=15
        )
        data = json.loads(insp.stdout or "[]")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return {}
    prefer = (prefer_repo or "").lower()
    best: dict[str, str] = {}
    for container in data:
        cmd = (container.get("Config") or {}).get("Cmd") or []
        parsed = _parse_llama_server_cmd(cmd)
        if not (parsed["model_repo"] or parsed["hf_file"]):
            continue
        if prefer and prefer in parsed["model_repo"].lower():
            return parsed
        if not best:
            best = parsed
    return best


def _resolve_model_quant(
    model_quant: str | None,
    model: str | None,
    chosen_ocr_model: str | None,
) -> str:
    """Quant file / :QUANT tag of the served local model.

    Explicit ``--model-quant`` (or $BENCHMARK_MODEL_QUANT) wins; otherwise derive
    the tag from a ":QUANT" suffix on the model name (e.g.
    ``unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`` -> ``UD-IQ4_XS``), matching the
    compose ``-hf repo:quant`` / ``--hf-file`` setting for that model service.
    """
    explicit = (model_quant or "").strip()
    if explicit:
        return explicit
    for cand in (model or "", chosen_ocr_model or ""):
        if ":" in cand:
            tag = cand.rsplit(":", 1)[1].strip()
            if tag:
                return tag
    return ""


def _set_benchmark_csv_env(suite_id: str, git_commit: str) -> None:
    os.environ["BENCHMARK_SUITE_ID"] = suite_id
    os.environ["BENCHMARK_GIT_COMMIT"] = git_commit
    os.environ.setdefault("AGENT_EVAL_RUN_SUMMARY_CSV", "1")
    os.environ["APP_EVAL_ENABLED"] = "1"
    os.environ.setdefault("APP_EVAL_RUN_SUMMARY_CSV", "1")


def _read_case_instructions(case_dir: Path) -> str:
    path = case_dir / "instructions.txt"
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def _harness_defaults_from_gold(
    case_dir: Path,
    overrides: BenchmarkStackOverrides | None = None,
) -> Any:
    """Map gold case artifacts to ``HarnessRunDefaults`` (main-app AgentCore, not LangGraph)."""
    repo = _repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from tools.agentcore_harness import HarnessRunDefaults

    settings_path = case_dir / "app_eval_settings.json"
    if settings_path.is_file():
        settings = apply_benchmark_overrides(
            settings_from_json(str(settings_path)), overrides
        )
        sig = list(settings.handwrite_signature_checkbox)
        ocr = effective_ocr_method_label(settings)
        pinned_ocr = agent_ocr_tool_value(overrides)
        if pinned_ocr:
            ocr = pinned_ocr
        return HarnessRunDefaults(
            ocr_method=ocr or "Local text",
            pii_method=(settings.pii_identification_method or "Local").strip(),
            redact_entities=settings.merged_entities(),
            allow_list=list(settings.allow_list),
            deny_list=list(settings.deny_list),
            handwrite_signature_checkbox=sig or None,
            page_min=int(settings.page_min or 0),
            page_max=int(settings.page_max or 0),
            pin_stack=_stack_pin_requested(overrides),
        )

    manifest: dict[str, Any] = {}
    manifest_path = case_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest = loaded
        except (OSError, json.JSONDecodeError):
            manifest = {}

    ocr = str(manifest.get("ocr_method") or "Local text").strip()
    pii = str(manifest.get("pii_method") or "Local").strip()
    if overrides:
        if overrides.text_extraction_method:
            ocr = overrides.text_extraction_method.strip()
        if overrides.pii_identification_method:
            pii = overrides.pii_identification_method.strip()
        if overrides.chosen_local_ocr_model:
            ocr = effective_ocr_method_label(
                AppEvalRedactionSettings(
                    text_extraction_method=ocr,
                    chosen_local_ocr_model=overrides.chosen_local_ocr_model,
                )
            )
    if "pin in agent" in ocr.casefold():
        ocr = "Local text"
    if "pin in agent" in pii.casefold():
        pii = "Local"
    pinned_ocr = agent_ocr_tool_value(overrides)
    if pinned_ocr:
        ocr = pinned_ocr
    return HarnessRunDefaults(
        ocr_method=ocr,
        pii_method=pii,
        pin_stack=_stack_pin_requested(overrides),
    )


def _stack_pin_requested(overrides: BenchmarkStackOverrides | None) -> bool:
    """True when CLI/env stack overrides should hard-pin the agent's doc_redact calls."""
    if overrides is None:
        return False
    return bool(
        overrides.text_extraction_method
        or overrides.chosen_local_ocr_model
        or overrides.pii_identification_method
    )


def _harness_configured() -> tuple[bool, str]:
    repo = _repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from tools.agentcore_harness import harness_feature_ready

    return harness_feature_ready()


def _accumulate_surface_outcome(
    rec: dict[str, Any],
    max_technical: int,
    any_qa_fail: bool,
) -> tuple[int, bool]:
    if rec.get("skipped"):
        return max_technical, any_qa_fail
    tech = int(rec.get("exit_code", 0) or 0)
    if tech != 0:
        max_technical = max(max_technical, tech)
    if rec.get("qa_completed") and rec.get("qa_pass") is False:
        any_qa_fail = True
    return max_technical, any_qa_fail


def _apply_qa_outcome(
    record: dict[str, Any],
    *,
    technical_exit: int,
    qa_pass: bool | None,
    message: str = "",
) -> dict[str, Any]:
    """``exit_code`` = run health only; ``qa_pass`` = gold/policy result (may be poor)."""
    record["exit_code"] = int(technical_exit)
    record["qa_pass"] = qa_pass
    record["qa_completed"] = qa_pass is not None
    if message:
        record["message"] = message
    return record


def _settings_to_cli_args(
    settings: AppEvalRedactionSettings,
    *,
    pdf_path: Path,
    output_dir: Path,
    whole_page_file: str | None = None,
    deny_list_file: str | None = None,
) -> dict[str, Any]:
    """Build ``cli_redact.main(direct_mode_args=...)`` for one main-app benchmark case."""
    repo = _repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    deny = list(settings.deny_list)
    allow = list(settings.allow_list)

    # Mirror the engine default (chosen_llm_entities falls back to the comprehend
    # list when unset): an empty llm_redact_entities would trip the "no standard
    # entities" guard in analyze_text even for non-LLM PII methods.
    llm_entities = list(settings.chosen_llm_entities)
    if not llm_entities:
        llm_entities = list(settings.chosen_redact_comprehend_entities)

    args: dict[str, Any] = {
        "input_file": [str(pdf_path.resolve())],
        "output_dir": str(output_dir.resolve()),
        "local_redact_entities": list(settings.chosen_redact_entities),
        "aws_redact_entities": list(settings.chosen_redact_comprehend_entities),
        "llm_redact_entities": llm_entities,
        "ocr_method": settings.text_extraction_method or "Local text",
        "pii_detector": settings.pii_identification_method or "Local",
        "page_min": int(settings.page_min or 0),
        "page_max": int(settings.page_max or 0),
        "text_extraction_only": bool(settings.text_extraction_only),
        "handwrite_signature_extraction": list(settings.handwrite_signature_checkbox),
        "custom_llm_instructions": settings.custom_llm_instructions or "",
        "app_eval": True,
        "save_to_user_folders": False,
    }
    if deny:
        args["deny_list"] = deny
    if allow:
        args["allow_list"] = allow
    if whole_page_file:
        args["redact_whole_page_file"] = whole_page_file
    if deny_list_file:
        args["deny_list_file"] = deny_list_file
    local_model = (settings.chosen_local_ocr_model or "").strip()
    if local_model:
        args["chosen_local_ocr_model"] = local_model
    ocr_model = (settings.chosen_ocr_model or "").strip()
    if ocr_model:
        local_key = local_model.casefold().replace("_", "-")
        if "inference-server" in local_key:
            args["inference_server_vlm_model"] = ocr_model
        else:
            args["vlm_model_choice"] = ocr_model
    pii_model = (settings.pii_llm_model or "").strip()
    if pii_model:
        pii_key = (
            (settings.pii_identification_method or "")
            .casefold()
            .replace("_", " ")
            .replace("-", " ")
        )
        if "inference server" in pii_key:
            args["inference_server_pii_model"] = pii_model
        else:
            args["llm_model_choice"] = pii_model
    # Effective inference-server VLM endpoint (set from --llm-base-url/--model in
    # main()); passed explicitly so it applies even if tools.config constants were
    # already imported before the env was updated.
    vlm_api_url = (os.environ.get("INFERENCE_SERVER_API_URL") or "").strip()
    if vlm_api_url:
        args["inference_server_api_url"] = vlm_api_url
    vlm_model = (os.environ.get("DEFAULT_INFERENCE_SERVER_VLM_MODEL") or "").strip()
    if vlm_model:
        args["inference_server_vlm_model"] = vlm_model
    return args


def _invoke_main_redact_subprocess(
    direct: dict[str, Any],
    *,
    app_config_path: str | None,
) -> int:
    """Fresh Python process so ``APP_CONFIG_PATH`` loads before ``tools.config``."""
    eval_dir = Path(__file__).resolve().parent
    child = eval_dir / "_benchmark_main_child.py"
    env = os.environ.copy()
    env["BENCHMARK_DIRECT_MODE_JSON"] = json.dumps(direct)
    if app_config_path:
        env["BENCHMARK_APP_CONFIG_PATH"] = str(
            Path(app_config_path).expanduser().resolve()
        )
    else:
        env.pop("BENCHMARK_APP_CONFIG_PATH", None)
    proc = subprocess.run(
        [sys.executable, str(child)],
        cwd=str(_repo_root()),
        env=env,
        check=False,
    )
    return int(proc.returncode or 0)


def _find_case_eval_summary(
    runs_root: Path,
    case_dir: Path,
    *,
    eval_root: Path | None = None,
) -> Path | None:
    """
    Newest eval summary belonging to *case_dir*: first scoped to the case's own
    folder under the suite runs root, then mirrored ``app_*`` runs matched on the
    ``gold_case`` recorded inside each summary (their folder names use the document,
    not the case). Never falls back to another case's summary. Returns None when
    the case produced no eval output.
    """
    case_key = case_dir.name
    candidates = sorted(
        runs_root.rglob("eval/run_*/eval_summary.json"),
        key=lambda p: p.stat().st_mtime,
    )
    scoped = [p for p in candidates if case_key in str(p)]
    if scoped:
        return scoped[-1]
    if eval_root is None:
        _, _, eval_root = _ensure_agent_imports()
    mirrored = sorted(
        (eval_root / "runs").glob("app_*/eval_summary.json"),
        key=lambda p: p.stat().st_mtime,
    )
    wanted_gold = str(case_dir.resolve())
    for candidate in reversed(mirrored):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if str(data.get("gold_case") or "") == wanted_gold:
            return candidate
    return None


def _parse_pii_method_by_case(pairs: list[str] | None) -> dict[str, str]:
    """Parse repeatable ``--pii-method-case CASE=PII_METHOD`` values into a dict."""
    mapping: dict[str, str] = {}
    for raw in pairs or []:
        case, sep, method = raw.partition("=")
        case = case.strip()
        method = method.strip()
        if not sep or not case or not method:
            raise ValueError(
                f"Invalid --pii-method-case {raw!r}; expected CASE=PII_METHOD "
                "e.g. --pii-method-case difficult_ocr_professor_email_llm_pii='LLM (AWS Bedrock)'"
            )
        mapping[case] = method
    return mapping


def _apply_per_case_pii_method(
    settings: Any,
    case_name: str,
    pii_method_by_case: dict[str, str] | None,
) -> Any:
    """Per-case PII method wins over the suite-wide --pii-method for this case."""
    method = (pii_method_by_case or {}).get(case_name)
    if not method:
        return settings
    return replace(settings, pii_identification_method=method)


def _repeat_run_name(case_name: str, repeat_index: int) -> str:
    """Run-dir name for one repetition: unchanged for the first, ``_r<N>`` after."""
    return case_name if repeat_index <= 1 else f"{case_name}_r{repeat_index}"


def _load_case_manifest(case_dir: Path) -> dict[str, Any]:
    manifest_path = case_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _resolve_gold_case_csv(case_dir: Path, name: Any) -> str | None:
    """Resolve a manifest CSV (deny list / whole-page list) to a real file path.

    Searches the case dir, repo root, and the bundled ``example_data`` folders
    (repo ``example_data/`` and packaged ``doc_redaction/example_data/``).
    """
    name = str(name or "").strip()
    if not name:
        return None
    root = case_dir.resolve()
    repo = _repo_root()
    for cand in (
        root / name,
        repo / name,
        repo / "example_data" / name,
        repo / "doc_redaction" / "example_data" / name,
    ):
        if cand.is_file():
            return str(cand.resolve())
    return None


def _run_main_surface(
    case_dir: Path,
    suite_id: str,
    runs_root: Path,
    overrides: BenchmarkStackOverrides | None = None,
    pii_method_by_case: dict[str, str] | None = None,
    repeat_index: int = 1,
) -> dict[str, Any]:
    """Redact via CLI then score with app post-run eval."""
    readiness = case_readiness(case_dir)
    record: dict[str, Any] = {
        "surface": "main",
        "case_id": readiness.case_id,
        "case_dir": str(case_dir),
        "skipped": False,
        "exit_code": 0,
        "run_dir": "",
        "eval_summary": "",
        "message": "",
    }
    if not readiness.main_surface_ready:
        record["skipped"] = True
        record["message"] = "main surface skipped: " + (
            "; ".join(readiness.notes) if readiness.notes else "not ready"
        )
        return record

    settings_path = case_dir / "app_eval_settings.json"
    native_settings = settings_from_json(str(settings_path))
    settings = apply_benchmark_overrides(native_settings, overrides)
    settings = _apply_per_case_pii_method(settings, case_dir.name, pii_method_by_case)
    skip_reason = llm_pii_skip_reason(native_settings, settings)
    if skip_reason:
        record["skipped"] = True
        record["message"] = skip_reason
        return record
    pdf_path = resolve_gold_case_pdf(case_dir)
    out_dir = runs_root / "main" / _repeat_run_name(case_dir.name, repeat_index)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = _load_case_manifest(case_dir)
    whole_page_file = _resolve_gold_case_csv(
        case_dir, manifest.get("whole_page_list_csv")
    )
    # Inline deny_list in app_eval_settings.json takes precedence over the CSV
    # in cli_redact direct mode; only pass the file when no inline list exists.
    deny_list_file = (
        None
        if settings.deny_list
        else _resolve_gold_case_csv(case_dir, manifest.get("deny_list_csv"))
    )
    direct = _settings_to_cli_args(
        settings,
        pdf_path=pdf_path,
        output_dir=out_dir,
        whole_page_file=whole_page_file,
        deny_list_file=deny_list_file,
    )
    # Benchmarks re-run OCR by default so scores reflect the current model and
    # config rather than a stale OCR cache; opt out with
    # --no-overwrite-existing-ocr-results.
    direct["overwrite_existing_ocr_results"] = (
        bool(overrides.overwrite_existing_ocr_results)
        if overrides is not None
        and overrides.overwrite_existing_ocr_results is not None
        else True
    )
    app_config = (settings.app_config_path or "").strip()
    if overrides and overrides.app_config_path:
        app_config = overrides.app_config_path.strip()

    prev_app_eval = os.environ.get("APP_EVAL_ENABLED")
    prev_gold = os.environ.get("APP_EVAL_GOLD")
    prev_auto_gold = os.environ.get("APP_EVAL_AUTO_GOLD")
    os.environ["APP_EVAL_ENABLED"] = "1"
    os.environ["APP_EVAL_GOLD"] = str(case_dir.resolve())
    os.environ["APP_EVAL_AUTO_GOLD"] = "0"
    # Per-case effective PII LLM model: drive the Bedrock route's env vars too
    # (subprocess inherits env; in-process tools.config is already bound, which
    # is why main()/run_benchmark_suite export them before first import).
    effective_pii_model = (settings.pii_llm_model or "").strip() or (
        (overrides.pii_llm_model or "").strip() if overrides else ""
    )
    effective_vlm_model = (settings.chosen_ocr_model or "").strip() or (
        (overrides.chosen_ocr_model or "").strip() if overrides else ""
    )
    pii_env_prev: dict[str, str | None] = {}
    if effective_pii_model:
        pii_env_prev.update(_export_pii_llm_model_env(effective_pii_model))
    if effective_vlm_model and not _inference_server_ocr_route(overrides, settings):
        pii_env_prev.update(_export_vlm_model_env(effective_vlm_model))
    if not pii_env_prev:
        pii_env_prev = None  # type: ignore[assignment]
    try:
        if app_config:
            rc = _invoke_main_redact_subprocess(direct, app_config_path=app_config)
            if rc != 0:
                record["exit_code"] = rc
                record["message"] = f"cli_redact subprocess exited {rc}"
                return record
        else:
            repo = _repo_root()
            if str(repo) not in sys.path:
                sys.path.insert(0, str(repo))
            import cli_redact

            cli_redact.main(direct_mode_args=direct)
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 1
        if rc != 0:
            record["exit_code"] = rc
            record["message"] = f"cli_redact exited {rc}"
            return record
    except Exception as exc:
        record["exit_code"] = 1
        record["message"] = f"cli_redact failed: {exc}"
        return record
    finally:
        if prev_app_eval is None:
            os.environ.pop("APP_EVAL_ENABLED", None)
        else:
            os.environ["APP_EVAL_ENABLED"] = prev_app_eval
        if prev_gold is None:
            os.environ.pop("APP_EVAL_GOLD", None)
        else:
            os.environ["APP_EVAL_GOLD"] = prev_gold
        if prev_auto_gold is None:
            os.environ.pop("APP_EVAL_AUTO_GOLD", None)
        else:
            os.environ["APP_EVAL_AUTO_GOLD"] = prev_auto_gold
        if pii_env_prev:
            _restore_env(pii_env_prev)

    summary_path = _find_case_eval_summary(runs_root, case_dir)
    if summary_path is None:
        return _apply_qa_outcome(
            record,
            technical_exit=1,
            qa_pass=None,
            message=(
                f"no eval summary written for case {case_dir.name} "
                f"under {runs_root} (eval disabled or run failed)"
            ),
        )

    if summary_path.is_file():
        record["eval_summary"] = str(summary_path)
        record["run_dir"] = str(summary_path.parent)
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            for token_key in (
                "vlm_total_input_tokens",
                "vlm_total_output_tokens",
                "llm_total_input_tokens",
                "llm_total_output_tokens",
            ):
                if data.get(token_key) not in (None, ""):
                    record[token_key] = data[token_key]
            msg = (
                f"gold_case={data.get('gold_case')!s}; "
                f"overall_pass={data.get('overall_pass')!s}"
            )
            if data.get("gold_case") in (None, ""):
                return _apply_qa_outcome(
                    record,
                    technical_exit=1,
                    qa_pass=None,
                    message=msg + " (gold not pinned — use APP_EVAL_GOLD)",
                )
            qa = data.get("overall_pass")
            if isinstance(qa, bool):
                qa_pass: bool | None = qa
            else:
                qa_pass = None
            return _apply_qa_outcome(
                record, technical_exit=0, qa_pass=qa_pass, message=msg
            )
        except (OSError, json.JSONDecodeError) as exc:
            return _apply_qa_outcome(
                record,
                technical_exit=1,
                qa_pass=None,
                message=f"eval_summary unreadable: {exc}",
            )
    return _apply_qa_outcome(
        record,
        technical_exit=1,
        qa_pass=None,
        message="no eval summary written under benchmark output dir",
    )


def _run_agent_surface(
    case_dir: Path,
    *,
    orchestrator: str,
    provider: str | None,
    model: str | None,
    timeout_s: float,
    suite_id: str,
    runs_root: Path,
    overrides: BenchmarkStackOverrides | None = None,
    repeat_index: int = 1,
) -> dict[str, Any]:
    readiness = case_readiness(case_dir)
    record: dict[str, Any] = {
        "surface": "agent",
        "case_id": readiness.case_id,
        "case_dir": str(case_dir),
        "skipped": False,
        "exit_code": 0,
        "run_dir": "",
        "message": "",
    }
    if not readiness.agent_surface_ready:
        record["skipped"] = True
        record["message"] = "agent surface skipped: " + (
            "; ".join(readiness.notes) if readiness.notes else "not ready"
        )
        return record

    run_dir = runs_root / "agent" / _repeat_run_name(case_dir.name, repeat_index)
    # The agent surface does not read the main-surface CLI flags by itself: map them
    # to agent-side values, inject them into the task prompt, and pin the remote
    # /doc_redact call via AGENT_PIN_* so every redaction app call uses them.
    agent_ocr = agent_ocr_tool_value(overrides)
    agent_pii = (overrides.pii_identification_method or "").strip() if overrides else ""
    pin_env: dict[str, str] = {}
    if agent_ocr:
        pin_env["AGENT_PIN_OCR_METHOD"] = agent_ocr
        pin_env["AGENT_DEFAULT_OCR_METHOD"] = agent_ocr
    if agent_pii:
        pin_env["AGENT_PIN_PII_METHOD"] = agent_pii
        pin_env["AGENT_DEFAULT_PII_METHOD"] = agent_pii
    prev_env = {k: os.environ.get(k) for k in pin_env}
    os.environ.update(pin_env)
    try:
        gates, out_dir = run_regression(
            gold_case_dir=case_dir,
            orchestrator=orchestrator,  # type: ignore[arg-type]
            run_dir=run_dir,
            gates_only=False,
            provider=provider,
            model=model,
            timeout_s=timeout_s,
            ocr_method=agent_ocr or None,
            pii_method=agent_pii or None,
        )
    except Exception as exc:
        record["exit_code"] = 1
        record["message"] = str(exc)
        return record
    finally:
        for key, old in prev_env.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old

    # Agent orchestrator LLM tokens, persisted by run_agent_regression.
    turn_meta_path = Path(out_dir) / "turn_meta.json"
    if turn_meta_path.is_file():
        try:
            turn_meta = json.loads(turn_meta_path.read_text(encoding="utf-8"))
            if isinstance(turn_meta, dict):
                record["agent_llm_input_tokens"] = turn_meta.get("llm_input_tokens", 0)
                record["agent_llm_output_tokens"] = turn_meta.get(
                    "llm_output_tokens", 0
                )
        except (OSError, json.JSONDecodeError):
            pass

    record["run_dir"] = str(out_dir)
    policy = gates.policy_gate or {}
    pass_strict = policy.get("pass_strict")
    gate_exit = int(gates.exit_code)
    if gate_exit >= 2:
        _apply_qa_outcome(
            record,
            technical_exit=gate_exit,
            qa_pass=None,
            message="; ".join(gates.messages) if gates.messages else "ok",
        )
    else:
        qa_pass = bool(pass_strict) if gates.policy_gate else None
        _apply_qa_outcome(
            record,
            technical_exit=0,
            qa_pass=qa_pass,
            message="; ".join(gates.messages) if gates.messages else "ok",
        )

    deepeval_metrics = _score_agent_deepeval_metrics(
        case_dir=case_dir, out_dir=Path(out_dir), gates=gates
    )

    summary_path = out_dir / "eval_summary.json"
    if not summary_path.is_file():
        policy = gates.policy_gate or {}
        pass_strict = policy.get("pass_strict")
        workflow_incomplete = False
        try:
            from eval_run_summary_csv import run_dir_workflow_incomplete

            workflow_incomplete = run_dir_workflow_incomplete(out_dir)
        except Exception:
            workflow_incomplete = False
        summary = {
            "document_name": case_dir.name,
            "gold_case": str(case_dir.resolve()),
            "workflow_incomplete": workflow_incomplete,
            "overall_pass": gates.exit_code == 0 and bool(pass_strict),
            "metrics": deepeval_metrics or [],
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Append the CSV row only after eval_summary.json exists on disk: the row
    # builder populates eval_summary_file only when the file is present.
    try:
        from eval_run_summary_csv import append_regression_run_row

        append_regression_run_row(
            gates=gates,
            run_dir=out_dir,
            gold_case_dir=case_dir,
            orchestrator=orchestrator,
            run_source="benchmark_agent",
            deepeval_metrics=deepeval_metrics,
        )
    except ImportError:
        pass

    return record


def _score_agent_deepeval_metrics(
    *,
    case_dir: Path,
    out_dir: Path,
    gates: Any,
) -> list[dict[str, Any]] | None:
    """Run DeepEval judge metrics for a benchmark agent run when tracing is enabled.

    Host benchmark runs never go through the Gradio post-turn eval, so without this
    tool_correctness / task_completion would always read as skipped.
    """

    def _status(reason: str) -> None:
        try:
            (out_dir / "deepeval_status.json").write_text(
                json.dumps(
                    {
                        "enabled": False,
                        "reason": reason,
                        "AGENT_EVAL_DEEPEVAL_TRACING": os.environ.get(
                            "AGENT_EVAL_DEEPEVAL_TRACING"
                        ),
                        "DEEPEVAL_OPENAI_BASE_URL": _env_first(
                            "DEEPEVAL_OPENAI_BASE_URL", "OPENAI_BASE_URL"
                        )
                        or None,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass

    try:
        from arize_monitoring import agent_eval_deepeval_tracing_enabled
    except ImportError:
        try:
            from app_evals.arize_monitoring import agent_eval_deepeval_tracing_enabled
        except ImportError:
            print(
                "[benchmark] deepeval scoring skipped: arize_monitoring not importable",
                flush=True,
            )
            _status("arize_monitoring not importable")
            return None
    if not agent_eval_deepeval_tracing_enabled():
        # Something in the agent-turn path can reset the process env back to the
        # app_config.env value after the suite-level agent.env apply; for agentic
        # surfaces the agent.env file is authoritative, so honor it directly.
        from dotenv import dotenv_values

        agent_env_value = (
            str(
                (dotenv_values(_repo_root() / "config" / "agent.env") or {}).get(
                    "AGENT_EVAL_DEEPEVAL_TRACING"
                )
                or ""
            )
            .strip()
            .lower()
        )
        if agent_env_value in {"1", "true", "yes", "on"}:
            os.environ["AGENT_EVAL_DEEPEVAL_TRACING"] = "1"
        else:
            reason = f"AGENT_EVAL_DEEPEVAL_TRACING={os.environ.get('AGENT_EVAL_DEEPEVAL_TRACING')!r}"
            print(f"[benchmark] deepeval scoring skipped: {reason}", flush=True)
            _status(reason)
            return None
    try:
        from post_run_eval import score_post_run_metrics

        instructions_path = case_dir / "instructions.txt"
        task = ""
        if instructions_path.is_file():
            task = instructions_path.read_text(encoding="utf-8")[:2000]
        tool_args: dict[str, Any] = {}
        tool_args_path = out_dir / "tool_args.json"
        if tool_args_path.is_file():
            loaded = json.loads(tool_args_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                tool_args = loaded
        final_output = ""
        turn_meta_path = out_dir / "turn_meta.json"
        if turn_meta_path.is_file():
            meta = json.loads(turn_meta_path.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                final_output = str(meta.get("final_output") or "")
        metrics = score_post_run_metrics(
            run_dir=out_dir,
            gold_case_dir=case_dir,
            task_instructions=task,
            tool_args=tool_args,
            assistant_output=final_output,
            gate_summary=gates,
        )
    except Exception as exc:
        print(f"[benchmark] deepeval scoring failed: {exc}", flush=True)
        _status(f"scoring failed: {exc}")
        return None
    try:
        (out_dir / "deepeval_status.json").write_text(
            json.dumps(
                {
                    "enabled": True,
                    "metrics": [m.get("name") for m in (metrics or [])],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except (OSError, TypeError):
        pass
    return metrics


def _run_harness_surface(
    case_dir: Path,
    suite_id: str,
    runs_root: Path,
    overrides: BenchmarkStackOverrides | None = None,
    repeat_index: int = 1,
) -> dict[str, Any]:
    """Main-app Bedrock AgentCore harness (inline tools), same eval stack as Gradio agentic redact."""
    readiness = case_readiness(case_dir)
    record: dict[str, Any] = {
        "surface": "harness",
        "case_id": readiness.case_id,
        "case_dir": str(case_dir),
        "skipped": False,
        "exit_code": 0,
        "run_dir": "",
        "eval_summary": "",
        "message": "",
    }

    harness_ok, harness_reason = _harness_configured()
    if not harness_ok:
        record["skipped"] = True
        record["message"] = f"harness not configured: {harness_reason}"
        return record

    if not readiness.harness_surface_ready:
        record["skipped"] = True
        record["message"] = "harness surface skipped: " + (
            "; ".join(readiness.notes) if readiness.notes else "not ready"
        )
        return record

    repo = _repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from tools.agentcore_harness import HarnessSession, run_agentic_redaction
    from tools.harness_eval_support import (
        HarnessEvalRecorder,
        harness_post_run_eval_enabled,
    )

    pdf_path = resolve_gold_case_pdf(case_dir)
    instructions = _read_case_instructions(case_dir)
    if not instructions:
        record["skipped"] = True
        record["message"] = "harness surface skipped: empty instructions.txt"
        return record

    defaults = _harness_defaults_from_gold(case_dir, overrides)
    out_root = runs_root / "harness" / _repeat_run_name(case_dir.name, repeat_index)
    out_root.mkdir(parents=True, exist_ok=True)

    # Harness inline tools only accept paths under the app OUTPUT_FOLDER
    # (base-folder containment in simplified_api), so the session must live at
    # OUTPUT_FOLDER/agentcore/<run_id>; it is mirrored into out_root afterwards.
    from tools.config import OUTPUT_FOLDER

    harness_root = Path(OUTPUT_FOLDER)

    session_hash = f"bench_{suite_id}_{readiness.case_id}".replace(" ", "_")[:48]
    eval_recorder: HarnessEvalRecorder | None = None
    prev_source = os.environ.get("EVAL_APPEND_RUN_SOURCE")
    os.environ["EVAL_APPEND_RUN_SOURCE"] = "benchmark_harness"

    try:
        session = HarnessSession(
            pdf_path,
            defaults=defaults,
            output_root=harness_root,
        )
        record["run_dir"] = str(session.session_dir)

        eval_on = harness_post_run_eval_enabled() or bool(
            (os.environ.get("BENCHMARK_SUITE_ID") or "").strip()
        )
        if eval_on:
            eval_recorder = HarnessEvalRecorder(session_hash=session_hash)
            eval_recorder.begin(
                workspace=session.session_dir,
                pdf_path=session.source_pdf,
                document_name=session.source_pdf.name,
                instructions=instructions,
                text_extract_method=defaults.ocr_method,
                pii_method=defaults.pii_method,
                ocr_method_short=defaults.ocr_method,
            )
            eval_recorder.gold_case_dir = case_dir.resolve()

        page_range = "all"
        if defaults.page_min or defaults.page_max:
            page_range = f"{defaults.page_min or 1}-{defaults.page_max or 'end'}"

        final = None
        for progress in run_agentic_redaction(
            pdf_path,
            instructions,
            defaults=defaults,
            page_range=page_range,
            output_root=harness_root,
            session=session,
            eval_recorder=eval_recorder,
            eval_session_hash=session_hash,
        ):
            final = progress

        if final is None:
            record["exit_code"] = 1
            record["message"] = "harness run produced no progress"
            return record

        if not final.done:
            record["exit_code"] = 1
            record["message"] = final.summary or "harness run did not complete"
            return record

        record["message"] = final.summary or "ok"
        if final.token_usage is not None:
            record["agent_llm_input_tokens"] = final.token_usage.input_tokens
            record["agent_llm_output_tokens"] = final.token_usage.output_tokens
        eval_root = session.session_dir / "eval"
        summary_path: Path | None = None
        if eval_root.is_dir():
            candidates = sorted(eval_root.glob("run_*/eval_summary.json"))
            if candidates:
                summary_path = candidates[-1]
        if summary_path and summary_path.is_file():
            record["eval_summary"] = str(summary_path)
            try:
                data = json.loads(summary_path.read_text(encoding="utf-8"))
                if data.get("workflow_incomplete"):
                    _apply_qa_outcome(
                        record,
                        technical_exit=1,
                        qa_pass=None,
                        message=record.get("message", "") + "; workflow_incomplete",
                    )
                else:
                    op = data.get("overall_pass")
                    qa = op if isinstance(op, bool) else None
                    _apply_qa_outcome(
                        record,
                        technical_exit=0,
                        qa_pass=qa,
                        message=record.get("message", ""),
                    )
            except (OSError, json.JSONDecodeError):
                pass
        elif eval_recorder is not None:
            _apply_qa_outcome(
                record,
                technical_exit=1,
                qa_pass=None,
                message=record.get("message", "")
                + "; no eval_summary.json (eval disabled or failed)",
            )

        # Archive the session (outputs + eval) under the suite runs dir; the live
        # session lives under OUTPUT_FOLDER/agentcore/<run_id> for path containment.
        try:
            mirror_dir = out_root / "agentcore" / session.run_id
            shutil.copytree(session.session_dir, mirror_dir, dirs_exist_ok=True)
            record["run_dir"] = str(mirror_dir)
            if summary_path and summary_path.is_file():
                mirrored = (
                    mirror_dir / "eval" / summary_path.parent.name / summary_path.name
                )
                if mirrored.is_file():
                    record["eval_summary"] = str(mirrored)
        except OSError:
            pass
    except Exception as exc:
        record["exit_code"] = 1
        record["message"] = f"harness run failed: {exc}"
    finally:
        if prev_source is None:
            os.environ.pop("EVAL_APPEND_RUN_SOURCE", None)
        else:
            os.environ["EVAL_APPEND_RUN_SOURCE"] = prev_source

    return record


# Metric columns from eval_run_summary.csv that get aggregated per suite surface.
_SUITE_SUMMARY_METRIC_COLUMNS: tuple[str, ...] = (
    "workflow_incomplete",
    "overall_pass",
    "hybrid_textract_bedrock_vlm",
    "hybrid_ocr_confidence_threshold",
    "agent_llm_input_tokens",
    "agent_llm_output_tokens",
    "vlm_total_input_tokens",
    "vlm_total_output_tokens",
    "llm_total_input_tokens",
    "llm_total_output_tokens",
    "policy_strict_pass",
    "policy_strict_score",
    "policy_strict_skipped",
    "tool_correctness_pass",
    "tool_correctness_score",
    "tool_correctness_skipped",
    "task_completion_pass",
    "task_completion_score",
    "task_completion_skipped",
    "pass_strict_from_gate",
    "gold_geometry_f1",
    "gold_geometry_recall",
    "gold_geometry_precision",
    "gold_geometry_skipped",
    "ocr_gold_f1",
    "ocr_gold_recall",
    "ocr_gold_precision",
    "ocr_gold_skipped",
    "ocr_gold_f1_iou75",
    "ocr_gold_recall_iou75",
    "ocr_gold_precision_iou75",
    "ocr_gold_iou75_skipped",
    "ocr_gold_f1_cov90",
    "ocr_gold_recall_cov90",
    "ocr_gold_precision_cov90",
    "ocr_gold_cov90_skipped",
    "ocr_gold_f1_ink90",
    "ocr_gold_recall_ink90",
    "ocr_gold_precision_ink90",
    "ocr_gold_ink90_skipped",
    "policy_extraction_must_redact_f1",
    "policy_extraction_deny_list_f1",
    "follow_up_steer_count",
)

_SUITE_SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "suite_id",
    "surface",
    "repeat",
    "metric",
    "kind",
    "n",
    "mean",
    "std",
    "min",
    "max",
    "true_count",
    "true_ratio",
    "app_version",
)


def _parse_bool(value: str) -> bool | None:
    v = value.strip().lower()
    if v in ("true", "1", "yes"):
        return True
    if v in ("false", "0", "no"):
        return False
    return None


def _parse_skip_flag(value: str | None) -> bool:
    """Truthy check for ``*_skipped`` columns that also tolerates the "1.0"/"0.0"
    floats written by older writers (unlike ``_parse_bool``, which must leave
    numeric metric values like "1.0" alone)."""
    if _parse_bool(value or "") is True:
        return True
    try:
        return float((value or "").strip()) == 1.0
    except ValueError:
        return False


def _suite_summary_rows(
    summary_csv_path: Path, suite_id: str, repeat: int | None = None
) -> list[dict[str, Any]]:
    """Aggregate per-metric stats across all task runs of one benchmark suite.

    Numeric metrics get n/mean/std/min/max; true/false metrics get
    true_count and true_ratio over the total number of tasks in the suite.
    Rows are grouped by surface (``run_source`` in eval_run_summary.csv) and
    repetition (``repeat`` column, blank = 1) so ``--repeat N`` runs show up as
    separate per-repeat aggregates. Pass ``repeat`` to keep only that
    repetition's rows.
    """
    if not summary_csv_path.is_file():
        return []
    with summary_csv_path.open(encoding="utf-8", newline="") as fh:
        rows = [
            r
            for r in csv.DictReader(fh)
            if (r.get("benchmark_suite_id") or "").strip() == suite_id
        ]
    if repeat is not None:
        rows = [r for r in rows if (r.get("repeat") or "1").strip() == str(repeat)]
    by_surface: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in rows:
        surface = (r.get("run_source") or "unknown").strip() or "unknown"
        rep = (r.get("repeat") or "1").strip() or "1"
        by_surface.setdefault((surface, rep), []).append(r)

    out: list[dict[str, Any]] = []
    for surface, rep in sorted(by_surface):
        surface_rows = by_surface[(surface, rep)]
        for metric in _SUITE_SUMMARY_METRIC_COLUMNS:
            # Rows whose skipped flag is truthy are excluded, so the per-metric
            # n reflects only scored tasks (n < task count means some tasks were
            # skipped for that metric). The flag column is <metric>_skipped, or
            # <base>_skipped for suffixed metrics (gold_geometry_f1 ->
            # gold_geometry_skipped, ocr_gold_f1 -> ocr_gold_skipped, ...).
            skip_col = f"{metric}_skipped"
            if not surface_rows or skip_col not in surface_rows[0]:
                base = metric
                for suffix in (
                    "_f1_iou75",
                    "_recall_iou75",
                    "_precision_iou75",
                    "_iou75",
                    "_f1_cov90",
                    "_recall_cov90",
                    "_precision_cov90",
                    "_cov90",
                    "_f1_ink90",
                    "_recall_ink90",
                    "_precision_ink90",
                    "_ink90",
                    "_f1",
                    "_recall",
                    "_precision",
                    "_score",
                    "_pass",
                ):
                    if base.endswith(suffix):
                        base = base[: -len(suffix)]
                        break
                skip_col = f"{base}_skipped"
            values = [
                (r.get(metric) or "").strip()
                for r in surface_rows
                if not _parse_skip_flag(r.get(skip_col))
            ]
            values = [v for v in values if v != ""]
            if not values:
                continue
            bools = [_parse_bool(v) for v in values]
            if all(b is not None for b in bools):
                trues = sum(1 for b in bools if b)
                out.append(
                    {
                        "suite_id": suite_id,
                        "surface": surface,
                        "repeat": rep,
                        "metric": metric,
                        "kind": "bool",
                        "n": len(values),
                        "mean": "",
                        "std": "",
                        "min": "",
                        "max": "",
                        "true_count": trues,
                        "true_ratio": round(trues / len(values), 6),
                    }
                )
                continue
            nums: list[float] = []
            numeric = True
            for v in values:
                try:
                    nums.append(float(v))
                except ValueError:
                    numeric = False
                    break
            if not numeric:
                continue
            mean = sum(nums) / len(nums)
            std = statistics.pstdev(nums) if len(nums) > 1 else 0.0
            out.append(
                {
                    "suite_id": suite_id,
                    "surface": surface,
                    "repeat": rep,
                    "metric": metric,
                    "kind": "numeric",
                    "n": len(nums),
                    "mean": round(mean, 6),
                    "std": round(std, 6),
                    "min": round(min(nums), 6),
                    "max": round(max(nums), 6),
                    "true_count": "",
                    "true_ratio": "",
                }
            )
    return out


def _deepeval_duration_for_record(rec: dict[str, Any]) -> float:
    """Sum DeepEval judge durations (``duration_s`` on metric rows) for one surface run."""
    run_dir = (rec.get("run_dir") or "").strip()
    if not run_dir:
        return 0.0
    summary_path = Path(run_dir) / "eval_summary.json"
    if not summary_path.is_file():
        return 0.0
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return 0.0
    total = 0.0
    for m in data.get("metrics") or []:
        if isinstance(m, dict):
            try:
                total += float(m.get("duration_s") or 0.0)
            except (TypeError, ValueError):
                continue
    return total


def _suite_timing_rows(envelope: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-surface task durations and DeepEval judge time, plus the suite total."""
    suite_id = str(envelope.get("benchmark_suite_id") or "")
    durations: dict[tuple[str, str], list[float]] = {}
    judge: dict[tuple[str, str], list[float]] = {}
    for case in envelope.get("cases") or []:
        rep = str(case.get("repeat") or 1)
        for surface, rec in (case.get("surfaces") or {}).items():
            if not isinstance(rec, dict):
                continue
            d = rec.get("duration_s")
            if isinstance(d, (int, float)):
                durations.setdefault((str(surface), rep), []).append(float(d))
            jd = _deepeval_duration_for_record(rec)
            if jd > 0:
                judge.setdefault((str(surface), rep), []).append(jd)
    rows: list[dict[str, Any]] = []
    for surface, rep in sorted(set(durations) | set(judge)):
        for metric, values in (
            ("task_duration_s", durations.get((surface, rep), [])),
            ("deepeval_judge_duration_s", judge.get((surface, rep), [])),
        ):
            if not values:
                continue
            mean = sum(values) / len(values)
            std = statistics.pstdev(values) if len(values) > 1 else 0.0
            rows.append(
                {
                    "suite_id": suite_id,
                    "surface": surface,
                    "repeat": rep,
                    "metric": metric,
                    "kind": "duration",
                    "n": len(values),
                    "mean": round(mean, 3),
                    "std": round(std, 3),
                    "min": round(min(values), 3),
                    "max": round(max(values), 3),
                    "true_count": "",
                    "true_ratio": "",
                }
            )
    total = envelope.get("total_duration_s")
    if isinstance(total, (int, float)):
        rows.append(
            {
                "suite_id": suite_id,
                "surface": "ALL",
                "repeat": "",
                "metric": "suite_total_duration_s",
                "kind": "duration",
                "n": 1,
                "mean": round(float(total), 3),
                "std": 0.0,
                "min": round(float(total), 3),
                "max": round(float(total), 3),
                "true_count": "",
                "true_ratio": "",
            }
        )
    return rows


def _suite_metric_rows(
    suite_id: str,
    outputs_dir: Path,
    envelope: dict[str, Any] | None = None,
    repeat: int | None = None,
) -> list[dict[str, Any]]:
    """Aggregated metric rows for one suite: per-metric stats from
    eval_run_summary.csv plus per-surface duration rows from the envelope.
    Pass ``repeat`` to aggregate only that repetition's rows."""
    try:
        from eval_run_summary_csv import default_summary_csv_path

        summary_csv = default_summary_csv_path()
    except Exception:
        summary_csv = outputs_dir / "eval_run_summary.csv"
    rows = _suite_summary_rows(summary_csv, suite_id, repeat=repeat)
    if envelope is not None:
        timing = _suite_timing_rows(envelope)
        if repeat is not None:
            timing = [
                r
                for r in timing
                if (r.get("surface") or "") == "ALL"
                or (r.get("repeat") or "1") == str(repeat)
            ]
        rows.extend(timing)
    return rows


def write_suite_summary_csv(
    suite_id: str,
    outputs_dir: Path,
    envelope: dict[str, Any] | None = None,
    rows: list[dict[str, Any]] | None = None,
) -> Path:
    """Write ``<suite_id>_summary.csv`` aggregating metrics across the suite's tasks.

    Includes per-metric stats (mean/std/min/max; true counts for bools) from
    eval_run_summary.csv, plus ``duration`` rows when the suite envelope is
    provided (per-surface task time, DeepEval judge time, suite total).
    """
    if rows is None:
        rows = _suite_metric_rows(suite_id, outputs_dir, envelope)
    try:
        from eval_run_summary_csv import app_version_from_pyproject

        app_version = app_version_from_pyproject()
    except Exception:
        app_version = ""
    dest = outputs_dir / f"{suite_id}_summary.csv"
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_SUITE_SUMMARY_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            row.setdefault("app_version", app_version)
            writer.writerow({k: row.get(k, "") for k in _SUITE_SUMMARY_CSV_COLUMNS})
    print(f"Wrote suite summary CSV: {dest} ({len(rows)} metric rows)")
    return dest


# Standard identity/config columns prepended to every benchmark_run_summary.csv row.
_BENCHMARK_RUN_SUMMARY_BASE_COLUMNS: tuple[str, ...] = (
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
    "model_quant",
    "model_temperature",
    "pii_method_by_case",
    "doc_redaction_gradio_url",
    "suite_total_duration_s",
    "pass_threshold_gold_f1",
    "pass_threshold_ocr_f1",
    "pass_threshold_gold_iou",
)


def _normalize_benchmark_surface(surface: str) -> str:
    """Map eval_run_summary.csv ``run_source`` labels and timing-row labels onto
    the benchmark surface names (main / agent / harness). ``ALL`` (suite-level
    timing) returns "" so its value can be folded into a per-row column."""
    s = (surface or "").strip()
    if s == "main_app":
        return "main"
    if s in ("benchmark_agent", "agent_gradio"):
        return "agent"
    if s == "benchmark_harness":
        return "harness"
    if s == "ALL":
        return ""
    return s


def _benchmark_run_summary_base_row(
    suite_id: str, envelope: dict[str, Any] | None
) -> dict[str, Any]:
    env = envelope or {}
    overrides = env.get("stack_overrides") or {}
    try:
        from eval_run_summary_csv import _pass_threshold_columns

        thresholds = _pass_threshold_columns()
    except Exception:
        thresholds = {
            "pass_threshold_gold_f1": (
                os.environ.get("AGENT_EVAL_MIN_GOLD_F1") or ""
            ).strip(),
            "pass_threshold_ocr_f1": (
                os.environ.get("AGENT_EVAL_MIN_OCR_F1") or ""
            ).strip(),
            "pass_threshold_gold_iou": (
                os.environ.get("AGENT_EVAL_GOLD_IOU_THRESHOLD") or ""
            ).strip()
            or "0.85",
        }
    return {
        "benchmark_suite_id": suite_id,
        "git_commit": env.get("git_commit") or "",
        "app_version": env.get("app_version") or "",
        "started_at_utc": env.get("started_at_utc") or "",
        "finished_at_utc": env.get("finished_at_utc") or "",
        "total_duration_s": env.get("total_duration_s") or "",
        "exit_code": env.get("exit_code") if env.get("exit_code") is not None else "",
        "qa_any_fail": (
            env.get("qa_any_fail") if env.get("qa_any_fail") is not None else ""
        ),
        "orchestrator": env.get("orchestrator") or "",
        "ocr_method": overrides.get("text_extraction_method") or "",
        "pii_method": overrides.get("pii_identification_method") or "",
        "pii_llm_model": overrides.get("pii_llm_model") or "",
        "chosen_local_ocr_model": overrides.get("chosen_local_ocr_model") or "",
        "chosen_ocr_model": overrides.get("chosen_ocr_model") or "",
        "model_quant": env.get("model_quant") or "",
        "model_temperature": env.get("model_temperature") or "",
        "pii_method_by_case": json.dumps(env.get("pii_method_by_case") or {}),
        "doc_redaction_gradio_url": env.get("doc_redaction_gradio_url") or "",
        **thresholds,
    }


def append_benchmark_run_summary_csv(
    suite_id: str,
    outputs_dir: Path,
    rows: list[dict[str, Any]],
    envelope: dict[str, Any] | None = None,
    repeat: int = 1,
) -> Path:
    """Append one wide row per surface to ``benchmark_run_summary.csv``.

    Each row carries the suite's config (OCR/PII overrides, orchestrator on
    agent/harness rows only, …) plus every aggregated metric as ``<metric>``
    (mean for numeric/duration, true_ratio for bool) and ``<metric>__n``, so
    benchmark runs with different settings can be compared across runs the same
    way ``eval_run_summary.csv`` compares single runs. ``total_duration_s`` on a
    surface row is that surface's summed case time; ``suite_total_duration_s``
    keeps the whole-suite wall time. With ``--repeat N`` the suite calls this
    once per repetition (``repeat`` is the 1-based index on the row) so each
    repetition lands on its own row.
    """
    dest = outputs_dir / "benchmark_run_summary.csv"
    base = _benchmark_run_summary_base_row(suite_id, envelope)
    base["repeat"] = str(int(repeat))

    # Sum per-case durations per surface from the envelope so each surface row
    # can carry its own total_duration_s instead of the duplicated suite total.
    # With --repeat N, each call covers one repetition only.
    surface_durations: dict[str, float] = {}
    for case in (envelope or {}).get("cases") or []:
        if str(case.get("repeat") or 1) != str(int(repeat)):
            continue
        for surf, rec in (case.get("surfaces") or {}).items():
            if isinstance(rec, dict) and isinstance(
                rec.get("duration_s"), (int, float)
            ):
                surface_durations[str(surf)] = surface_durations.get(
                    str(surf), 0.0
                ) + float(rec["duration_s"])

    # Suite-level row (surface "ALL") first, so its value lands on every row.
    for row in rows:
        if _normalize_benchmark_surface(str(row.get("surface") or "")):
            continue
        if str(row.get("metric") or "") == "suite_total_duration_s":
            value = row.get("mean")
            base["suite_total_duration_s"] = "" if value is None else value

    per_surface: dict[str, dict[str, Any]] = {}
    for row in rows:
        surface = _normalize_benchmark_surface(str(row.get("surface") or ""))
        metric = str(row.get("metric") or "")
        kind = str(row.get("kind") or "")
        value = row.get("true_ratio") if kind == "bool" else row.get("mean")
        if not surface:
            continue
        out = per_surface.setdefault(surface, dict(base))
        out["surface"] = surface
        if surface not in ("agent", "harness"):
            # The orchestrator only drives the agentic surfaces; blank it on
            # main rows so it cannot be misread as a main-app setting.
            out["orchestrator"] = ""
        # Per-surface wall time: the base row's total_duration_s is the whole
        # suite, which would otherwise be duplicated identically on every
        # surface row of the same suite. suite_total_duration_s keeps the
        # suite-level figure.
        if surface in surface_durations:
            out["total_duration_s"] = round(surface_durations[surface], 3)
        out.setdefault("app_version", row.get("app_version") or base["app_version"])
        if not metric:
            continue
        out[metric] = "" if value is None else value
        # The skipped ratio column already conveys how many tasks were skipped
        # (and n is the surface's task count for every metric), so don't emit
        # a separate <metric>_skipped__n column.
        if not metric.endswith("_skipped"):
            out[f"{metric}__n"] = row.get("n") or ""

    fieldnames = list(_BENCHMARK_RUN_SUMMARY_BASE_COLUMNS)
    for out in per_surface.values():
        for key in out:
            if key not in fieldnames:
                fieldnames.append(key)

    existing_rows: list[dict[str, str]] = []
    rewrite = not dest.is_file()
    if dest.is_file():
        with dest.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            existing_header = list(reader.fieldnames or [])
            existing_rows = list(reader)
        # Always write against the existing header order (plus any newly
        # introduced metric columns). The metric set per run depends on which
        # surfaces ran, so a fresh ``fieldnames`` can order the same columns
        # differently from the on-disk header; appending in that order would
        # silently shift every value into the wrong column. Rewrite only when
        # the header actually gains columns.
        if existing_header:
            new_keys = [k for k in fieldnames if k not in existing_header]
            fieldnames = existing_header + new_keys
            if new_keys:
                rewrite = True

    with dest.open("w" if rewrite else "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if rewrite:
            writer.writeheader()
            for row in existing_rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        for out in per_surface.values():
            writer.writerow({k: out.get(k, "") for k in fieldnames})
    print(
        f"Appended {len(per_surface)} surface row(s) to benchmark run summary: {dest}"
    )
    return dest


def _surface_applies(readiness: CaseReadiness, surface: SurfaceChoice) -> bool:
    if surface == "agent":
        return readiness.agent_surface_ready
    if surface == "harness":
        return readiness.harness_surface_ready
    return readiness.main_surface_ready


def _surface_outcome_text(rec: dict[str, Any]) -> str:
    if rec.get("skipped"):
        msg = str(rec.get("message") or "").strip()
        return f"skipped — {msg}" if msg else "skipped"
    return f"exit={rec.get('exit_code')}, qa_pass={rec.get('qa_pass')}"


def _apply_agent_env_for_agentic_surfaces(surfaces: set[SurfaceChoice]) -> None:
    """
    When an agentic surface (agent/harness) is selected, let ``config/agent.env``
    win over values that earlier config files (e.g. ``app_config.env``) already
    populated into the process env — e.g. the DeepEval switches. Real shell/compose
    env (snapshot in ``_PRISTINE_ENV`` before any config import) still wins.
    """
    if not ({"agent", "harness"} & set(surfaces)):
        return
    if (_PRISTINE_ENV.get("APP_TYPE") or "").strip().lower() in ("agent", "pi"):
        return  # already agent-type from the start
    agent_env = _repo_root() / "config" / "agent.env"
    if not agent_env.is_file():
        return
    from dotenv import dotenv_values

    # Eval switches are always taken from agent.env for agentic surfaces: in
    # child processes tools.config may already have loaded app_config.env (which
    # sets AGENT_EVAL_DEEPEVAL_TRACING=0) before this module's _PRISTINE_ENV
    # snapshot, so a pristine-based skip would silently disable DeepEval.
    always_apply = {
        k for k in ("AGENT_EVAL_DEEPEVAL_TRACING", "APP_EVAL_DEEPEVAL_METRICS") if k
    }
    applied = 0
    for key, value in dotenv_values(agent_env).items():
        if not key or value is None:
            continue
        # Real shell/compose env (snapshot at import) wins; so do keys written by
        # explicitly typed CLI flags in main() — the snapshot predates those.
        if key in _PRISTINE_ENV and key not in always_apply:
            continue
        if key in _FLAG_SET_ENV_KEYS:
            continue
        os.environ[key] = str(value)
        applied += 1
    if applied:
        os.environ.setdefault("APP_TYPE", "agent")
        print(
            f"Agentic surface selected: applied config/agent.env over config-file "
            f"defaults ({applied} vars; real env still wins)",
            flush=True,
        )


def run_benchmark_suite(
    *,
    gold_root: Path,
    surfaces: set[SurfaceChoice],
    orchestrator: str,
    provider: str | None,
    model: str | None,
    timeout_s: float,
    suite_id: str | None,
    allow_fail: bool,
    fail_on_qa: bool,
    case_filter: str | None,
    stack_overrides: BenchmarkStackOverrides | None = None,
    pii_method_by_case: dict[str, str] | None = None,
    repeat: int = 1,
) -> tuple[dict[str, Any], int]:
    _apply_agent_env_for_agentic_surfaces(surfaces)
    # --pii-llm-model / --chosen-ocr-model must control the Bedrock PII model and
    # the cloud/hybrid VLM even though cli_redact's --llm_model_choice /
    # --vlm_model_choice are not honoured on those routes (they read the
    # CLOUD_LLM_PII_* / CLOUD_VLM_MODEL_CHOICE env vars at import). Set them
    # before any tools.config import; restored after the runs.
    env_prev: dict[str, str | None] = {}
    if stack_overrides:
        if (stack_overrides.pii_llm_model or "").strip():
            env_prev.update(
                _export_pii_llm_model_env(stack_overrides.pii_llm_model.strip())
            )
        vlm_model = (stack_overrides.chosen_ocr_model or "").strip()
        if vlm_model and not _inference_server_ocr_route(stack_overrides):
            env_prev.update(_export_vlm_model_env(vlm_model))
    try:
        return _run_benchmark_suite_inner(
            gold_root=gold_root,
            surfaces=surfaces,
            orchestrator=orchestrator,
            provider=provider,
            model=model,
            timeout_s=timeout_s,
            suite_id=suite_id,
            allow_fail=allow_fail,
            fail_on_qa=fail_on_qa,
            case_filter=case_filter,
            stack_overrides=stack_overrides,
            pii_method_by_case=pii_method_by_case,
            repeat=repeat,
        )
    finally:
        if env_prev:
            _restore_env(env_prev)


def _run_benchmark_suite_inner(
    *,
    gold_root: Path,
    surfaces: set[SurfaceChoice],
    orchestrator: str,
    provider: str | None,
    model: str | None,
    timeout_s: float,
    suite_id: str | None,
    allow_fail: bool,
    fail_on_qa: bool,
    case_filter: str | None,
    stack_overrides: BenchmarkStackOverrides | None = None,
    pii_method_by_case: dict[str, str] | None = None,
    repeat: int = 1,
) -> tuple[dict[str, Any], int]:
    # After agent.env is applied: if the judge's preferred DEEPEVAL_OPENAI_BASE_URL is
    # unreachable from the host but AGENT_LLAMA_BASE_URL is, use the latter.
    _repair_deepeval_openai_base_url_for_host(
        include_agent_env=bool(surfaces & {"agent", "harness"})
    )
    if {"agent", "harness"} & set(surfaces):
        _warn_judge_model_mismatch()
    git_commit = _git_commit_short()
    suite_id = suite_id or _new_suite_id()
    _set_benchmark_csv_env(suite_id, git_commit)

    _, _, eval_dir = _ensure_agent_imports()
    runs_root = resolve_benchmark_runs_root(eval_dir, suite_id)
    outputs_dir = eval_dir / "outputs"
    try:
        outputs_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        outputs_dir = runs_root.parent

    cases = discover_benchmark_gold_cases(gold_root)
    if case_filter:
        cases = [
            c
            for c in cases
            if c.name == case_filter or case_readiness(c).case_id == case_filter
        ]
        if not cases:
            raise FileNotFoundError(
                f"No benchmark case named {case_filter!r} under {gold_root}"
            )

    # Surface partition: drop cases no selected surface applies to (e.g. the
    # agent leg only runs on *_agentic cases) so the console never walks cases
    # that would only be skipped.
    cases = [
        c
        for c in cases
        if any(_surface_applies(case_readiness(c), s) for s in surfaces)
    ]
    repeat = max(1, int(repeat))
    print(
        f"[{suite_id}] {len(cases)} case(s) selected for surfaces {sorted(surfaces)}"
        + (f" x {repeat} repeat(s)" if repeat > 1 else ""),
        flush=True,
    )
    if case_filter and not cases:
        print(
            f"[{suite_id}] case {case_filter!r} has no selected surface "
            f"({sorted(surfaces)}) — nothing to run",
            flush=True,
        )

    try:
        from eval_run_summary_csv import app_version_from_pyproject

        app_version = app_version_from_pyproject()
    except Exception:
        app_version = ""
    envelope: dict[str, Any] = {
        "benchmark_suite_id": suite_id,
        "git_commit": git_commit,
        "app_version": app_version,
        "gold_root": str(gold_root.resolve()),
        "surfaces": sorted(surfaces),
        "orchestrator": orchestrator,
        "stack_overrides": asdict(stack_overrides) if stack_overrides else {},
        "pii_method_by_case": dict(pii_method_by_case or {}),
        "repeat": repeat,
        "doc_redaction_gradio_url": (
            os.environ.get("DOC_REDACTION_GRADIO_URL") or ""
        ).strip()
        or None,
        "agent_llm_base_url": (os.environ.get("AGENT_LLAMA_BASE_URL") or "").strip()
        or None,
        "model_quant": (os.environ.get("BENCHMARK_MODEL_QUANT") or "").strip() or None,
        "model_temperature": (
            os.environ.get("BENCHMARK_MODEL_TEMPERATURE") or ""
        ).strip()
        or None,
        "deepeval_openai_base_url": _env_first(
            "DEEPEVAL_OPENAI_BASE_URL", "OPENAI_BASE_URL"
        )
        or None,
        "deepeval_openai_model_name": _env_first(
            "DEEPEVAL_OPENAI_MODEL_NAME", "OPENAI_MODEL_NAME"
        )
        or None,
        "inference_server_api_url": (
            os.environ.get("INFERENCE_SERVER_API_URL") or ""
        ).strip()
        or None,
        "inference_server_vlm_model": (
            os.environ.get("DEFAULT_INFERENCE_SERVER_VLM_MODEL") or ""
        ).strip()
        or None,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cases": [],
        "exit_code": 0,
    }

    max_technical = 0
    any_qa_fail = False
    suite_start = time.perf_counter()
    # Each (case, repeat) pair is one work item with its own run dir and its
    # own rows in eval_run_summary.csv / benchmark_run_summary.csv.
    work = [(c, rep) for c in cases for rep in range(1, repeat + 1)]
    prev_repeat_env = os.environ.get("BENCHMARK_REPEAT_INDEX")
    for case_idx, (case_dir, rep) in enumerate(work, 1):
        readiness = case_readiness(case_dir)
        case_report: dict[str, Any] = {
            "case_id": readiness.case_id,
            "case_dir": str(case_dir),
            "repeat": rep,
            "surfaces": {},
        }
        applicable = [
            s
            for s in ("agent", "main", "harness")
            if s in surfaces and _surface_applies(readiness, s)
        ]
        rep_label = f" repeat {rep}/{repeat}" if repeat > 1 else ""
        print(
            f"[{suite_id}] case {case_idx}/{len(work)}:{rep_label} {case_report['case_id']} "
            f"— running surfaces {applicable}",
            flush=True,
        )
        os.environ["BENCHMARK_REPEAT_INDEX"] = str(rep)
        try:
            if "agent" in surfaces:
                t0 = time.perf_counter()
                agent_rec = _run_agent_surface(
                    case_dir,
                    orchestrator=orchestrator,
                    provider=provider,
                    model=model,
                    timeout_s=timeout_s,
                    suite_id=suite_id,
                    runs_root=runs_root,
                    overrides=stack_overrides,
                    repeat_index=rep,
                )
                agent_rec["duration_s"] = round(time.perf_counter() - t0, 3)
                case_report["surfaces"]["agent"] = agent_rec
                max_technical, any_qa_fail = _accumulate_surface_outcome(
                    agent_rec, max_technical, any_qa_fail
                )
                print(
                    f"[{suite_id}] case {case_idx}/{len(work)}:{rep_label} {case_report['case_id']} "
                    f"agent {'skipped' if agent_rec.get('skipped') else 'done'} "
                    f"in {agent_rec['duration_s']}s ({_surface_outcome_text(agent_rec)})",
                    flush=True,
                )

            if "main" in surfaces:
                t0 = time.perf_counter()
                main_rec = _run_main_surface(
                    case_dir,
                    suite_id,
                    runs_root,
                    stack_overrides,
                    pii_method_by_case,
                    repeat_index=rep,
                )
                main_rec["duration_s"] = round(time.perf_counter() - t0, 3)
                case_report["surfaces"]["main"] = main_rec
                max_technical, any_qa_fail = _accumulate_surface_outcome(
                    main_rec, max_technical, any_qa_fail
                )
                print(
                    f"[{suite_id}] case {case_idx}/{len(work)}:{rep_label} {case_report['case_id']} "
                    f"main {'skipped' if main_rec.get('skipped') else 'done'} "
                    f"in {main_rec['duration_s']}s ({_surface_outcome_text(main_rec)})",
                    flush=True,
                )

            if "harness" in surfaces:
                t0 = time.perf_counter()
                harness_rec = _run_harness_surface(
                    case_dir, suite_id, runs_root, stack_overrides, repeat_index=rep
                )
                harness_rec["duration_s"] = round(time.perf_counter() - t0, 3)
                case_report["surfaces"]["harness"] = harness_rec
                max_technical, any_qa_fail = _accumulate_surface_outcome(
                    harness_rec, max_technical, any_qa_fail
                )
                print(
                    f"[{suite_id}] case {case_idx}/{len(work)}:{rep_label} {case_report['case_id']} "
                    f"harness {'skipped' if harness_rec.get('skipped') else 'done'} "
                    f"in {harness_rec['duration_s']}s ({_surface_outcome_text(harness_rec)})",
                    flush=True,
                )
        finally:
            if prev_repeat_env is None:
                os.environ.pop("BENCHMARK_REPEAT_INDEX", None)
            else:
                os.environ["BENCHMARK_REPEAT_INDEX"] = prev_repeat_env

        envelope["cases"].append(case_report)
        print(
            f"[{suite_id}] case {case_idx}/{len(work)}:{rep_label} {case_report['case_id']} finished",
            flush=True,
        )

    envelope["total_duration_s"] = round(time.perf_counter() - suite_start, 3)
    envelope["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    envelope["qa_any_fail"] = any_qa_fail
    if allow_fail:
        suite_exit = 0
    elif fail_on_qa and any_qa_fail and max_technical == 0:
        suite_exit = 1
    else:
        suite_exit = max_technical
    envelope["exit_code"] = suite_exit

    out_json = outputs_dir / f"{suite_id}.json"
    envelope["report_path"] = str(out_json)
    try:
        # The per-suite summary CSV aggregates all repetitions (each metric row
        # is tagged with its ``repeat`` index); the wide benchmark_run_summary
        # gets one row per surface per repetition.
        summary_rows = _suite_metric_rows(suite_id, outputs_dir, envelope)
        envelope["summary_csv_path"] = str(
            write_suite_summary_csv(
                suite_id, outputs_dir, envelope=envelope, rows=summary_rows
            )
        )
        wide_path: Path | None = None
        for rep in range(1, repeat + 1):
            wide_path = append_benchmark_run_summary_csv(
                suite_id,
                outputs_dir,
                _suite_metric_rows(suite_id, outputs_dir, envelope, repeat=rep),
                envelope=envelope,
                repeat=rep,
            )
        if wide_path is not None:
            envelope["benchmark_run_summary_csv_path"] = str(wide_path)
    except Exception as exc:
        # Aggregation is best-effort: never fail the suite over the summary CSV.
        print(f"Warning: could not write suite summary CSV: {exc}")
    # Write the report last so the persisted JSON includes report_path and
    # summary_csv_path.
    out_json.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    return envelope, envelope["exit_code"]


def _write_gold_audit(gold_root: Path, dest: Path) -> int:
    reports = audit_benchmark_gold_cases(gold_root)
    lines = [
        "# Benchmark gold audit",
        "",
        f"Gold root: `{gold_root.resolve()}`",
        "",
        "| case_id | agentic | benchmark_eligible | agent | harness | main | notes |",
        "|---------|---------|-------------------|-------|---------|------|-------|",
    ]
    for row in reports:
        notes = "; ".join(row.notes[:3])
        if len(row.notes) > 3:
            notes += f" (+{len(row.notes) - 3} more)"
        lines.append(
            f"| {row.case_id} | {row.agentic_case} | {row.benchmark_eligible} | "
            f"{row.agent_surface_ready} | {row.harness_surface_ready} | "
            f"{row.main_surface_ready} | {notes} |"
        )
    lines.extend(
        [
            "",
            "Regenerate: `python app_evals/run_benchmark_suite.py --audit-only`",
            "",
        ]
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote audit: {dest}")
    return 0


class _RecordExplicitFlag(argparse.Action):
    """Record the option string on ``namespace._explicit_flags`` when a flag is
    given on the command line, so env-file defaults can be told apart from flags
    the user actually typed."""

    def __call__(self, parser, namespace, values, option_string=None):  # type: ignore[no-untyped-def]
        flags = getattr(namespace, "_explicit_flags", None)
        if flags is None:
            flags = set()
            setattr(namespace, "_explicit_flags", flags)
        if option_string:
            flags.add(option_string)
        setattr(namespace, self.dest, values)


def _build_parser(*, include_agent_env: bool = True) -> argparse.ArgumentParser:
    # include_agent_env=False (main-only surfaces): config/agent.env is not
    # consulted for flag defaults, so agent-side values like
    # AGENT_LLAMA_BASE_URL cannot leak into a run that never uses the agent LLM.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--gold-root",
        type=Path,
        default=None,
        help="Gold cases root (default: APP_EVAL_GOLD_ROOT / AGENT_EVAL_GOLD_ROOT).",
    )
    p.add_argument(
        "--surfaces",
        default="agent,main",
        help="Comma-separated: agent (LangGraph/Pi, *_agentic cases only), "
        "harness (AgentCore, *_agentic cases only), main (all other cases) "
        "(default: agent,main).",
    )
    p.add_argument(
        "--orchestrator",
        choices=("langgraph", "pi", "both"),
        default=_env_default(
            "BENCHMARK_ORCHESTRATOR",
            "AGENT_ORCHESTRATOR",
            include_agent_env=include_agent_env,
        )
        or "langgraph",
        help="Agent orchestrator (default: $BENCHMARK_ORCHESTRATOR / $AGENT_ORCHESTRATOR / langgraph).",
    )
    p.add_argument(
        "--provider",
        default=_env_default(
            "BENCHMARK_PROVIDER",
            "AGENT_DEFAULT_PROVIDER",
            include_agent_env=include_agent_env,
        ),
        help="Agent LLM provider (default: $BENCHMARK_PROVIDER / $AGENT_DEFAULT_PROVIDER).",
    )
    p.add_argument(
        "--model",
        default=_env_default(
            "BENCHMARK_MODEL",
            "AGENT_DEFAULT_MODEL",
            include_agent_env=include_agent_env,
        ),
        help="Agent LLM model (default: $BENCHMARK_MODEL / $AGENT_DEFAULT_MODEL).",
    )
    p.add_argument(
        "--model-quant",
        default=_env_default(
            "BENCHMARK_MODEL_QUANT",
            include_agent_env=include_agent_env,
        ),
        help="Quant file / :QUANT tag of the local (llama.cpp) model actually served "
        "(the :quant suffix on -hf or the --hf-file value in "
        "docker-compose_llama_agentic.yml, e.g. UD-IQ4_XS). Recorded as model_quant "
        "on benchmark_run_summary.csv / eval_run_summary.csv. Default: "
        "$BENCHMARK_MODEL_QUANT, else the :suffix of --model / --chosen-ocr-model.",
    )
    p.add_argument(
        "--model-temperature",
        default=_env_default(
            "BENCHMARK_MODEL_TEMPERATURE",
            include_agent_env=include_agent_env,
        ),
        help="Sampling temperature of the local model server (the --temp flag in "
        "docker-compose_llama_agentic.yml). Recorded as model_temperature on "
        "benchmark_run_summary.csv / eval_run_summary.csv. Default: "
        "$BENCHMARK_MODEL_TEMPERATURE.",
    )
    p.add_argument(
        "--gradio-url",
        default=_env_default(
            "BENCHMARK_GRADIO_URL",
            "DOC_REDACTION_GRADIO_URL",
            include_agent_env=include_agent_env,
        ),
        help="URL of the running main doc_redaction app that the agent surface drives "
        "via gradio_client (sets DOC_REDACTION_GRADIO_URL). Default: "
        "$BENCHMARK_GRADIO_URL / $DOC_REDACTION_GRADIO_URL from the environment or "
        "config/agent.env; the app itself falls back to http://127.0.0.1:7860.",
    )
    p.add_argument(
        "--llm-base-url",
        default=_env_default(
            "BENCHMARK_LLM_BASE_URL",
            "AGENT_LLAMA_BASE_URL",
            "DEEPEVAL_OPENAI_BASE_URL",
            "OPENAI_BASE_URL",
            include_agent_env=include_agent_env,
        ),
        help="Base URL of the OpenAI-compatible inference server serving the agent "
        "orchestrator LLM, e.g. the llama.cpp server for --provider llama-cpp "
        "(sets AGENT_LLAMA_BASE_URL; /v1 appended if missing, and DEEPEVAL_OPENAI_BASE_URL "
        "if unset). Default: $BENCHMARK_LLM_BASE_URL / $AGENT_LLAMA_BASE_URL / "
        "$DEEPEVAL_OPENAI_BASE_URL from the environment or config/agent.env.",
    )
    p.add_argument(
        "--deepeval-openai-base-url",
        default=_env_default(
            "DEEPEVAL_OPENAI_BASE_URL",
            "OPENAI_BASE_URL",
            include_agent_env=include_agent_env,
        ),
        help="OpenAI-compatible base URL used by the DeepEval judge when "
        "USE_DEEPEVAL_OPENAI_MODEL=1 (sets DEEPEVAL_OPENAI_BASE_URL). Unlike every other source, an "
        "explicitly typed --deepeval-openai-base-url overrides the shell environment, "
        "config/agent.env and config/app_config.env alike (default: $DEEPEVAL_OPENAI_BASE_URL).",
    )
    p.add_argument(
        "--deepeval-openai-model",
        default=_env_default(
            "DEEPEVAL_OPENAI_MODEL_NAME",
            "OPENAI_MODEL_NAME",
            include_agent_env=include_agent_env,
        ),
        help="Model name used by the DeepEval judge when USE_DEEPEVAL_OPENAI_MODEL=1 (sets "
        "DEEPEVAL_OPENAI_MODEL_NAME). An explicitly typed --deepeval-openai-model overrides the shell "
        "environment, config/agent.env and config/app_config.env alike — the latter "
        "may otherwise pin a stale model that is no longer served (default: "
        "$DEEPEVAL_OPENAI_MODEL_NAME).",
    )
    p.add_argument(
        "--ocr-bbox-iou-threshold",
        action=_RecordExplicitFlag,
        type=float,
        default=_env_default(
            "AGENT_EVAL_OCR_IOU_THRESHOLD",
            include_agent_env=include_agent_env,
        ),
        help="Require word bbox IoU >= this threshold when matching run OCR words "
        "against the gold case (sets AGENT_EVAL_OCR_IOU_THRESHOLD, read at eval "
        "time by compare_ocr_gold_for_run; value in (0, 1]). Makes the OCR gold "
        "F1 position-aware instead of text-only. Default: "
        "$AGENT_EVAL_OCR_IOU_THRESHOLD or unset (text-only matching).",
    )
    p.add_argument(
        "--ocr-method",
        action=_RecordExplicitFlag,
        default=_env_default(
            "BENCHMARK_OCR_METHOD",
            "DEFAULT_TEXT_EXTRACTION_MODEL",
            include_agent_env=include_agent_env,
        ),
        help="Override gold app_eval text_extraction_method / OCR for ALL surfaces "
        "(main, agent, harness) and ALL cases (default: $BENCHMARK_OCR_METHOD / "
        "$DEFAULT_TEXT_EXTRACTION_MODEL from the env or app config file).",
    )
    p.add_argument(
        "--pii-method-case",
        action="append",
        default=[],
        metavar="CASE=PII_METHOD",
        help="Per-case PII method for the main surface, repeatable; wins over "
        "--pii-method for that case only, e.g. "
        "--pii-method-case difficult_ocr_professor_email_llm_pii='LLM (AWS Bedrock)'.",
    )
    p.add_argument(
        "--pii-method",
        action=_RecordExplicitFlag,
        default=_env_default(
            "BENCHMARK_PII_METHOD",
            "DEFAULT_PII_DETECTION_MODEL",
            include_agent_env=include_agent_env,
        ),
        help="Override gold pii_identification_method for ALL cases "
        "(default: $BENCHMARK_PII_METHOD / $DEFAULT_PII_DETECTION_MODEL).",
    )
    p.add_argument(
        "--pii-llm-model",
        action=_RecordExplicitFlag,
        default=_env_default(
            "BENCHMARK_PII_LLM_MODEL",
            "CLOUD_LLM_PII_MODEL_CHOICE",
            include_agent_env=include_agent_env,
        ),
        help="Override the PII-detector LLM model (gold pii_llm_model) for ALL cases, "
        "e.g. the Bedrock / inference-server / local transformers model used when the "
        "PII method is an LLM route (default: $BENCHMARK_PII_LLM_MODEL / "
        "$CLOUD_LLM_PII_MODEL_CHOICE).",
    )
    p.add_argument(
        "--chosen-local-ocr-model",
        action=_RecordExplicitFlag,
        default=_env_default(
            "BENCHMARK_LOCAL_OCR_MODEL",
            "DEFAULT_LOCAL_OCR_MODEL",
            include_agent_env=include_agent_env,
        ),
        help="Override local OCR engine for ALL cases on every surface (main, agent, "
        "harness). Accepts the main-surface names: tesseract, paddle, hybrid-paddle, "
        "hybrid-vlm, hybrid-paddle-vlm, hybrid-paddle-inference-server, vlm, "
        "inference-server, bedrock-vlm, gemini-vlm, azure-openai-vlm. Also switches "
        "text extraction to the local OCR option unless --ocr-method is given "
        "(default: $BENCHMARK_LOCAL_OCR_MODEL / $DEFAULT_LOCAL_OCR_MODEL).",
    )
    p.add_argument(
        "--chosen-ocr-model",
        action=_RecordExplicitFlag,
        default=_env_default(
            "BENCHMARK_OCR_MODEL",
            "CLOUD_VLM_MODEL_CHOICE",
            include_agent_env=include_agent_env,
        ),
        help="Override the VLM / inference-server / hybrid second-pass OCR model "
        "(gold chosen_ocr_model) for ALL cases, e.g. for hybrid-paddle-vlm or "
        "hybrid-paddle-inference-server (default: $BENCHMARK_OCR_MODEL / "
        "$CLOUD_VLM_MODEL_CHOICE).",
    )
    p.add_argument(
        "--app-config-path",
        action=_RecordExplicitFlag,
        default=_env_default(
            "BENCHMARK_APP_CONFIG_PATH",
            "APP_CONFIG_PATH",
            include_agent_env=include_agent_env,
        ),
        help="Load this env file in a fresh process for main-app legs "
        "(default: $BENCHMARK_APP_CONFIG_PATH / $APP_CONFIG_PATH).",
    )
    p.add_argument(
        "--no-overwrite-existing-ocr-results",
        dest="overwrite_existing_ocr_results",
        action="store_false",
        default=None,
        help="Reuse cached OCR results instead of re-running OCR. Benchmarks "
        "re-run OCR by default so scores reflect the current model/config "
        "rather than a stale OCR cache.",
    )
    timeout_env = _env_default(
        "BENCHMARK_TIMEOUT_S",
        "AGENT_RUN_TIMEOUT_S",
        include_agent_env=include_agent_env,
    )
    try:
        timeout_default = float(timeout_env) if timeout_env else 7200.0
    except ValueError:
        timeout_default = 7200.0
    p.add_argument(
        "--timeout-s",
        type=float,
        default=timeout_default,
        help="Overall per-case agent-run timeout in seconds "
        "(default: $BENCHMARK_TIMEOUT_S / $AGENT_RUN_TIMEOUT_S from the env or "
        "agent.env, else 7200 = 2h). Individual remote tool calls keep their own "
        "read timeout in agent-redact/shared/remote_redaction.py.",
    )
    p.add_argument(
        "--repeat",
        type=int,
        default=1,
        metavar="N",
        help="Repeat every case run N times (default: 1). Each repetition gets "
        "its own run dir and its own rows in eval_run_summary.csv and "
        "benchmark_run_summary.csv (``repeat`` column), so run-to-run variance "
        "is visible per case.",
    )
    p.add_argument("--suite-id", default=None, help="Override benchmark suite id.")
    p.add_argument(
        "--case", dest="case_filter", help="Run a single case id / folder name."
    )
    p.add_argument(
        "--allow-fail",
        action="store_true",
        help="Always exit 0 (ignores technical and QA failures).",
    )
    p.add_argument(
        "--fail-on-qa",
        action="store_true",
        help="Exit 1 when eval/gates score poorly (default: only technical failures fail).",
    )
    p.add_argument(
        "--audit-only",
        action="store_true",
        help="Write gold/BENCHMARK_GOLD_AUDIT.md and exit (no LLM runs).",
    )
    p.add_argument(
        "--list-cases",
        action="store_true",
        help="Print benchmark-eligible cases and exit.",
    )
    return p


def _preparse_surfaces(argv: list[str] | None) -> set[SurfaceChoice]:
    """Best-effort early read of ``--surfaces`` so config/agent.env can be skipped
    for flag defaults when only the main surface is selected. Parse problems are
    ignored here; the full parser reports them properly."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--surfaces", default="agent,main")
    raw_argv = argv if argv is not None else sys.argv[1:]
    try:
        known, _ = pre.parse_known_args(raw_argv)
        return _parse_surfaces(known.surfaces)
    except (SystemExit, ValueError):
        return {"agent", "main"}


def main(argv: list[str] | None = None) -> int:
    surfaces_early = _preparse_surfaces(argv)
    # Main-only runs never touch the agent LLM, so agent.env must not supply
    # defaults (e.g. AGENT_LLAMA_BASE_URL) that would then be fail-fast validated.
    include_agent_env = bool({"agent", "harness"} & surfaces_early)
    args = _build_parser(include_agent_env=include_agent_env).parse_args(argv)
    if args.repeat < 1:
        print("--repeat must be >= 1", file=sys.stderr)
        return 2
    gold_root = (args.gold_root or default_gold_root()).resolve()

    if args.audit_only:
        _, _, eval_dir = _ensure_agent_imports()
        return _write_gold_audit(
            gold_root, eval_dir / "gold" / "BENCHMARK_GOLD_AUDIT.md"
        )

    if args.list_cases:
        for case_dir in discover_benchmark_gold_cases(gold_root):
            r = case_readiness(case_dir)
            print(
                f"{r.case_id}\tagentic={r.agentic_case}"
                f"\tagent={r.agent_surface_ready}"
                f"\tharness={r.harness_surface_ready}\tmain={r.main_surface_ready}"
            )
        return 0

    try:
        surfaces = _parse_surfaces(args.surfaces)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    try:
        pii_method_by_case = _parse_pii_method_by_case(args.pii_method_case)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    # An explicitly typed --llm-base-url also overrides a stale DEEPEVAL_OPENAI_BASE_URL
    # (shell/config), which the DeepEval judge prefers when USE_DEEPEVAL_OPENAI_MODEL=1.
    raw_argv = argv if argv is not None else sys.argv[1:]
    argv_flags = {tok.split("=", 1)[0] for tok in raw_argv if tok.startswith("--")}
    llm_base_url_explicit = "--llm-base-url" in argv_flags
    deepeval_openai_base_url_explicit = "--deepeval-openai-base-url" in argv_flags
    deepeval_openai_model_explicit = "--deepeval-openai-model" in argv_flags

    # Fail-fast validate the agent-LLM URL only when the agent surface (langgraph/pi
    # orchestrator, which calls AGENT_LLAMA_BASE_URL) is selected, or the user typed
    # --llm-base-url explicitly. A main-only run can inherit DEEPEVAL_OPENAI_BASE_URL
    # from the app config (DeepEval judge / app VLM), and a harness-only run drives the
    # AgentCore Bedrock agent (AGENTCORE_HARNESS_ARN), which never uses this URL —
    # neither must be connection-checked here.
    if _should_fail_fast_on_llm_base_url(
        surfaces_early, args.llm_base_url, llm_base_url_explicit
    ):
        url_error = _validate_llm_base_url(args.llm_base_url)
        if url_error:
            print(url_error, file=sys.stderr)
            return 2

    _apply_gradio_url_env(args.gradio_url)
    _apply_llm_base_url_env(
        args.llm_base_url, force_openai_base_url=llm_base_url_explicit
    )
    _apply_vlm_endpoint_env(args.llm_base_url, args.model)
    # An explicitly typed --deepeval-openai-base-url overrides every env source (shell,
    # config/agent.env, config/app_config.env) for the DeepEval judge. Applied
    # last so it also beats the --llm-base-url force above, and set in os.environ
    # before run_benchmark_suite() applies agent.env ("real env still wins"),
    # so the file cannot clobber it.
    openai_url_error = _apply_deepeval_openai_base_url_override(
        args.deepeval_openai_base_url,
        explicit=deepeval_openai_base_url_explicit,
    )
    if openai_url_error:
        print(openai_url_error, file=sys.stderr)
        return 2
    # TCP-accept is not readiness: wait for /v1/models to answer HTTP 200 so a
    # still-loading model server doesn't fail every judge call mid-run.
    if args.deepeval_openai_base_url and deepeval_openai_base_url_explicit:
        ready_error = _wait_for_http_models(args.deepeval_openai_base_url)
        if ready_error:
            print(f"--deepeval-openai-base-url {ready_error}", file=sys.stderr)
            return 2
    # Same precedence rule as --deepeval-openai-base-url, for the judge model name: an
    # explicitly typed --deepeval-openai-model beats the shell and both config env files
    # (config/app_config.env can pin a model that is no longer served).
    _apply_deepeval_openai_model_override(
        args.deepeval_openai_model,
        explicit=deepeval_openai_model_explicit,
    )
    # An explicitly typed --ocr-bbox-iou-threshold sets AGENT_EVAL_OCR_IOU_THRESHOLD
    # in os.environ so the eval (in the cli_redact subprocess, which inherits the
    # copied environment) scores OCR words position-aware, not text-only.
    if "--ocr-bbox-iou-threshold" in argv_flags:
        try:
            ocr_iou = float(args.ocr_bbox_iou_threshold)
        except (TypeError, ValueError):
            ocr_iou = 0.0
        if not 0.0 < ocr_iou <= 1.0:
            print(
                "--ocr-bbox-iou-threshold must be a number in (0, 1]",
                file=sys.stderr,
            )
            return 2
        os.environ["AGENT_EVAL_OCR_IOU_THRESHOLD"] = str(ocr_iou)
        _flag_set("AGENT_EVAL_OCR_IOU_THRESHOLD")
    # Record the local (llama.cpp) model's quant file and sampling temperature on
    # the benchmark/eval CSVs.
    model_quant = _resolve_model_quant(
        args.model_quant, args.model, getattr(args, "chosen_ocr_model", None)
    )
    model_temperature = (args.model_temperature or "").strip()
    if not model_quant or not model_temperature:
        # Fall back to the running llama.cpp container's actual command
        # (docker inspect), which carries the -hf repo:quant / --hf-file and
        # --temp flags from docker-compose_llama_agentic.yml.
        detected = _detect_running_llama_server(
            prefer_repo=(args.model or getattr(args, "chosen_ocr_model", None) or "")
        )
        if not model_quant:
            model_quant = detected.get("quant") or ""
        if not model_temperature:
            model_temperature = detected.get("temp") or ""
    if model_quant:
        os.environ["BENCHMARK_MODEL_QUANT"] = model_quant
        _flag_set("BENCHMARK_MODEL_QUANT")
    if model_temperature:
        os.environ["BENCHMARK_MODEL_TEMPERATURE"] = model_temperature
        _flag_set("BENCHMARK_MODEL_TEMPERATURE")

    try:
        explicit_flags = getattr(args, "_explicit_flags", None) or set()
        stack_overrides = overrides_from_argv(
            ocr_method=args.ocr_method,
            pii_method=args.pii_method,
            chosen_local_ocr_model=args.chosen_local_ocr_model,
            app_config_path=args.app_config_path,
            chosen_ocr_model=args.chosen_ocr_model,
            pii_llm_model=args.pii_llm_model,
            ocr_method_explicit="--ocr-method" in explicit_flags,
            local_ocr_model_explicit="--chosen-local-ocr-model" in explicit_flags,
            chosen_ocr_model_explicit="--chosen-ocr-model" in explicit_flags,
            pii_llm_model_explicit="--pii-llm-model" in explicit_flags,
            inference_server_vlm_model=(
                (args.model or "").strip()
                or (os.environ.get("DEFAULT_INFERENCE_SERVER_VLM_MODEL") or "").strip()
                or None
            ),
            overwrite_existing_ocr_results=args.overwrite_existing_ocr_results,
            pii_method_explicit="--pii-method" in explicit_flags,
            llm_base_url=(args.llm_base_url or "").strip() or None,
        )
        # Export the Bedrock PII model and cloud/hybrid VLM model env vars before
        # anything in this process imports tools.config (its constants bind at
        # import; load_dotenv with override=False keeps a real env var over
        # config/app_config.env).
        env_prev: dict[str, str | None] = {}
        if stack_overrides and (stack_overrides.pii_llm_model or "").strip():
            env_prev.update(
                _export_pii_llm_model_env(stack_overrides.pii_llm_model.strip())
            )
        vlm_model = (
            (stack_overrides.chosen_ocr_model or "").strip() if stack_overrides else ""
        )
        if vlm_model and not _inference_server_ocr_route(stack_overrides):
            env_prev.update(_export_vlm_model_env(vlm_model))
        try:
            envelope, code = run_benchmark_suite(
                gold_root=gold_root,
                surfaces=surfaces,
                orchestrator=args.orchestrator,
                provider=args.provider,
                model=args.model,
                timeout_s=args.timeout_s,
                suite_id=args.suite_id,
                allow_fail=bool(args.allow_fail),
                fail_on_qa=bool(args.fail_on_qa),
                case_filter=args.case_filter,
                stack_overrides=stack_overrides,
                pii_method_by_case=pii_method_by_case,
                repeat=max(1, int(args.repeat)),
            )
        finally:
            if env_prev:
                _restore_env(env_prev)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(json.dumps(envelope, indent=2))
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
