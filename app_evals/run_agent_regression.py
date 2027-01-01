#!/usr/bin/env python3
"""Local agent regression: seed fixture → LangGraph/Pi turn → deterministic eval gates.

Example::

    python app_evals/run_agent_regression.py \\
        --gold app_evals/gold/example_smoke --gates-only

    python app_evals/run_agent_regression.py \\
        --gold app_evals/gold/example_live \\
        --orchestrator langgraph
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

OrchestratorChoice = Literal["langgraph", "pi", "both"]


def _repo_paths() -> tuple[Path, Path, Path]:
    eval_dir = Path(__file__).resolve().parent
    repo_root = eval_dir.parent
    agent_redact = repo_root / "agent-redact"
    return repo_root, agent_redact, eval_dir


def _ensure_agent_imports() -> tuple[Path, Path, Path]:
    repo_root, agent_redact, eval_dir = _repo_paths()
    shared = agent_redact / "shared"
    for path in (
        repo_root,
        agent_redact,
        shared,
        agent_redact / "pi",
        agent_redact / "agentcore",
    ):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    # Guard against a stale build artifact (e.g. build/lib/tools) shadowing the
    # real tools package: if tools was already imported from outside the repo,
    # drop it so the next import resolves to the repo copy. Otherwise
    # secure_path_utils would treat build/lib as the app repo root and reject
    # all real paths ("Path must be under the app repo, ...").
    stale = sys.modules.get("tools")
    if stale is not None and getattr(stale, "__file__", ""):
        if not Path(stale.__file__).resolve().is_relative_to(repo_root.resolve()):
            for name in [
                m for m in sys.modules if m == "tools" or m.startswith("tools.")
            ]:
                del sys.modules[name]
    return repo_root, agent_redact, eval_dir


def _read_text(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def resolve_gold_case_pdf(gold_case_dir: Path) -> Path:
    """Return PDF path for a gold case (input.pdf or manifest ``input_pdf``)."""
    root = gold_case_dir.resolve()
    direct = root / "input.pdf"
    if direct.is_file():
        return direct
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        rel = (data.get("input_pdf") or "").strip()
        if rel:
            candidate = (root / rel).resolve()
            if candidate.is_file():
                return candidate
            repo_root, _, _ = _repo_paths()
            from_repo = (repo_root / rel).resolve()
            if from_repo.is_file():
                return from_repo
    matches = sorted(root.glob("*.pdf"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"No input PDF for gold case {root}. Add input.pdf or manifest input_pdf."
    )


resolve_fixture_pdf = resolve_gold_case_pdf  # deprecated alias


def discover_artifacts(search_root: Path) -> dict[str, Path | None]:
    """Find newest review CSV, word OCR, and redacted PDF under *search_root*."""
    root = search_root.resolve()

    def newest(glob_pattern: str) -> Path | None:
        files = [p for p in root.rglob(glob_pattern) if p.is_file()]
        if not files:
            return None
        return max(files, key=lambda p: p.stat().st_mtime)

    return {
        # Page-ranged runs suffix the name (``*_review_file_1_1.csv``), so match
        # the stem, not the exact suffix — otherwise geometry compare sees the
        # review CSV as missing and is skipped.
        "review_csv": newest("*_review_file*.csv"),
        "ocr_words_csv": newest("*ocr_results_with_words*.csv"),
        "redacted_pdf": newest("*_redacted*.pdf"),
    }


def record_tool_calls_from_events(events: list[Any]) -> dict[str, Any]:
    """Build ``tool_args.json`` payload from normalized agent stream events."""
    calls: list[dict[str, Any]] = []
    for event in events:
        kind = str(getattr(event, "kind", "") or "")
        if kind != "tool_start":
            continue
        name = str(getattr(event, "tool_name", None) or "tool")
        args = getattr(event, "tool_args", None)
        if not isinstance(args, dict):
            args = {}
        calls.append({"tool": name, "args": args})
    return {"tool_calls": calls}


@dataclass
class TurnResult:
    orchestrator: str
    session_hash: str
    workspace: Path
    events: list[Any] = field(default_factory=list)
    tool_args: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    elapsed_s: float = 0.0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    final_output: str = ""


@dataclass
class GateSummary:
    policy_gate: dict[str, Any] | None = None
    policy_extraction: dict[str, Any] | None = None
    gold_geometry: dict[str, Any] | None = None
    gold_geometry_skip_reason: str | None = None
    ocr_gold: dict[str, Any] | None = None
    exit_code: int = 0
    messages: list[str] = field(default_factory=list)


def _env_truthy(name: str, *, default: bool = False) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_float(name: str) -> float | None:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def effective_hybrid_ocr_env() -> tuple[bool, str]:
    """Effective (HYBRID_TEXTRACT_BEDROCK_VLM, HYBRID_OCR_CONFIDENCE_THRESHOLD).

    Prefers the parsed values from ``tools.config`` (which loads the app config
    env file and writes defaults into ``os.environ``); falls back to raw
    ``os.environ`` so standalone eval CLI runs still resolve the values.
    """
    try:
        from tools.config import (
            HYBRID_OCR_CONFIDENCE_THRESHOLD,
            HYBRID_TEXTRACT_BEDROCK_VLM,
        )

        return bool(HYBRID_TEXTRACT_BEDROCK_VLM), str(HYBRID_OCR_CONFIDENCE_THRESHOLD)
    except Exception:
        return (
            _env_truthy("HYBRID_TEXTRACT_BEDROCK_VLM"),
            (os.environ.get("HYBRID_OCR_CONFIDENCE_THRESHOLD") or "").strip(),
        )


_DETERMINISTIC_ONLY_ENTITIES = {"custom", "custom_fuzzy"}


def geometry_skip_reason(run_dir: Path, gold_case_dir: Path) -> str | None:
    """Why ``gold_geometry`` should be skipped for this run, or None to score it.

    Skipped when:
    - the gold ``ideal_review_file.csv`` has no redaction boxes (nothing to
      redact — any agent boxes are PII-additions noise, so scoring 1.0/0.0 is
      misleading), or
    - the run used only deterministic ``CUSTOM`` / ``CUSTOM_FUZZY`` PII entities
      with no deny list and no whole-page list (box placement there is fully
      deterministic, not model-dependent, so a geometry score adds no signal).
    """
    from compare_review_csvs import load_review_boxes

    ideal = gold_case_dir / "ideal_review_file.csv"
    if not ideal.is_file():
        return None
    try:
        if not load_review_boxes(ideal):
            return (
                "gold ideal_review_file.csv has no redaction boxes "
                "(nothing to redact)"
            )
    except Exception:
        return None

    entities: set[str] = set()
    deny = False
    whole = False
    settings_path = run_dir / "app_eval_settings.json"
    if settings_path.is_file():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        if isinstance(data, dict):
            for key in (
                "merged_entities",
                "chosen_redact_entities",
                "chosen_redact_comprehend_entities",
                "chosen_llm_entities",
            ):
                val = data.get(key)
                if isinstance(val, list):
                    entities.update(
                        str(v).strip().casefold() for v in val if str(v).strip()
                    )
            if data.get("deny_list"):
                deny = True
    tool_args_path = run_dir / "tool_args.json"
    if tool_args_path.is_file():
        try:
            targs = json.loads(tool_args_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            targs = {}
        if isinstance(targs, dict):
            for key in (
                "local_redact_entities",
                "aws_redact_entities",
                "llm_redact_entities",
            ):
                val = targs.get(key)
                if isinstance(val, list):
                    entities.update(
                        str(v).strip().casefold() for v in val if str(v).strip()
                    )
            if targs.get("deny_list") or targs.get("deny_list_file"):
                deny = True
            if targs.get("redact_whole_page_file"):
                whole = True
    manifest_path = gold_case_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            mdata = {}
        if isinstance(mdata, dict):
            if mdata.get("deny_list_csv"):
                deny = True
            if mdata.get("whole_page_list_csv"):
                whole = True
    if entities and entities <= _DETERMINISTIC_ONLY_ENTITIES and not deny and not whole:
        return (
            "deterministic CUSTOM/CUSTOM_FUZZY-only PII run with no deny list / "
            "whole-page list; geometry not scored"
        )
    return None


def gold_geometry_compare_options() -> dict[str, Any]:
    """Env-driven options for ``compare_review_csvs`` (see eval README)."""
    from agent_eval_env import (
        gold_geometry_containment_mode,
        gold_geometry_scoring_mode,
    )

    threshold = _env_float("AGENT_EVAL_GOLD_IOU_THRESHOLD")
    if threshold is None:
        threshold = 0.85
    many_to_one = _env_truthy("AGENT_EVAL_GOLD_MANY_TO_ONE", default=True)
    return {
        "mode": gold_geometry_containment_mode(),
        "threshold": threshold,
        "many_to_one": many_to_one,
        "scoring": gold_geometry_scoring_mode(),
    }


def _apply_orchestrator_env(orchestrator: str) -> None:
    os.environ["AGENT_ORCHESTRATOR"] = orchestrator.strip().lower()


def _apply_provider_env(provider: str | None, model: str | None) -> None:
    if provider and provider.strip():
        os.environ["AGENT_DEFAULT_PROVIDER"] = provider.strip()
    if model and model.strip():
        os.environ["AGENT_DEFAULT_MODEL"] = model.strip()
        # The pi llama-cpp provider registers exactly one model in its catalog —
        # the one from AGENT_LLAMA_MODEL_ID — so a model chosen for the llama-cpp
        # provider must also land there; otherwise set_model fails with
        # "Model not found: llama-cpp/<model>". Must be set before the pi agent
        # process is spawned (create_agent_runtime) so the child inherits it.
        prov = (provider or os.environ.get("AGENT_DEFAULT_PROVIDER") or "").strip()
        try:
            _ensure_agent_imports()
            from pi_agent_config import PROVIDER_HF, PROVIDER_LLAMA, normalize_provider

            normalized = normalize_provider(prov)
            if normalized == PROVIDER_LLAMA:
                os.environ["AGENT_LLAMA_MODEL_ID"] = model.strip()
            elif normalized == PROVIDER_HF:
                # The pi huggingface provider registers exactly one model in its
                # catalog — the one from AGENT_HF_MODEL_ID — so a model chosen for
                # the huggingface provider must also land there (same pattern as
                # llama-cpp above) or set_model fails with "Model not found".
                os.environ["AGENT_HF_MODEL_ID"] = model.strip()
        except ImportError:
            key = prov.lower().replace("_", "-")
            if key in ("", "llama-cpp", "llama"):
                os.environ["AGENT_LLAMA_MODEL_ID"] = model.strip()
            elif key in ("huggingface", "hf"):
                os.environ["AGENT_HF_MODEL_ID"] = model.strip()


def _consume_prompt_events(
    runtime: Any, prompt: str, *, timeout_s: float
) -> TurnResult:
    # The deadline must also fire while the event generator is blocked (e.g. a
    # hung LLM/tool stream that never yields the next event), so the generator
    # runs on a daemon thread feeding a queue that we poll with the remaining
    # time budget. Checking the deadline only per yielded event would hang
    # forever on a silent stall.
    import queue
    import threading

    from agent_runtime import AgentStreamEvent

    events: list[Any] = []
    deadline = time.monotonic() + max(1.0, timeout_s)
    error: str | None = None
    _SENTINEL = object()
    _q: "queue.Queue[Any]" = queue.Queue()

    def _pump() -> None:
        try:
            for event in runtime.prompt_events(prompt):
                _q.put(event)
        except Exception as exc:  # surfaced to the consumer below
            _q.put(exc)
        finally:
            _q.put(_SENTINEL)

    threading.Thread(target=_pump, daemon=True).start()
    timed_out = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            break
        try:
            item = _q.get(timeout=remaining)
        except queue.Empty:
            timed_out = True
            break
        if item is _SENTINEL:
            break
        if isinstance(item, Exception):
            error = str(item)
            break
        events.append(item)
        if isinstance(item, AgentStreamEvent) and item.kind == "error":
            error = item.text or "Agent error"
        if isinstance(item, AgentStreamEvent) and item.kind == "done":
            break
    if timed_out:
        try:
            runtime.abort()
        except Exception:
            pass
        error = f"Timed out after {timeout_s}s"
    tool_args = record_tool_calls_from_events(events)
    return TurnResult(
        orchestrator=str(getattr(runtime, "orchestrator", "")),
        session_hash="",
        workspace=Path("."),
        events=events,
        tool_args=tool_args,
        error=error,
        elapsed_s=0.0,
    )


def _estimate_tokens_from_messages(messages: list[dict[str, Any]]) -> tuple[int, int]:
    """Chars/``PI_SESSION_CHARS_PER_TOKEN`` estimate over session messages.

    Input approximates the full re-sent history (all message content); output
    counts assistant text only. Used when the backend reports no usage.
    """
    try:
        chars_per_token = max(
            1.0, float(os.environ.get("PI_SESSION_CHARS_PER_TOKEN") or 4)
        )
    except ValueError:
        chars_per_token = 4.0
    chars_in = 0
    chars_out = 0
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        text = message.get("content")
        text = text if isinstance(text, str) else ""
        if message.get("role") == "assistant":
            chars_out += len(text)
        chars_in += len(text)
    return round(chars_in / chars_per_token), round(chars_out / chars_per_token)


def run_agent_turn(
    *,
    orchestrator: str,
    session_hash: str,
    prompt: str,
    provider: str | None = None,
    model: str | None = None,
    timeout_s: float = 7200.0,
) -> TurnResult:
    """Run one redaction task prompt through Pi or LangGraph."""
    _apply_orchestrator_env(orchestrator)
    _apply_provider_env(provider, model)
    if orchestrator == "pi":
        # Regenerate pi's models.json/settings.json from the current AGENT_* env
        # before the pi process is spawned: the node reads its model registry from
        # those files, so a --model for the llama-cpp provider must be written there
        # or set_model fails with "Model not found: llama-cpp/<model>".
        try:
            _ensure_agent_imports()
            from pi_agent_config import write_runtime_config

            write_runtime_config()
        except ImportError:
            pass
        # Match the Gradio app prompt path (_build_pi_prompt_message): without the
        # workspace boundary prefix the benchmark/regression agent gets no absolute
        # skills path and no stay-inside-the-workspace rule, so small models hunt
        # the filesystem for skills (a `find /` on a Windows host crawls OneDrive
        # for hours and blocks the whole turn).
        try:
            from pi_workspace_skills import workspace_boundary_prefix
            from session_workspace import workspace_context_prefix

            prompt = (
                workspace_boundary_prefix(session_hash)
                + workspace_context_prefix(session_hash)
                + prompt
            )
        except ImportError:
            pass
    from agent_runtime import AgentRuntimeError, create_agent_runtime

    started = time.monotonic()
    runtime = create_agent_runtime(session_hash)
    runtime.start()
    if provider or model:
        prov = (provider or os.environ.get("AGENT_DEFAULT_PROVIDER") or "").strip()
        mod = (model or os.environ.get("AGENT_DEFAULT_MODEL") or "").strip()
        if prov and mod:
            runtime.apply_backend(prov, mod)
        elif prov:
            runtime.set_model(prov, mod or "")
    usage_baseline = None
    if orchestrator == "pi":
        try:
            from pi_session_usage import resolve_session_token_usage

            usage_baseline = resolve_session_token_usage(runtime)
        except Exception:
            usage_baseline = None
    try:
        result = _consume_prompt_events(runtime, prompt, timeout_s=timeout_s)
        if orchestrator == "pi":
            # Capture orchestrator token usage before the runtime is closed.
            try:
                from pi_session_usage import usage_for_completed_turn

                usage = usage_for_completed_turn(runtime, usage_baseline)
                result.llm_input_tokens = usage.llm_input_tokens
                result.llm_output_tokens = usage.llm_output_tokens
            except Exception:
                pass
        else:
            # LangGraph and other in-process runtimes: usage accumulated from
            # AIMessage.usage_metadata during streaming; fall back to a chars/4
            # estimate over the session messages when the backend reports none.
            try:
                usage = getattr(runtime, "llm_token_usage", None)
                if isinstance(usage, dict):
                    result.llm_input_tokens = int(usage.get("input_tokens") or 0)
                    result.llm_output_tokens = int(usage.get("output_tokens") or 0)
            except Exception:
                pass
            if not (result.llm_input_tokens or result.llm_output_tokens):
                try:
                    est_in, est_out = _estimate_tokens_from_messages(
                        runtime.get_messages()
                    )
                    result.llm_input_tokens = est_in
                    result.llm_output_tokens = est_out
                except Exception:
                    pass
        try:
            from pi_session_usage import last_assistant_text_from_messages

            result.final_output = last_assistant_text_from_messages(
                runtime.get_messages()
            )
        except Exception:
            pass
    finally:
        try:
            runtime.close()
        except Exception:
            pass
    result.session_hash = session_hash
    result.elapsed_s = round(time.monotonic() - started, 2)
    if orchestrator == "pi" and not runtime.running and result.error is None:
        # Pi RPC may fail to start (missing node pi).
        pass
    if result.error and orchestrator == "pi":
        raise AgentRuntimeError(result.error)
    return result


def _stage_gold_pdf_under_upload_root(pdf_path: Path, *, session_hash: str) -> Path:
    """Copy gold PDF into Gradio upload root when it lives under eval/gold or example_data."""
    from redaction_prompt import upload_root

    source = pdf_path.resolve()
    root = upload_root()
    try:
        source.relative_to(root)
        return source
    except ValueError:
        pass
    tag = "".join(ch for ch in session_hash if ch.isalnum())[:16] or "eval"
    dest = (root / f"{tag}_{source.name}").resolve()
    try:
        dest.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Staged upload path is outside upload root: {dest}") from exc
    if source != dest:
        shutil.copyfile(source, dest)
    return dest


def seed_gold_case_workspace(
    gold_case_dir: Path,
    session_hash: str,
    settings: "Any | None" = None,
) -> tuple[Path, str, str]:
    """
    Copy gold case PDF + build redaction prompt into the session workspace.

    Returns ``(workspace_dir, pdf_basename, full_prompt)``.
    """
    repo_root, _, _ = _ensure_agent_imports()
    from bootstrap_pi_config import ensure_pi_config_env

    ensure_pi_config_env(repo_root)
    from redaction_prompt import prepare_redaction_task
    from session_workspace import ensure_session_workspace

    gold_case_dir = gold_case_dir.resolve()
    instructions = _read_text(gold_case_dir / "instructions.txt")
    if not instructions:
        instructions = _read_text(gold_case_dir / "instruction.txt")
    pdf_path = _stage_gold_pdf_under_upload_root(
        resolve_gold_case_pdf(gold_case_dir), session_hash=session_hash
    )
    workspace = ensure_session_workspace(session_hash)
    file_name, prompt, _renamed = prepare_redaction_task(
        pdf_path,
        instructions,
        workspace_dir=workspace,
        settings=settings,
    )
    return workspace, file_name, prompt


seed_fixture_workspace = seed_gold_case_workspace  # deprecated alias


def write_run_artifacts(
    run_dir: Path,
    *,
    turn: TurnResult | None,
    discovered: dict[str, Path | None],
    gold_case_dir: Path,
    gates_only: bool = False,
) -> dict[str, Path | None]:
    """Persist agent outputs and metadata under *run_dir*.

    In real agent runs (``gates_only=False``) gold artifacts are **never** copied
    over missing run outputs — comparing gold to gold would silently score 1.0.
    The fallback only applies to gates-only runs, where no agent turn happens.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path | None] = {
        "review_csv": None,
        "ocr_words_csv": None,
        "redacted_pdf": None,
        "tool_args": None,
    }
    if turn is not None:
        meta = {
            "orchestrator": turn.orchestrator,
            "session_hash": turn.session_hash,
            "elapsed_s": turn.elapsed_s,
            "error": turn.error,
            "provider": os.environ.get("AGENT_DEFAULT_PROVIDER"),
            "model": os.environ.get("AGENT_DEFAULT_MODEL"),
            "llm_input_tokens": turn.llm_input_tokens,
            "llm_output_tokens": turn.llm_output_tokens,
            "final_output": turn.final_output,
        }
        (run_dir / "turn_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        tool_path = run_dir / "tool_args.json"
        tool_path.write_text(json.dumps(turn.tool_args, indent=2), encoding="utf-8")
        paths["tool_args"] = tool_path

    for key, src in discovered.items():
        if src is None or not src.is_file():
            continue
        if key == "review_csv":
            dest = run_dir / "agent_review_file.csv"
        elif key == "ocr_words_csv":
            dest = run_dir / "ocr_results_with_words.csv"
        elif key == "redacted_pdf":
            dest = run_dir / "redacted.pdf"
        else:
            dest = run_dir / src.name
        shutil.copy2(src, dest)
        paths[key] = dest

    # Fall back to fixture offline artifacts for gates-only runs only. In real
    # agent runs a missing artifact must stay missing so the gates score it as
    # skipped/failed instead of comparing gold to gold (which would report a
    # perfect 1.0).
    if gates_only:
        from run_policy_gate import _discover_gold_case_files

        gold_files = _discover_gold_case_files(gold_case_dir)
        for key, fixture_key in (
            ("review_csv", "review_csv"),
            ("ocr_words_csv", "ocr_words_csv"),
            ("redacted_pdf", "redacted_pdf"),
        ):
            if paths.get(key) is not None:
                continue
            src = gold_files.get(fixture_key)
            if src is not None and src.is_file():
                if key == "review_csv":
                    dest = run_dir / "agent_review_file.csv"
                elif key == "ocr_words_csv":
                    dest = run_dir / "ocr_results_with_words.csv"
                else:
                    dest = run_dir / "redacted.pdf"
                if not dest.is_file():
                    shutil.copy2(src, dest)
                paths[key] = dest

    manifest_src = gold_case_dir / "manifest.json"
    if manifest_src.is_file():
        shutil.copy2(manifest_src, run_dir / "manifest.json")
        # Stamp the effective hybrid Textract/VLM env so eval CSV rows can
        # attribute boosted Textract scores to hybrid mode per run (the ambient
        # env at CSV rebuild time is not reliable for historical runs).
        hybrid_vlm_flag, hybrid_threshold = effective_hybrid_ocr_env()
        try:
            manifest_dst = run_dir / "manifest.json"
            data = json.loads(manifest_dst.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["run_hybrid_textract_bedrock_vlm"] = hybrid_vlm_flag
                if hybrid_threshold:
                    data["run_hybrid_ocr_confidence_threshold"] = hybrid_threshold
                manifest_dst.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError):
            pass
        if not gates_only:
            # The copied manifest describes how the GOLD was produced; stamp the
            # run's own OCR method so ocr_method_mismatch can actually fire.
            pinned = (os.environ.get("AGENT_PIN_OCR_METHOD") or "").strip()
            if pinned:
                manifest_dst = run_dir / "manifest.json"
                try:
                    data = json.loads(manifest_dst.read_text(encoding="utf-8"))
                    data["ocr_method"] = pinned
                    data["run_ocr_method_pinned"] = True
                    manifest_dst.write_text(
                        json.dumps(data, indent=2), encoding="utf-8"
                    )
                except (OSError, json.JSONDecodeError):
                    pass
    return paths


def _same_bytes(a: Path, b: Path) -> bool:
    import hashlib

    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        return (
            hashlib.md5(a.read_bytes()).hexdigest()
            == hashlib.md5(b.read_bytes()).hexdigest()
        )
    except OSError:
        return False


def run_deterministic_gates(
    run_dir: Path,
    gold_case_dir: Path,
    *,
    min_gold_f1: float | None = None,
    require_pass_strict: bool = True,
    compare_extraction: bool = True,
    allow_gold_fallback: bool = False,
) -> GateSummary:
    """Run policy gate, optional extraction F1, optional gold geometry compare.

    ``allow_gold_fallback`` permits using the gold case's own artifacts when run
    artifacts are missing (gates-only smoke runs). Real runs must leave it False:
    otherwise a missing agent output silently compares gold to gold and scores
    a perfect 1.0.
    """
    from compare_policy_lists import compare_policy_extraction, load_observed_tool_args
    from compare_review_csvs import compare_review_csvs
    from run_policy_gate import (
        _discover_gold_case_files,
        _read_pattern_file,
        run_policy_gate,
    )

    summary = GateSummary()
    exit_code = 0
    run_dir = run_dir.resolve()
    gold_case_dir = gold_case_dir.resolve()
    artifact_paths = {
        "review_csv": run_dir / "agent_review_file.csv",
        "ocr_words_csv": run_dir / "ocr_results_with_words.csv",
        "redacted_pdf": run_dir / "redacted.pdf",
        "tool_args": run_dir / "tool_args.json",
    }
    for key, path in list(artifact_paths.items()):
        if not path.is_file():
            artifact_paths[key] = None  # type: ignore[assignment]

    gold_discovered = _discover_gold_case_files(gold_case_dir)
    if allow_gold_fallback:
        review_csv = artifact_paths["review_csv"] or gold_discovered.get("review_csv")
        ocr_csv = artifact_paths["ocr_words_csv"] or gold_discovered.get(
            "ocr_words_csv"
        )
        redacted = artifact_paths["redacted_pdf"] or gold_discovered.get("redacted_pdf")
    else:
        review_csv = artifact_paths["review_csv"]
        ocr_csv = artifact_paths["ocr_words_csv"]
        redacted = artifact_paths["redacted_pdf"]

    # Self-score guard: if the run artifact is byte-identical to the gold file,
    # the comparison would be gold-vs-gold (perfect score). Mark the metric
    # skipped instead.
    gold_review = gold_discovered.get("review_csv")
    review_self_scored = bool(
        review_csv
        and gold_review
        and Path(review_csv).is_file()
        and Path(gold_review).is_file()
        and _same_bytes(Path(review_csv), Path(gold_review))
    )
    gold_ocr = gold_discovered.get("ocr_words_csv")
    ocr_self_scored = bool(
        ocr_csv
        and gold_ocr
        and Path(ocr_csv).is_file()
        and Path(gold_ocr).is_file()
        and _same_bytes(Path(ocr_csv), Path(gold_ocr))
    )

    if review_csv is None or not Path(review_csv).is_file():
        summary.messages.append("Missing review CSV for policy gate.")
        summary.exit_code = 2
        return summary
    if ocr_csv is None or not Path(ocr_csv).is_file():
        summary.messages.append("Missing OCR words CSV for policy gate.")
        summary.exit_code = 2
        return summary

    must_redact = _read_pattern_file(gold_discovered.get("must_redact_file"))
    must_not = _read_pattern_file(gold_discovered.get("must_not_redact_file"))

    summary.policy_gate = run_policy_gate(
        review_csv=Path(review_csv),
        ocr_words_csv=Path(ocr_csv),
        must_redact=must_redact,
        must_not_redact=must_not,
        redacted_pdf=Path(redacted) if redacted and Path(redacted).is_file() else None,
    )
    (run_dir / "policy_gate.json").write_text(
        json.dumps(summary.policy_gate, indent=2), encoding="utf-8"
    )
    if require_pass_strict and not summary.policy_gate.get("pass_strict"):
        summary.messages.append("Policy gate: pass_strict is false.")
        exit_code = 1

    tool_args_path = artifact_paths["tool_args"] or gold_discovered.get("tool_args")
    gold_must = gold_discovered.get("must_redact_file")
    gold_not = gold_discovered.get("must_not_redact_file")
    gold_deny = gold_case_dir / "expected_deny_list.txt"
    if not gold_deny.is_file():
        gold_deny = gold_case_dir / "deny_list.txt"

    if compare_extraction and tool_args_path and Path(tool_args_path).is_file():
        if gold_must and gold_must.is_file():
            from compare_policy_lists import extract_lists_from_tool_calls

            observed = extract_lists_from_tool_calls(
                load_observed_tool_args(Path(tool_args_path))
            )
            report = compare_policy_extraction(
                gold_must_redact=_read_pattern_file(gold_must),
                gold_must_not_redact=_read_pattern_file(gold_not),
                gold_deny_list=_read_pattern_file(
                    gold_deny if gold_deny.is_file() else None
                ),
                observed_must_redact=observed["must_redact"],
                observed_must_not_redact=observed["must_not_redact"],
                observed_deny_list=observed["deny_list"],
            )
            summary.policy_extraction = report.to_dict()
            (run_dir / "policy_extraction.json").write_text(
                json.dumps(summary.policy_extraction, indent=2, default=str),
                encoding="utf-8",
            )
            if not report.guardrail.get("pass", True):
                summary.messages.append(
                    f"Policy extraction guardrail failed: {report.guardrail.get('issues')}"
                )
                exit_code = max(exit_code, 1)

    ideal = gold_case_dir / "ideal_review_file.csv"
    agent_review = artifact_paths["review_csv"] or review_csv
    geo_skip = geometry_skip_reason(run_dir, gold_case_dir)
    if geo_skip:
        summary.gold_geometry_skip_reason = geo_skip
        summary.messages.append(f"gold_geometry skipped: {geo_skip}")
        (run_dir / "gold_geometry.json").write_text(
            json.dumps({"skipped": True, "skip_reason": geo_skip}, indent=2),
            encoding="utf-8",
        )
    elif review_self_scored:
        summary.messages.append(
            "Review CSV identical to gold (self-score) — gold_geometry skipped."
        )
        (run_dir / "gold_geometry.json").write_text(
            json.dumps(
                {
                    "skipped": True,
                    "skip_reason": "agent review CSV identical to gold ideal_review_file.csv",
                }
            ),
            encoding="utf-8",
        )
    elif ideal.is_file() and agent_review and Path(agent_review).is_file():
        geo_opts = gold_geometry_compare_options()
        report = compare_review_csvs(
            ideal,
            agent_review,
            threshold=geo_opts["threshold"],
            mode=geo_opts["mode"],
            many_to_one=geo_opts["many_to_one"],
            scoring=geo_opts["scoring"],
        )
        summary.gold_geometry = report.to_dict()
        (run_dir / "gold_geometry.json").write_text(
            json.dumps(summary.gold_geometry, indent=2, default=str), encoding="utf-8"
        )
        min_gold = (
            min_gold_f1
            if min_gold_f1 is not None
            else _env_float("AGENT_EVAL_MIN_GOLD_F1")
        )
        if min_gold is not None and report.f1 < min_gold:
            summary.messages.append(f"Gold F1 {report.f1} below {min_gold}.")
            exit_code = 1

    from compare_ocr_words_csvs import OcrCompareReport, compare_ocr_gold_for_run

    if ocr_self_scored:
        ocr_report = OcrCompareReport(
            skipped=True,
            skip_reason="run OCR words CSV identical to gold (self-score)",
        )
        summary.messages.append(ocr_report.skip_reason)
    else:
        ocr_report = compare_ocr_gold_for_run(
            gold_case_dir=gold_case_dir, run_dir=run_dir
        )
    summary.ocr_gold = ocr_report.to_dict()
    (run_dir / "ocr_gold.json").write_text(
        json.dumps(summary.ocr_gold, indent=2, default=str), encoding="utf-8"
    )
    # Fixed position-aware variant (word bbox IoU >= 0.75) so summary CSVs can
    # carry text-only and IoU-0.75 OCR scores side by side.
    OCR_IOU75_THRESHOLD = 0.75
    if ocr_self_scored:
        ocr_iou75_report = OcrCompareReport(
            skipped=True,
            skip_reason="run OCR words CSV identical to gold (self-score)",
        )
    else:
        ocr_iou75_report = compare_ocr_gold_for_run(
            gold_case_dir=gold_case_dir,
            run_dir=run_dir,
            bbox_iou_threshold=OCR_IOU75_THRESHOLD,
        )
    (run_dir / "ocr_gold_iou75.json").write_text(
        json.dumps(ocr_iou75_report.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    # Fixed coverage variant (observed box covers >= 90% of the gold word box):
    # the redaction-relevant "is the word covered?" score, which tolerates
    # padded boxes that IoU penalises.
    GOLD_COV90_THRESHOLD = 0.9
    if ocr_self_scored:
        ocr_cov90_report = OcrCompareReport(
            skipped=True,
            skip_reason="run OCR words CSV identical to gold (self-score)",
        )
    else:
        ocr_cov90_report = compare_ocr_gold_for_run(
            gold_case_dir=gold_case_dir,
            run_dir=run_dir,
            bbox_iou_threshold=0,
            gold_coverage_threshold=GOLD_COV90_THRESHOLD,
        )
    (run_dir / "ocr_gold_cov90.json").write_text(
        json.dumps(ocr_cov90_report.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    # Fixed ink-coverage variant (observed box covers >= 90% of the actual ink
    # pixels inside the gold word box): unlike gold-box coverage this ignores
    # whitespace inside the gold box, so tight VLM boxes around the glyphs are
    # not penalised, while boxes that clip ink still fail. Skipped gracefully
    # when the source document cannot be resolved or rendered.
    GOLD_INK90_THRESHOLD = _env_float("AGENT_EVAL_OCR_INK_COVERAGE_THRESHOLD") or 0.9
    if ocr_self_scored:
        ocr_ink90_report = OcrCompareReport(
            skipped=True,
            skip_reason="run OCR words CSV identical to gold (self-score)",
        )
    else:
        ocr_ink90_report = compare_ocr_gold_for_run(
            gold_case_dir=gold_case_dir,
            run_dir=run_dir,
            bbox_iou_threshold=0,
            ink_coverage_threshold=GOLD_INK90_THRESHOLD,
        )
    (run_dir / "ocr_gold_ink90.json").write_text(
        json.dumps(ocr_ink90_report.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    if not ocr_report.skipped:
        min_ocr = _env_float("AGENT_EVAL_MIN_OCR_F1")
        if min_ocr is not None and ocr_report.f1 < min_ocr:
            summary.messages.append(f"OCR gold F1 {ocr_report.f1} below {min_ocr}.")
            exit_code = max(exit_code, 1)

    summary.exit_code = exit_code
    return summary


def run_regression(
    *,
    gold_case_dir: Path,
    orchestrator: OrchestratorChoice = "langgraph",
    session_hash: str | None = None,
    run_dir: Path | None = None,
    gates_only: bool = False,
    provider: str | None = None,
    model: str | None = None,
    timeout_s: float = 7200.0,
    min_gold_f1: float | None = None,
    ocr_method: str | None = None,
    pii_method: str | None = None,
) -> tuple[GateSummary, Path]:
    """Full regression pipeline; returns gate summary and output directory.

    ``ocr_method`` / ``pii_method`` override the agent-side task prompt defaults
    (e.g. from benchmark CLI flags); ``AGENT_PIN_OCR_METHOD`` / ``AGENT_PIN_PII_METHOD``
    additionally hard-pin the values used by remote ``/doc_redact`` calls.
    """
    repo_root, _, eval_dir = _ensure_agent_imports()
    gold_case_dir = gold_case_dir.resolve()
    case_id = gold_case_dir.name
    stamp = time.strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:8]
    out = run_dir or (eval_dir / "runs" / f"{case_id}_{stamp}_{short_id}")
    out.mkdir(parents=True, exist_ok=True)

    session = session_hash or f"agent_eval_{case_id}_{short_id}"
    turn: TurnResult | None = None
    workspace_for_search = repo_root / "workspace"

    if not gates_only:
        settings = None
        if ocr_method or pii_method:
            from redaction_prompt import RedactionTaskSettings

            defaults = RedactionTaskSettings()
            settings = RedactionTaskSettings(
                ocr_method=(ocr_method or defaults.ocr_method),
                pii_method=(pii_method or defaults.pii_method),
            )
        workspace, _pdf_name, prompt = seed_gold_case_workspace(
            gold_case_dir, session, settings=settings
        )
        workspace_for_search = workspace
        orchestrators: list[str]
        if orchestrator == "both":
            orchestrators = ["langgraph", "pi"]
        else:
            orchestrators = [orchestrator]

        last_turn: TurnResult | None = None
        for orch in orchestrators:
            orch_out = out / orch if orchestrator == "both" else out
            orch_out.mkdir(parents=True, exist_ok=True)
            last_turn = run_agent_turn(
                orchestrator=orch,
                session_hash=session,
                prompt=prompt,
                provider=provider,
                model=model,
                timeout_s=timeout_s,
            )
            discovered = discover_artifacts(workspace)
            write_run_artifacts(
                orch_out,
                turn=last_turn,
                discovered=discovered,
                gold_case_dir=gold_case_dir,
                gates_only=False,
            )
            if last_turn.error:
                summary = GateSummary(
                    exit_code=1,
                    messages=[f"{orch} turn failed: {last_turn.error}"],
                )
                return summary, orch_out
        turn = last_turn
        if orchestrator == "both":
            # Score LangGraph run dir by default; Pi artifacts remain alongside.
            out = out / "langgraph"
    else:
        write_run_artifacts(
            out,
            turn=None,
            discovered=discover_artifacts(workspace_for_search),
            gold_case_dir=gold_case_dir,
            gates_only=True,
        )

    gates = run_deterministic_gates(
        out,
        gold_case_dir,
        min_gold_f1=min_gold_f1,
        allow_gold_fallback=gates_only,
    )
    if turn and turn.error:
        gates.messages.append(f"Turn error (scored artifacts anyway): {turn.error}")
    return gates, out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Local agent regression harness.")
    p.add_argument(
        "--gold",
        "--fixture",
        type=Path,
        dest="gold_case_dir",
        required=True,
        help="Gold case directory.",
    )
    p.add_argument(
        "--orchestrator",
        choices=("langgraph", "pi", "both"),
        default=os.environ.get("AGENT_ORCHESTRATOR", "langgraph"),
        help="Orchestrator backend (default: env or langgraph).",
    )
    p.add_argument(
        "--gates-only",
        action="store_true",
        help="Skip live agent; score artifacts already in fixture or workspace.",
    )
    p.add_argument("--provider", help="Override AGENT_DEFAULT_PROVIDER.")
    p.add_argument("--model", help="Override AGENT_DEFAULT_MODEL.")
    p.add_argument("--session-hash", help="Gradio-style session id for workspace.")
    p.add_argument(
        "--run-dir", type=Path, help="Output directory (default: eval/runs/...)."
    )
    timeout_env = (
        os.environ.get("BENCHMARK_TIMEOUT_S")
        or os.environ.get("AGENT_RUN_TIMEOUT_S")
        or ""
    ).strip()
    try:
        timeout_default = float(timeout_env) if timeout_env else 7200.0
    except ValueError:
        timeout_default = 7200.0
    p.add_argument(
        "--timeout-s",
        type=float,
        default=timeout_default,
        help="Overall per-case agent-run timeout in seconds "
        "(default: $BENCHMARK_TIMEOUT_S / $AGENT_RUN_TIMEOUT_S, else 7200 = 2h).",
    )
    p.add_argument(
        "--min-gold-f1", type=float, default=None, help="Minimum gold CSV F1."
    )
    p.add_argument(
        "--allow-fail", action="store_true", help="Exit 0 even when gates fail."
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary, out_dir = run_regression(
            gold_case_dir=args.gold_case_dir,
            orchestrator=args.orchestrator,  # type: ignore[arg-type]
            session_hash=args.session_hash,
            run_dir=args.run_dir,
            gates_only=args.gates_only,
            provider=args.provider,
            model=args.model,
            timeout_s=args.timeout_s,
            min_gold_f1=args.min_gold_f1,
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Regression failed: {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {"run_dir": str(out_dir), "summary": asdict(summary)}, indent=2, default=str
        )
    )
    for msg in summary.messages:
        print(msg, file=sys.stderr)
    try:
        from eval_run_summary_csv import append_regression_run_row

        append_regression_run_row(
            gates=summary,
            run_dir=out_dir,
            gold_case_dir=args.gold_case_dir.resolve(),
            orchestrator=args.orchestrator,
        )
    except ImportError:
        pass
    if args.allow_fail:
        return 0
    return int(summary.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
