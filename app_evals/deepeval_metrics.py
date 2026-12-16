"""DeepEval metrics tied to deterministic agent-redact eval gates."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

try:
    from deepeval.metrics import BaseMetric, TaskCompletionMetric, ToolCorrectnessMetric
    from deepeval.test_case import LLMTestCase, ToolCall
except ImportError:  # pragma: no cover - optional dev dependency
    BaseMetric = object  # type: ignore[misc, assignment]
    LLMTestCase = Any  # type: ignore[misc, assignment]
    TaskCompletionMetric = None  # type: ignore[misc, assignment]
    ToolCorrectnessMetric = None  # type: ignore[misc, assignment]
    ToolCall = None  # type: ignore[misc, assignment]


class PolicyStrictMetric(BaseMetric):
    """
    Pass when ``run_policy_gate`` reports ``pass_strict`` for a fixture/run dir.

    ``LLMTestCase.expected_output`` must be JSON with either:
      - ``{"fixture": "<path>"}``  (gates-only on fixture artifacts)
      - ``{"run_dir": "<path>", "fixture": "<path>"}`` after a live run
    """

    def __init__(self, threshold: float = 1.0) -> None:
        self.threshold = threshold
        self.score = 0.0
        self.success = False
        self.reason = ""
        self.verbose_mode = False

    def measure(self, test_case: LLMTestCase) -> float:  # type: ignore[override]
        payload = _parse_expected_payload(test_case)
        gold_key = payload.get("gold_case") or payload.get("fixture")
        if not gold_key:
            raise ValueError('expected_output JSON must include "gold_case" path')
        gold_case = Path(str(gold_key)).resolve()
        run_dir = Path(payload.get("run_dir") or gold_case).resolve()

        gate_path = run_dir / "policy_gate.json"
        if gate_path.is_file():
            try:
                data = json.loads(gate_path.read_text(encoding="utf-8"))
                passed = bool(data.get("pass_strict"))
            except (OSError, json.JSONDecodeError, TypeError):
                passed = False
        else:
            from run_agent_regression import run_deterministic_gates

            summary = run_deterministic_gates(
                run_dir,
                gold_case,
                require_pass_strict=True,
                compare_extraction=bool(payload.get("compare_extraction", True)),
            )
            passed = bool((summary.policy_gate or {}).get("pass_strict"))
        self.success = passed
        self.score = 1.0 if passed else 0.0
        if passed:
            self.reason = "pass_strict is true (policy gate)."
        else:
            self.reason = "; ".join(summary.messages) or "policy gate failed"
        return self.score

    async def a_measure(self, test_case: LLMTestCase) -> float:  # type: ignore[override]
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success


def load_expected_tool_names(fixture_dir: Path) -> list[str]:
    """Tool names for :class:`ToolCorrectnessMetric` from fixture metadata."""
    fixture_dir = fixture_dir.resolve()
    traj_path = fixture_dir / "expected_tool_trajectory.json"
    if traj_path.is_file():
        data = json.loads(traj_path.read_text(encoding="utf-8"))
        tools = data.get("tools")
        if isinstance(tools, list):
            return [str(t).strip() for t in tools if str(t).strip()]
    tool_args = fixture_dir / "tool_args.json"
    if tool_args.is_file():
        from compare_policy_lists import load_observed_tool_args

        calls = load_observed_tool_args(tool_args).get("tool_calls") or []
        names: list[str] = []
        for call in calls:
            if isinstance(call, dict):
                name = str(call.get("tool") or call.get("name") or "").strip()
                if name:
                    names.append(name)
        return names
    return []


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_first(*names: str) -> str:
    """First non-empty env value among ``names`` (new names before legacy)."""
    for name in names:
        raw = (os.environ.get(name) or "").strip()
        if raw:
            return raw
    return ""


# Legacy pre-rename names, still honored as fallbacks so existing shells and
# env files keep working.
LEGACY_OPENAI_ENV = {
    "USE_DEEPEVAL_OPENAI_MODEL": "USE_OPENAI_MODEL",
    "DEEPEVAL_OPENAI_API_KEY": "OPENAI_API_KEY",
    "DEEPEVAL_OPENAI_BASE_URL": "OPENAI_BASE_URL",
    "DEEPEVAL_OPENAI_MODEL_NAME": "OPENAI_MODEL_NAME",
}


def _agent_llama_base_url() -> str:
    """Same OpenAI-compatible URL as Pi ``llama-cpp`` (``AGENT_LLAMA_BASE_URL``)."""
    for key in ("AGENT_LLAMA_BASE_URL", "AGENT_LLAMA_MODE_BASE_URL"):
        raw = (os.environ.get(key) or "").strip().rstrip("/")
        if raw:
            return raw if raw.endswith("/v1") else f"{raw}/v1"
    return ""


def _agent_llama_model_id() -> str:
    return (
        _env_first("AGENT_DEFAULT_MODEL")
        or _env_first("AGENT_LLAMA_MODEL_ID")
        or _env_first(
            "DEEPEVAL_OPENAI_MODEL_NAME",
            LEGACY_OPENAI_ENV["DEEPEVAL_OPENAI_MODEL_NAME"],
        )
        or "gpt-4"
    )


def deepeval_judge_setup_hint() -> str:
    """Human-readable hint when no TaskCompletion judge is configured."""
    return (
        "Configure a DeepEval judge: USE_BEDROCK_JUDGE=1 with AWS_REGION and "
        "AGENT_DEFAULT_MODEL (or DEEPEVAL_BEDROCK_MODEL); or USE_DEEPEVAL_OPENAI_MODEL=1 "
        "with DEEPEVAL_OPENAI_BASE_URL or AGENT_LLAMA_BASE_URL; or USE_LOCAL_MODEL=1."
    )


def _agent_default_provider() -> str:
    return (os.environ.get("AGENT_DEFAULT_PROVIDER") or "").strip().lower()


def _should_try_bedrock_judge() -> bool:
    if _env_truthy("USE_BEDROCK_JUDGE") or _env_truthy("DEEPEVAL_USE_BEDROCK"):
        return True
    if (
        _env_truthy("USE_DEEPEVAL_OPENAI_MODEL")
        or _env_truthy(LEGACY_OPENAI_ENV["USE_DEEPEVAL_OPENAI_MODEL"])
        or _env_truthy("USE_LOCAL_MODEL")
    ):
        return False
    return _agent_default_provider() in {"amazon-bedrock", "bedrock"}


def _bedrock_region() -> str:
    for key in (
        "DEEPEVAL_BEDROCK_REGION",
        "AWS_BEDROCK_REGION",
        "AWS_REGION",
    ):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            return raw
    try:
        from tools.config import AWS_REGION

        return str(AWS_REGION or "").strip()
    except ImportError:
        return ""


def _bedrock_model_id() -> str:
    for key in (
        "DEEPEVAL_BEDROCK_MODEL",
        "AWS_BEDROCK_MODEL_NAME",
        "AGENT_DEFAULT_MODEL",
    ):
        raw = (os.environ.get(key) or "").strip()
        if raw:
            return raw
    return ""


def _build_amazon_bedrock_judge() -> Any | None:
    """DeepEval ``AmazonBedrockModel`` (aiobotocore / default AWS credential chain)."""
    try:
        from deepeval.models import AmazonBedrockModel
    except ImportError:
        return None

    model_id = _bedrock_model_id()
    region = _bedrock_region()
    if not model_id or not region:
        return None

    kwargs: dict[str, Any] = {}
    for env_key, arg in (
        ("AWS_ACCESS_KEY_ID", "aws_access_key_id"),
        ("AWS_SECRET_ACCESS_KEY", "aws_secret_access_key"),
        ("AWS_SESSION_TOKEN", "aws_session_token"),
    ):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            kwargs[arg] = val
    if not kwargs:
        try:
            from tools.config import AWS_ACCESS_KEY, AWS_SECRET_KEY

            if AWS_ACCESS_KEY and AWS_SECRET_KEY:
                kwargs["aws_access_key_id"] = str(AWS_ACCESS_KEY).strip()
                kwargs["aws_secret_access_key"] = str(AWS_SECRET_KEY).strip()
        except ImportError:
            pass

    try:
        return AmazonBedrockModel(model=model_id, region=region, **kwargs)
    except Exception:
        return None


def _local_judge_generation_kwargs() -> dict[str, Any]:
    """
    Extra request-body kwargs for a local OpenAI-compatible judge.

    Returns ``{"extra_body": {...}}`` because the OpenAI SDK's
    ``chat.completions.create()`` rejects unknown top-level kwargs
    (``TypeError: got an unexpected keyword argument``) — server-specific
    fields must ride in ``extra_body``. The default body disables thinking
    via llama.cpp's per-request ``chat_template_kwargs`` (templates that
    don't use the flag ignore it): hybrid reasoning models such as Qwen4
    can otherwise spend the whole per-attempt timeout in chain-of-thought.
    Set ``DEEPEVAL_LOCAL_DISABLE_THINKING=0`` to keep thinking, or
    ``DEEPEVAL_LOCAL_GENERATION_KWARGS`` to a JSON object for a wholesale
    override of the extra body (e.g. ``{"max_tokens": 4096}``).
    """
    raw = (os.environ.get("DEEPEVAL_LOCAL_GENERATION_KWARGS") or "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            extra: dict[str, Any] = {}
        else:
            extra = parsed if isinstance(parsed, dict) else {}
    else:
        disabled = (
            (os.environ.get("DEEPEVAL_LOCAL_DISABLE_THINKING") or "").strip().lower()
        )
        if disabled in {"0", "false", "no", "off"}:
            extra = {}
        else:
            extra = {"chat_template_kwargs": {"enable_thinking": False}}
    return {"extra_body": extra} if extra else {}


def _local_judge_trust_env() -> bool:
    """
    Whether the local judge's HTTP client honors proxy env vars.

    Defaults to False: a stray ``HTTP(S)_PROXY``/``ALL_PROXY`` in the shell
    makes httpx route ``localhost`` judge calls through the proxy, which
    fails with ``ConnectError('All connection attempts failed')`` even though
    the model server is up. Set ``DEEPEVAL_LOCAL_TRUST_ENV=1`` to honor them.
    """
    return (os.environ.get("DEEPEVAL_LOCAL_TRUST_ENV") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


_NO_PROXY_LOCAL_MODEL_CLS: Any | None = None


def _no_proxy_local_model_cls() -> Any:
    """
    A ``LocalModel`` subclass whose httpx client ignores proxy env vars.

    DeepEval's ``LocalModel._build_client`` passes the same kwargs to the sync
    ``OpenAI`` and async ``AsyncOpenAI`` constructors, so a single
    ``http_client`` kwarg cannot serve both (the async one requires an
    ``httpx.AsyncClient``). Overriding ``_build_client`` lets us build the
    correct ``trust_env=False`` client per mode. Set
    ``DEEPEVAL_LOCAL_TRUST_ENV=1`` to keep the SDK default (honor proxies).
    """
    global _NO_PROXY_LOCAL_MODEL_CLS
    if _NO_PROXY_LOCAL_MODEL_CLS is not None:
        return _NO_PROXY_LOCAL_MODEL_CLS
    from deepeval.models import LocalModel
    from openai import AsyncOpenAI

    class _NoProxyLocalModel(LocalModel):
        def _build_client(self, cls):
            if _local_judge_trust_env():
                return super()._build_client(cls)
            import httpx
            from deepeval.models.utils import require_secret_api_key

            key = require_secret_api_key(
                self.local_model_api_key,
                provider_label="Local",
                env_var_name="LOCAL_MODEL_API_KEY",
                param_hint="`api_key` to LocalModel(...)",
            )
            http_cls = httpx.AsyncClient if cls is AsyncOpenAI else httpx.Client
            return cls(
                api_key=key,
                base_url=self.base_url,
                http_client=http_cls(trust_env=False),
                **self._client_kwargs(),
            )

    _NO_PROXY_LOCAL_MODEL_CLS = _NoProxyLocalModel
    return _NoProxyLocalModel


def _deepeval_judge_model() -> Any | None:
    """Judge for DeepEval 4.x metrics (Bedrock, OpenAI-compatible local, or OpenAI)."""
    if _should_try_bedrock_judge():
        bedrock = _build_amazon_bedrock_judge()
        if bedrock is not None:
            return bedrock

    try:
        from deepeval.models import OpenAIModel
    except ImportError:
        return None

    model_name = (
        _env_first("LOCAL_MODEL_NAME")
        or _env_first(
            "DEEPEVAL_OPENAI_MODEL_NAME",
            LEGACY_OPENAI_ENV["DEEPEVAL_OPENAI_MODEL_NAME"],
        )
        or _agent_llama_model_id()
        or "gpt-4"
    )

    if _env_truthy("USE_LOCAL_MODEL"):
        base_url = (os.environ.get("LOCAL_MODEL_BASE_URL") or "").strip()
        if not base_url:
            base_url = _agent_llama_base_url()
        if not base_url:
            return None
        api_key = (os.environ.get("LOCAL_MODEL_API_KEY") or "local").strip()
        return _no_proxy_local_model_cls()(
            model=model_name,
            base_url=base_url,
            api_key=api_key,
            generation_kwargs=_local_judge_generation_kwargs(),
        )

    if _env_truthy("USE_DEEPEVAL_OPENAI_MODEL") or _env_truthy(
        LEGACY_OPENAI_ENV["USE_DEEPEVAL_OPENAI_MODEL"]
    ):
        base_url = _env_first(
            "DEEPEVAL_OPENAI_BASE_URL", LEGACY_OPENAI_ENV["DEEPEVAL_OPENAI_BASE_URL"]
        )
        if not base_url:
            base_url = _agent_llama_base_url()
        api_key = _env_first(
            "DEEPEVAL_OPENAI_API_KEY",
            LEGACY_OPENAI_ENV["DEEPEVAL_OPENAI_API_KEY"],
            "local",
        )
        if base_url:
            return _no_proxy_local_model_cls()(
                model=model_name,
                base_url=base_url,
                api_key=api_key,
                generation_kwargs=_local_judge_generation_kwargs(),
            )
        if api_key:
            return OpenAIModel(model=model_name)

    return None


def expected_tool_calls(fixture_dir: Path) -> list[Any]:
    """DeepEval 4.x ``LLMTestCase.expected_tools`` from fixture metadata."""
    if ToolCall is None:
        return []
    return [ToolCall(name=n) for n in load_expected_tool_names(fixture_dir)]


def build_regression_deepeval_metrics(
    fixture_dir: Path,
    *,
    include_policy_strict: bool = True,
    include_tool_correctness: bool = True,
    include_task_completion: bool = True,
    task_completion_threshold: float = 0.7,
    tool_correctness_threshold: float = 0.5,
    task: str | None = None,
) -> list[Any]:
    """
    Metrics for local agent regression via ``assert_test``.

    - ``PolicyStrictMetric`` — deterministic policy gate (always safe offline).
    - ``ToolCorrectnessMetric`` — needs a LangGraph trace with tool spans
      (set ``AGENT_EVAL_DEEPEVAL_TRACING=1`` for LangGraph live runs).
    - ``TaskCompletionMetric`` — LLM judge over the full trace (Bedrock via
      ``USE_BEDROCK_JUDGE=1``, OpenAI-compatible local server, or OpenAI); not
      necessarily the same runtime as the orchestrator unless env aligns them.
    """
    if ToolCorrectnessMetric is None or TaskCompletionMetric is None:
        raise ImportError("deepeval is not installed")

    metrics: list[Any] = []
    if include_policy_strict:
        metrics.append(PolicyStrictMetric())

    expected_names = load_expected_tool_names(fixture_dir)
    if include_tool_correctness and expected_names:
        tc_kwargs: dict[str, Any] = {
            "threshold": tool_correctness_threshold,
            "should_consider_ordering": False,
            "should_exact_match": False,
            # Sync path scores tools_called vs expected_tools without LLM tool-selection.
            "async_mode": False,
        }
        judge = _deepeval_judge_model()
        if judge is not None:
            tc_kwargs["model"] = judge
        # DeepEval 3.x: expected tools on the metric; 4.x: on LLMTestCase.expected_tools.
        sig = inspect.signature(ToolCorrectnessMetric.__init__)
        if "expected_tools" in sig.parameters:
            tc_kwargs["expected_tools"] = expected_tool_calls(fixture_dir)
        try:
            metrics.append(ToolCorrectnessMetric(**tc_kwargs))
        except Exception:
            pass

    if include_task_completion:
        kwargs: dict[str, Any] = {"threshold": task_completion_threshold}
        if task and task.strip():
            kwargs["task"] = task.strip()
        judge = _deepeval_judge_model()
        if judge is not None:
            kwargs["model"] = judge
        try:
            metrics.append(TaskCompletionMetric(**kwargs))
        except Exception:
            pass

    return metrics


def _parse_expected_payload(test_case: LLMTestCase) -> dict[str, Any]:
    raw = getattr(test_case, "expected_output", None) or "{}"
    if isinstance(raw, dict):
        return raw
    try:
        data = json.loads(str(raw))
    except json.JSONDecodeError as exc:
        raise ValueError(f"expected_output must be JSON: {raw}") from exc
    if not isinstance(data, dict) or (
        "gold_case" not in data and "fixture" not in data
    ):
        raise ValueError('expected_output JSON must include "gold_case" path')
    return data
