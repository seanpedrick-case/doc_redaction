"""Generate Pi agent models.json and settings.json at runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEPLOYMENT_LOCAL = "local-docker"
DEPLOYMENT_HF_SPACE = "hf-space"
DEPLOYMENT_AWS_ECS = "aws-ecs"


def orchestrator_is_pi() -> bool:
    """True when ``AGENT_ORCHESTRATOR`` is Pi (default); not LangGraph / AgentCore."""
    value = (os.environ.get("AGENT_ORCHESTRATOR") or "pi").strip().lower()
    if value == "harness":
        value = "agentcore-harness"
    return value == "pi"


def resolve_agent_dir() -> Path:
    """Directory for Pi ``models.json`` / ``settings.json`` (must be writable at runtime)."""
    explicit = (os.environ.get("AGENT_CODING_AGENT_DIR") or "").strip()
    if explicit:
        return Path(explicit)
    profile = (
        os.environ.get("AGENT_DEPLOYMENT_PROFILE", DEPLOYMENT_LOCAL).strip().lower()
    )
    # HF Space and ECS often use a read-only root FS; only mounted paths (or /tmp) are writable.
    if profile in (DEPLOYMENT_HF_SPACE, DEPLOYMENT_AWS_ECS):
        return Path("/tmp/agent-coding")
    return Path.home() / ".pi" / "agent"


# Back-compat alias; prefer resolve_agent_dir() when env may change after import.
AGENT_DIR = resolve_agent_dir()
TEMPLATE_DIR = Path(__file__).resolve().parent / "agent"
SETTINGS_TEMPLATE = TEMPLATE_DIR / "settings.json"

DEPLOYMENT_PROFILE = (
    os.environ.get("AGENT_DEPLOYMENT_PROFILE", DEPLOYMENT_LOCAL).strip().lower()
)


def pi_max_retries() -> int:
    """Max retries for Pi auto-retry and Gradio quota backoff (env: AGENT_MAX_RETRIES, default 5)."""
    raw = (
        os.environ.get("AGENT_QUOTA_RETRY_ATTEMPTS")
        or os.environ.get("AGENT_MAX_RETRIES")
        or "5"
    ).strip()
    return int(raw)


def _apply_retry_settings(
    settings: dict[str, Any],
    *,
    provider: str,
) -> None:
    """Write Pi ``settings.json`` retry block (cloud providers use longer delays)."""
    max_retries = pi_max_retries()
    use_long_delays = (
        provider == PROVIDER_GEMINI
        or provider == PROVIDER_BEDROCK
        or provider == PROVIDER_HF
        or is_hf_space_profile()
        or is_aws_ecs_profile()
    )
    base_delay_ms = 2000
    max_delay_ms = 60000
    if use_long_delays:
        default_base_ms = int(os.environ.get("AGENT_QUOTA_RETRY_DELAY_S", "60")) * 1000
        default_max_ms = int(default_base_ms * 1.5)
        if provider == PROVIDER_BEDROCK or (
            is_aws_ecs_profile() and not is_hf_space_profile()
        ):
            prefix = "AGENT_BEDROCK"
        else:
            prefix = "AGENT_GEMINI"
        base_delay_ms = int(
            os.environ.get(f"{prefix}_RETRY_BASE_DELAY_MS")
            or os.environ.get("AGENT_GEMINI_RETRY_BASE_DELAY_MS", str(default_base_ms))
        )
        max_delay_ms = int(
            os.environ.get(f"{prefix}_RETRY_MAX_DELAY_MS")
            or os.environ.get("AGENT_GEMINI_RETRY_MAX_DELAY_MS", str(default_max_ms))
        )
    settings["retry"] = {
        "enabled": True,
        "maxRetries": max_retries,
        "baseDelayMs": base_delay_ms,
        "provider": {
            "timeoutMs": 3600000,
            "maxRetries": max_retries,
            "maxRetryDelayMs": max_delay_ms,
        },
    }


PROVIDER_LLAMA = "llama-cpp"
PROVIDER_GEMINI = "google-gemini"
PROVIDER_BEDROCK = "amazon-bedrock"
PROVIDER_HF = "huggingface"

PROVIDER_LABELS: dict[str, str] = {
    PROVIDER_LLAMA: "Local (llama-cpp)",
    PROVIDER_GEMINI: "Gemini",
    PROVIDER_BEDROCK: "AWS Bedrock",
    PROVIDER_HF: "Hugging Face",
}

# Pi RPC ``get_state`` provider ids (e.g. ``google``) → canonical config ids.
_PI_RPC_PROVIDER_ALIASES: dict[str, str] = {
    "google": PROVIDER_GEMINI,
    "gemini": PROVIDER_GEMINI,
    "bedrock": PROVIDER_BEDROCK,
    "llama": PROVIDER_LLAMA,
    "hf": PROVIDER_HF,
}


def is_hf_space_profile() -> bool:
    profile = (
        os.environ.get("AGENT_DEPLOYMENT_PROFILE", DEPLOYMENT_LOCAL).strip().lower()
    )
    return profile == DEPLOYMENT_HF_SPACE


def is_aws_ecs_profile() -> bool:
    profile = (
        os.environ.get("AGENT_DEPLOYMENT_PROFILE", DEPLOYMENT_LOCAL).strip().lower()
    )
    return profile == DEPLOYMENT_AWS_ECS


def uses_split_redaction_backend() -> bool:
    """
    True when Pi and doc_redaction run in separate containers (no shared output disk).

    HF Space and AWS ECS use Gradio HTTP download; local-docker typically shares a host
    volume. Override with ``AGENT_REDACTION_SPLIT_BACKEND=true|false``.
    """
    explicit = (os.environ.get("AGENT_REDACTION_SPLIT_BACKEND") or "").strip().lower()
    if explicit in {"1", "true", "yes", "on"}:
        return True
    if explicit in {"0", "false", "no", "off"}:
        return False
    return is_hf_space_profile() or is_aws_ecs_profile()


def resolve_llama_base_url() -> str:
    """
    OpenAI-compatible base URL for Pi's ``llama-cpp`` provider (includes ``/v1``).

    Reads ``AGENT_LLAMA_BASE_URL``; also accepts legacy aliases
    ``AGENT_LLAMA_MODE_BASE_URL`` and ``AGENT_LLAMA_MODE__BASE_URL``.
    """
    for key in (
        "AGENT_LLAMA_BASE_URL",
        "AGENT_LLAMA_MODE_BASE_URL",
    ):
        raw = (os.environ.get(key) or "").strip().rstrip("/")
        if raw:
            return raw if raw.endswith("/v1") else f"{raw}/v1"
    return "http://llama-inference:8080/v1"


LLAMA_BASE_URL = resolve_llama_base_url()
LLAMA_MODEL_ID = os.environ.get("AGENT_LLAMA_MODEL_ID", "unsloth/Qwen3.6-27B-MTP-GGUF")
LLAMA_CONTEXT = int(os.environ.get("AGENT_LLAMA_CONTEXT_WINDOW", "114688"))
LLAMA_MAX_TOKENS = int(os.environ.get("AGENT_LLAMA_MAX_TOKENS", "32768"))


def resolve_hf_base_url() -> str:
    """OpenAI-compatible base URL for the Hugging Face inference router (includes /v1).

    Reads ``AGENT_HF_BASE_URL`` at call time so per-run overrides apply.
    """
    raw = (os.environ.get("AGENT_HF_BASE_URL") or "").strip().rstrip("/")
    if raw:
        return raw if raw.endswith("/v1") else f"{raw}/v1"
    return "https://router.huggingface.co/v1"


HF_MODEL_ID = os.environ.get("AGENT_HF_MODEL_ID", "meta-models/Muse-Glimmer-1.5-30B")
HF_CONTEXT = int(os.environ.get("AGENT_HF_CONTEXT_WINDOW", "262144"))
HF_MAX_TOKENS = int(os.environ.get("AGENT_HF_MAX_TOKENS", "32768"))


def hf_model_id() -> str:
    """Active HF router model id (runtime ``AGENT_HF_MODEL_ID`` or startup default)."""
    return (os.environ.get("AGENT_HF_MODEL_ID") or HF_MODEL_ID).strip() or HF_MODEL_ID


GEMINI_MODELS: tuple[tuple[str, str, int, bool], ...] = (
    ("gemini-flash-lite-latest", "Gemini Flash Lite", 1048576, False),
    ("gemini-flash-latest", "Gemini Flash", 1048576, True),
    ("gemini-pro-latest", "Gemini Pro", 1048576, True),
    ("gemini-helium", "Gemini Helium", 1048576, True),
    ("gemini-hydrogen", "Gemini Hydrogen", 1048576, True),
)

# Bedrock model catalog for the agentic orchestrator. Model ids mirror the AWS
# list in tools/config.py (amazon_models); nemotron/devstral are kept as
# agentic-only extras. Context windows and reasoning flags are defaults tuned
# per model family — adjust if your deployment differs.
BEDROCK_MODELS: tuple[tuple[str, str, int, bool], ...] = (
    (
        "anthropic.claude-3-haiku-20240307-v1:0",
        "Anthropic Claude 3 Haiku (Bedrock)",
        200000,
        False,
    ),
    (
        "anthropic.claude-3-7-sonnet-20250219-v1:0",
        "Anthropic Claude 3.7 Sonnet (Bedrock)",
        200000,
        True,
    ),
    (
        "anthropic.claude-sonnet-4-5-20250929-v1:0",
        "Anthropic Claude Sonnet 4.5 (Bedrock)",
        200000,
        True,
    ),
    (
        "anthropic.claude-sonnet-4-6",
        "Anthropic Claude Sonnet 4.6 (Bedrock)",
        1000000,
        True,
    ),
    (
        "anthropic.claude-sonnet-5",
        "Anthropic Claude Sonnet 5 (Bedrock)",
        1000000,
        True,
    ),
    (
        "anthropic.claude-haiku-5-5",
        "Anthropic Claude Haiku 5.5 (Bedrock)",
        200000,
        True,
    ),
    (
        "anthropic.claude-sonnet-5-5",
        "Anthropic Claude Sonnet 5.5 (Bedrock)",
        1000000,
        True,
    ),
    (
        "anthropic.claude-opus-5-5",
        "Anthropic Claude Opus 5.5 (Bedrock)",
        1000000,
        True,
    ),
    ("amazon.nova-micro-v1:0", "Amazon Nova Micro (Bedrock)", 128000, False),
    ("amazon.nova-lite-v1:0", "Amazon Nova Lite (Bedrock)", 300000, False),
    ("amazon.nova-pro-v1:0", "Amazon Nova Pro (Bedrock)", 300000, False),
    ("deepseek.v3-v1:0", "DeepSeek V3 (Bedrock)", 128000, False),
    ("openai.GPT-OSS 20B-1:0", "OpenAI GPT-OSS 20B (Bedrock)", 128000, True),
    ("openai.gpt-oss-120b-1:0", "OpenAI GPT-OSS 120B (Bedrock)", 128000, True),
    ("google.gemma-3-12b-it", "Google Gemma 3 12B IT (Bedrock)", 128000, False),
    ("google.gemma-3-27b-it", "Google Gemma 3 27B IT (Bedrock)", 128000, False),
    (
        "mistral.ministral-3-14b-instruct",
        "Mistral Ministral 3 14B Instruct (Bedrock)",
        256000,
        False,
    ),
    # Agentic-only extras (not in the main app's AWS list):
    (
        "nvidia.nemotron-super-3-120b",
        "NVIDIA Nemotron Super 3 120B (Bedrock)",
        262000,
        False,
    ),
    ("mistral.devstral-2-123b", "Mistral Devstral 2 123B (Bedrock)", 256000, False),
)

PROVIDER_MODELS: dict[str, list[str]] = {
    PROVIDER_LLAMA: [LLAMA_MODEL_ID],
    PROVIDER_GEMINI: [model_id for model_id, _, _, _ in GEMINI_MODELS],
    PROVIDER_BEDROCK: [model_id for model_id, _, _, _ in BEDROCK_MODELS],
    PROVIDER_HF: [HF_MODEL_ID],
}

DEFAULT_MODEL_BY_PROVIDER: dict[str, str] = {
    PROVIDER_LLAMA: LLAMA_MODEL_ID,
    PROVIDER_GEMINI: GEMINI_MODELS[0][0],  # Gemini Flash Lite
    PROVIDER_BEDROCK: "anthropic.claude-sonnet-4-6",
    PROVIDER_HF: HF_MODEL_ID,
}


def get_default_provider() -> str:
    """Current default Pi provider (reads ``AGENT_DEFAULT_PROVIDER`` from env each call)."""
    raw = (os.environ.get("AGENT_DEFAULT_PROVIDER") or "").strip()
    if raw in PROVIDER_MODELS:
        return raw
    if is_hf_space_profile():
        return PROVIDER_GEMINI
    if is_aws_ecs_profile():
        return PROVIDER_BEDROCK
    return PROVIDER_LLAMA


DEFAULT_PROVIDER = get_default_provider()


def _catalog_contains_model(model_id: str, provider: str) -> bool:
    """True when *model_id* is listed for a non-llama *provider*."""
    return model_id in PROVIDER_MODELS.get(provider, ())


_env_default_model = (os.environ.get("AGENT_DEFAULT_MODEL") or "").strip()
if _env_default_model and (
    DEFAULT_PROVIDER == PROVIDER_LLAMA
    or DEFAULT_PROVIDER == PROVIDER_HF
    or _catalog_contains_model(_env_default_model, DEFAULT_PROVIDER)
):
    DEFAULT_MODEL = _env_default_model
else:
    DEFAULT_MODEL = DEFAULT_MODEL_BY_PROVIDER.get(DEFAULT_PROVIDER, LLAMA_MODEL_ID)


def llama_model_id() -> str:
    """Active llama-cpp model id (runtime ``AGENT_LLAMA_MODEL_ID`` or startup default)."""
    return (
        os.environ.get("AGENT_LLAMA_MODEL_ID") or LLAMA_MODEL_ID
    ).strip() or LLAMA_MODEL_ID


def resolved_default_model(provider: str, *, override: str | None = None) -> str:
    """
    Pick the default model id for a provider.

    Order: explicit override → ``AGENT_DEFAULT_MODEL`` when valid for *provider* →
    built-in per-provider default (llama uses ``AGENT_LLAMA_MODEL_ID``).
    """
    if override and override.strip():
        return override.strip()
    normalized = normalize_provider(provider)
    env_model = (os.environ.get("AGENT_DEFAULT_MODEL") or "").strip()
    active_provider = normalize_provider(get_default_provider())
    if env_model:
        if normalized == PROVIDER_LLAMA:
            if active_provider == PROVIDER_LLAMA:
                return env_model
        elif normalized == PROVIDER_HF:
            if active_provider == PROVIDER_HF:
                return env_model
        elif _catalog_contains_model(env_model, normalized):
            return env_model
    if normalized == PROVIDER_LLAMA:
        return llama_model_id()
    if normalized == PROVIDER_HF:
        return hf_model_id()
    return DEFAULT_MODEL_BY_PROVIDER.get(normalized, LLAMA_MODEL_ID)


def normalize_backend_model(provider: str, model_id: str | None) -> str:
    """
    Resolve a UI/backend model selection to a concrete model id.

    llama-cpp accepts any non-empty id (llama-swap / custom OpenAI model names).
    huggingface accepts any non-empty id (the router serves many HF repo ids).
    Other providers must match the static catalog.
    """
    normalized = normalize_provider(provider)
    model = (model_id or default_model_for_provider(normalized)).strip()
    if not model:
        return default_model_for_provider(normalized)
    if normalized == PROVIDER_LLAMA or normalized == PROVIDER_HF:
        return model
    if model in models_for_provider(normalized):
        return model
    return default_model_for_provider(normalized)


def _zero_cost() -> dict[str, int]:
    return {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}


def _model_entry(
    model_id: str,
    name: str,
    *,
    context_window: int,
    max_tokens: int,
    reasoning: bool,
    image_input: bool = True,
) -> dict[str, Any]:
    inputs = ["text", "image"] if image_input else ["text"]
    return {
        "id": model_id,
        "name": name,
        "reasoning": reasoning,
        "input": inputs,
        "contextWindow": context_window,
        "maxTokens": max_tokens,
        "cost": _zero_cost(),
    }


def _llama_provider() -> dict[str, Any]:
    model_id = llama_model_id()
    return {
        "baseUrl": LLAMA_BASE_URL,
        "api": "openai-completions",
        "apiKey": "llama-cpp",
        "compat": {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
            "supportsUsageInStreaming": False,
            "maxTokensField": "max_tokens",
        },
        "models": [
            _model_entry(
                model_id,
                f"Local ({model_id})",
                context_window=LLAMA_CONTEXT,
                max_tokens=LLAMA_MAX_TOKENS,
                reasoning=False,
            )
        ],
    }


def _huggingface_provider() -> dict[str, Any]:
    """Hugging Face inference router (https://router.huggingface.co/v1).

    OpenAI-compatible endpoint authenticated with the HF token; Pi resolves
    ``$HF_TOKEN`` from the environment at request time (same interpolation as
    the Gemini provider). ``apply_session_credentials`` / the UI HF-token field
    populate that env var.
    """
    model_id = hf_model_id()
    return {
        "baseUrl": resolve_hf_base_url(),
        "api": "openai-completions",
        "apiKey": "$HF_TOKEN",
        "compat": {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
            "supportsUsageInStreaming": False,
            "maxTokensField": "max_tokens",
        },
        "models": [
            _model_entry(
                model_id,
                f"Hugging Face ({model_id})",
                context_window=HF_CONTEXT,
                max_tokens=HF_MAX_TOKENS,
                reasoning=True,
            )
        ],
    }


def _gemini_provider() -> dict[str, Any]:
    return {
        "baseUrl": "https://generativelanguage.googleapis.com/v1beta",
        "api": "google-generative-ai",
        # Pi 0.84+ resolves env vars only with "$VAR" interpolation; bare names are literals.
        "apiKey": "$GEMINI_API_KEY",
        "models": [
            _model_entry(
                model_id, name, context_window=ctx, max_tokens=8192, reasoning=reasoning
            )
            for model_id, name, ctx, reasoning in GEMINI_MODELS
        ],
    }


def _bedrock_region() -> str:
    return (
        os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or "eu-west-2"
    )


_AWS_CREDENTIAL_ENV_KEYS: tuple[str, ...] = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_ACCESS_KEY",
    "AWS_SECRET_KEY",
)
_AWS_PROFILE_ENV_KEYS: tuple[str, ...] = ("AWS_PROFILE", "AGENT_AWS_PROFILE")


def _env_flag(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _strip_empty_env_vars(names: tuple[str, ...]) -> None:
    for name in names:
        if not (os.environ.get(name) or "").strip():
            os.environ.pop(name, None)


def _mirror_legacy_aws_key_env_vars() -> None:
    if not (os.environ.get("AWS_ACCESS_KEY_ID") or "").strip():
        legacy = (os.environ.get("AWS_ACCESS_KEY") or "").strip()
        if legacy:
            os.environ["AWS_ACCESS_KEY_ID"] = legacy
    if not (os.environ.get("AWS_SECRET_ACCESS_KEY") or "").strip():
        legacy = (os.environ.get("AWS_SECRET_KEY") or "").strip()
        if legacy:
            os.environ["AWS_SECRET_ACCESS_KEY"] = legacy


def _has_explicit_aws_access_keys() -> bool:
    access = (
        os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("AWS_ACCESS_KEY") or ""
    ).strip()
    secret = (
        os.environ.get("AWS_SECRET_ACCESS_KEY")
        or os.environ.get("AWS_SECRET_KEY")
        or ""
    ).strip()
    return bool(access and secret)


def _aws_config_path() -> Path | None:
    explicit = (os.environ.get("AWS_CONFIG_FILE") or "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_file() else None
    home = Path(os.environ.get("HOME", "/home/user"))
    path = home / ".aws" / "config"
    return path if path.is_file() else None


def _discover_aws_profile_from_config() -> str | None:
    """Return an AWS profile name for Pi/Bedrock when only ~/.aws is mounted."""
    explicit = (os.environ.get("AGENT_AWS_PROFILE") or "").strip()
    if not explicit:
        explicit = (os.environ.get("AWS_PROFILE") or "").strip()
    if explicit:
        return explicit

    path = _aws_config_path()
    if not path:
        return None

    current_profile: str | None = None
    sso_profiles: list[str] = []
    all_profiles: list[str] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line == "[default]":
            current_profile = "default"
            all_profiles.append("default")
            continue
        if line.startswith("[profile ") and line.endswith("]"):
            current_profile = line[len("[profile ") : -1].strip()
            if current_profile:
                all_profiles.append(current_profile)
            continue
        if current_profile and line.startswith("sso_session"):
            sso_profiles.append(current_profile)

    if sso_profiles:
        return sso_profiles[0]
    if "default" in all_profiles:
        return "default"
    return all_profiles[0] if all_profiles else None


def _region_from_aws_config(profile: str | None = None) -> str | None:
    """Read ``region =`` from a profile block in ``~/.aws/config``."""
    path = _aws_config_path()
    if not path:
        return None

    target = (profile or _discover_aws_profile_from_config() or "").strip()
    if not target:
        return None

    current_profile: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line == "[default]":
            current_profile = "default"
            continue
        if line.startswith("[profile ") and line.endswith("]"):
            current_profile = line[len("[profile ") : -1].strip()
            continue
        if current_profile != target:
            continue
        if line.startswith("region"):
            _, _, value = line.partition("=")
            region = value.strip()
            if region:
                return region
    return None


def _ensure_aws_region_env() -> None:
    """Ensure AWS SDK env has a non-empty region (profile config, then eu-west-2)."""
    _strip_empty_env_vars(("AWS_REGION", "AWS_DEFAULT_REGION"))
    region = (
        os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or ""
    ).strip()
    if not region:
        profile = (os.environ.get("AWS_PROFILE") or "").strip()
        region = (_region_from_aws_config(profile) or "").strip()
    if not region:
        region = _bedrock_region()
    os.environ["AWS_REGION"] = region
    os.environ["AWS_DEFAULT_REGION"] = region


def _pi_bedrock_auth_visible() -> bool:
    """True when Pi's amazon-bedrock provider would detect configured auth."""
    if (os.environ.get("AWS_PROFILE") or "").strip():
        return True
    if _has_explicit_aws_access_keys():
        return True
    if (os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or "").strip():
        return True
    return False


def _ensure_pi_bedrock_auth_env() -> None:
    """
    Pi checks env vars (not ~/.aws alone) before Bedrock is usable.

    When SSO credentials live in a mounted ``~/.aws`` tree, set ``AWS_PROFILE``
    so Pi passes its auth preflight and the AWS SDK loads the profile.
    """
    if _pi_bedrock_auth_visible():
        return
    profile = _discover_aws_profile_from_config()
    if profile:
        os.environ["AWS_PROFILE"] = profile


def configure_aws_credentials(
    *,
    session_access_key_id: str | None = None,
    session_secret_access_key: str | None = None,
    session_session_token: str | None = None,
) -> None:
    """
    Align Pi Bedrock AWS env with doc_redaction SSO/key priority.

    Mirrors ``tools/file_redaction.py``: when ``RUN_AWS_FUNCTIONS`` is enabled,
    prefer the default credential chain (SSO profile, instance role, etc.) over
    static env keys when ``PRIORITISE_SSO_OVER_AWS_ENV_ACCESS_KEYS`` is true.
    Explicit UI session keys from **Apply backend** always win.
    """
    _strip_empty_env_vars(_AWS_CREDENTIAL_ENV_KEYS)
    _strip_empty_env_vars(_AWS_PROFILE_ENV_KEYS)
    _mirror_legacy_aws_key_env_vars()

    session_explicit = bool(
        session_access_key_id
        and session_access_key_id.strip()
        and session_secret_access_key
        and session_secret_access_key.strip()
    )
    if session_explicit:
        os.environ["AWS_ACCESS_KEY_ID"] = session_access_key_id.strip()
        os.environ["AWS_SECRET_ACCESS_KEY"] = session_secret_access_key.strip()
        if session_session_token and session_session_token.strip():
            os.environ["AWS_SESSION_TOKEN"] = session_session_token.strip()
        else:
            os.environ.pop("AWS_SESSION_TOKEN", None)
        _ensure_aws_region_env()
        return

    run_aws = _env_flag("RUN_AWS_FUNCTIONS")
    prioritise_sso = _env_flag("PRIORITISE_SSO_OVER_AWS_ENV_ACCESS_KEYS", default=True)

    if run_aws and prioritise_sso:
        for key in _AWS_CREDENTIAL_ENV_KEYS:
            os.environ.pop(key, None)
        _ensure_pi_bedrock_auth_env()
    elif run_aws:
        for key in _AWS_CREDENTIAL_ENV_KEYS:
            os.environ.pop(key, None)
        _ensure_pi_bedrock_auth_env()

    # Propagate AGENT_AWS_PROFILE when only that alias is set (e.g. agent.env).
    pi_profile = (os.environ.get("AGENT_AWS_PROFILE") or "").strip()
    if pi_profile and not (os.environ.get("AWS_PROFILE") or "").strip():
        os.environ["AWS_PROFILE"] = pi_profile

    _ensure_aws_region_env()


def _aws_credential_status() -> str:
    if _has_explicit_aws_access_keys():
        return "access keys"
    profile = (os.environ.get("AWS_PROFILE") or "").strip()
    if profile:
        return f"profile {profile}"
    if (os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or "").strip():
        return "Bedrock bearer token"
    if _aws_config_path():
        return "SSO config mounted (profile not set)"
    if _env_flag("RUN_AWS_FUNCTIONS"):
        return "SSO/default chain (missing profile)"
    return "missing"


def _bedrock_provider() -> dict[str, Any]:
    region = _bedrock_region()
    return {
        "baseUrl": f"https://bedrock-runtime.{region}.amazonaws.com",
        "api": "bedrock-converse-stream",
        "models": [
            _model_entry(
                model_id,
                name,
                context_window=ctx,
                max_tokens=8192,
                reasoning=reasoning,
            )
            for model_id, name, ctx, reasoning in BEDROCK_MODELS
        ],
    }


def build_models_config() -> dict[str, Any]:
    if is_hf_space_profile():
        # Spaces default to Gemini but can also select the HF inference router
        # (HF_TOKEN is injected automatically as a Space secret).
        return {
            "providers": {
                PROVIDER_GEMINI: _gemini_provider(),
                PROVIDER_HF: _huggingface_provider(),
            }
        }
    return {
        "providers": {
            PROVIDER_LLAMA: _llama_provider(),
            PROVIDER_GEMINI: _gemini_provider(),
            PROVIDER_BEDROCK: _bedrock_provider(),
            PROVIDER_HF: _huggingface_provider(),
        }
    }


def _load_settings_template() -> dict[str, Any]:
    if SETTINGS_TEMPLATE.is_file():
        return json.loads(SETTINGS_TEMPLATE.read_text(encoding="utf-8"))
    return {
        "defaultThinkingLevel": "off",
        "hideThinkingBlock": True,
        "compaction": {
            "enabled": True,
            "reserveTokens": 32768,
            "keepRecentTokens": 20000,
        },
        "enableSkillCommands": True,
        "sessionDir": "sessions",
    }


def _apply_compaction_settings(settings: dict[str, Any]) -> None:
    """
    Merge Pi session auto-compaction from env into ``settings.json``.

    ``AGENT_COMPACTION_ENABLED`` — when set, overrides the template ``compaction.enabled``
    flag (``true`` / ``false``). When unset, the template default applies (enabled).

    Optional tuning: ``AGENT_COMPACTION_RESERVE_TOKENS``, ``AGENT_COMPACTION_KEEP_RECENT_TOKENS``.
    """
    compaction = dict(
        settings.get("compaction")
        or {
            "enabled": True,
            "reserveTokens": 32768,
            "keepRecentTokens": 20000,
        }
    )
    if os.environ.get("AGENT_COMPACTION_ENABLED") is not None:
        compaction["enabled"] = _env_flag("AGENT_COMPACTION_ENABLED")
    reserve = (os.environ.get("AGENT_COMPACTION_RESERVE_TOKENS") or "").strip()
    if reserve:
        compaction["reserveTokens"] = int(reserve)
    elif LLAMA_CONTEXT < 100_000:
        # Smaller local models (e.g. Gemma 4 31B at 65536): default reserve was 32768.
        compaction["reserveTokens"] = min(16_384, max(8_192, LLAMA_CONTEXT // 4))
    keep = (os.environ.get("AGENT_COMPACTION_KEEP_RECENT_TOKENS") or "").strip()
    if keep:
        compaction["keepRecentTokens"] = int(keep)
    elif LLAMA_CONTEXT < 100_000:
        compaction["keepRecentTokens"] = min(12_288, max(4_096, LLAMA_CONTEXT // 5))
    settings["compaction"] = compaction


def resolve_session_dir() -> str:
    """Pi session JSONL directory (absolute path or relative to ``AGENT_DIR``)."""
    explicit = os.environ.get("AGENT_SESSION_DIR", "").strip()
    if explicit:
        return explicit
    if is_hf_space_profile():
        return "/tmp/agent-sessions"
    return "sessions"


def ensure_session_dir(session_dir: str | None = None) -> Path:
    """Create the Pi session directory and return its resolved absolute path."""
    raw = (session_dir or resolve_session_dir()).strip()
    path = Path(raw)
    if not path.is_absolute():
        path = (resolve_agent_dir() / path).resolve()
    else:
        path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_pi_coding_agent_env() -> None:
    """
    Mirror ``AGENT_*`` paths into Pi CLI env vars.

    The external ``pi`` binary reads ``PI_CODING_AGENT_DIR`` (models/settings) and
    ``PI_CODING_AGENT_SESSION_DIR`` (session JSONL), not our ``AGENT_*`` names.
    HF Space / ECS images write config under ``/tmp``; without this mirror Pi falls
    back to ``~/.pi/agent``, which is often not writable on Spaces.
    """
    agent_dir = str(resolve_agent_dir())
    session_dir = str(ensure_session_dir(resolve_session_dir()))
    os.environ.setdefault("PI_CODING_AGENT_DIR", agent_dir)
    os.environ.setdefault("PI_CODING_AGENT_SESSION_DIR", session_dir)


def build_settings_config(
    *,
    default_provider: str | None = None,
    default_model: str | None = None,
) -> dict[str, Any]:
    provider = default_provider or get_default_provider()
    if provider not in PROVIDER_MODELS:
        provider = PROVIDER_GEMINI if is_hf_space_profile() else PROVIDER_LLAMA
    model = resolved_default_model(provider, override=default_model)

    settings = _load_settings_template()
    settings["defaultProvider"] = provider
    settings["defaultModel"] = model
    _apply_compaction_settings(settings)
    session_path = ensure_session_dir(resolve_session_dir())
    settings["sessionDir"] = session_path.as_posix()
    if (
        is_hf_space_profile()
        or is_aws_ecs_profile()
        or provider in (PROVIDER_GEMINI, PROVIDER_BEDROCK, PROVIDER_HF)
    ):
        _apply_retry_settings(settings, provider=provider)
    if orchestrator_is_pi():
        from pi_workspace_skills import ensure_workspace_skills, workspace_skills_dir

        ensure_workspace_skills()
        settings["skills"] = [workspace_skills_dir().as_posix()]
    return settings


def write_runtime_config(
    *,
    agent_dir: Path | None = None,
    default_provider: str | None = None,
    default_model: str | None = None,
) -> tuple[Path, Path]:
    """Write models.json and settings.json; return their paths."""
    provider = normalize_provider(default_provider or get_default_provider())
    if default_provider:
        os.environ["AGENT_DEFAULT_PROVIDER"] = provider
    if default_model and default_model.strip():
        model = default_model.strip()
        os.environ["AGENT_DEFAULT_MODEL"] = model
        if provider == PROVIDER_LLAMA:
            os.environ["AGENT_LLAMA_MODEL_ID"] = model
        if provider == PROVIDER_HF:
            os.environ["AGENT_HF_MODEL_ID"] = model

    target = Path(agent_dir or resolve_agent_dir())
    target.mkdir(parents=True, exist_ok=True)

    models_path = target / "models.json"
    settings_path = target / "settings.json"

    models_path.write_text(
        json.dumps(build_models_config(), indent=2) + "\n",
        encoding="utf-8",
    )
    settings_path.write_text(
        json.dumps(
            build_settings_config(
                default_provider=default_provider,
                default_model=default_model,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    configure_pi_coding_agent_env()
    return models_path, settings_path


def models_for_provider(provider: str) -> list[str]:
    if provider == PROVIDER_LLAMA:
        return [llama_model_id()]
    if provider == PROVIDER_HF:
        return [hf_model_id()]
    if is_hf_space_profile():
        return list(PROVIDER_MODELS[PROVIDER_GEMINI])
    return list(PROVIDER_MODELS.get(provider, PROVIDER_MODELS[PROVIDER_LLAMA]))


def default_model_for_provider(provider: str) -> str:
    return resolved_default_model(provider)


def normalize_provider(provider: str) -> str:
    label_map = {label.lower(): key for key, label in PROVIDER_LABELS.items()}
    lowered = (provider or "").strip().lower()
    if lowered in PROVIDER_MODELS:
        return lowered
    if lowered in _PI_RPC_PROVIDER_ALIASES:
        return _PI_RPC_PROVIDER_ALIASES[lowered]
    if lowered in label_map:
        return label_map[lowered]
    return PROVIDER_GEMINI if is_hf_space_profile() else PROVIDER_LLAMA


def active_model_from_pi_state(state: dict[str, Any]) -> tuple[str, str]:
    """Return ``(normalized_provider, model_id)`` from a Pi RPC ``get_state`` payload."""
    if not isinstance(state, dict):
        return "", ""
    model = state.get("model") or {}
    if not isinstance(model, dict):
        model = {}
    provider_raw = str(model.get("provider") or state.get("provider") or "").strip()
    model_id = str(model.get("id") or model.get("name") or "").strip()
    return normalize_provider(provider_raw), model_id


def pi_model_fallback_notice(
    *,
    intended_provider: str,
    intended_model: str,
    active_provider: str,
    active_model: str,
) -> str | None:
    """
    User-facing warning when Pi runs a different provider/model than configured.

    Returns ``None`` when the active model matches the intended configuration.
    """
    intended_p = normalize_provider(intended_provider)
    intended_m = (intended_model or "").strip()
    active_p = normalize_provider(active_provider)
    active_m = (active_model or "").strip()
    if not active_m:
        return None
    if intended_p == active_p and intended_m.casefold() == active_m.casefold():
        return None
    intended_label = (
        f"{PROVIDER_LABELS.get(intended_p, intended_p)} / `{intended_m or '—'}`"
    )
    active_label = f"{PROVIDER_LABELS.get(active_p, active_p)} / `{active_m}`"
    llama_hint = ""
    if intended_p == PROVIDER_LLAMA:
        llama_hint = (
            f" Check your llama.cpp model id (`GET {LLAMA_BASE_URL.rstrip('/')}/models`) "
            f"and align `AGENT_DEFAULT_MODEL` / `AGENT_LLAMA_MODEL_ID` in "
            f"`config/agent.env`."
        )
    cloud_hint = ""
    if active_p == PROVIDER_GEMINI and intended_p == PROVIDER_LLAMA:
        cloud_hint = (
            " A Gemini API key in the container environment can trigger this fallback."
        )
    return (
        f"The configured orchestration model {intended_label} was not found or could "
        f"not be selected. Pi is using **{active_label}** instead.{llama_hint}"
        f"{cloud_hint} Click **Apply backend** with the correct model, or recreate "
        f"the agent compose service after updating `config/agent.env`."
    )


def pi_model_fallback_notice_from_state(
    state: dict[str, Any],
    intended_provider: str,
    intended_model: str,
) -> str | None:
    """Build a fallback notice from Pi RPC state and the configured provider/model."""
    active_p, active_m = active_model_from_pi_state(state)
    return pi_model_fallback_notice(
        intended_provider=intended_provider,
        intended_model=intended_model,
        active_provider=active_p,
        active_model=active_m,
    )


def apply_session_credentials(
    *,
    gemini_api_key: str | None = None,
    hf_token: str | None = None,
    aws_region: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_session_token: str | None = None,
) -> None:
    """Apply session-only credential overrides to os.environ."""
    if gemini_api_key and gemini_api_key.strip():
        os.environ["GEMINI_API_KEY"] = gemini_api_key.strip()
    if hf_token and hf_token.strip():
        token = hf_token.strip()
        os.environ["HF_TOKEN"] = token
        os.environ["DOC_REDACTION_HF_TOKEN"] = token
    if aws_region and aws_region.strip():
        os.environ["AWS_REGION"] = aws_region.strip()
        os.environ["AWS_DEFAULT_REGION"] = aws_region.strip()
    configure_aws_credentials(
        session_access_key_id=aws_access_key_id,
        session_secret_access_key=aws_secret_access_key,
        session_session_token=aws_session_token,
    )


def mirror_hf_token_from_env() -> None:
    """Mirror DOC_REDACTION_HF_TOKEN or Space secret HF_TOKEN for Pi subprocess."""
    if os.environ.get("HF_TOKEN"):
        return
    doc_token = os.environ.get("DOC_REDACTION_HF_TOKEN", "").strip()
    if doc_token:
        os.environ["HF_TOKEN"] = doc_token


def _hf_token_status() -> str:
    if os.environ.get("HF_TOKEN"):
        source = (
            "UI session" if os.environ.get("_HF_TOKEN_FROM_UI") else "env/Space secret"
        )
        return f"set ({source})"
    return "missing"


def credential_status_markdown(*, provider: str | None = None) -> str:
    """
    Credential summary for the active Pi provider.

    ``llama-cpp`` uses the local OpenAI-compatible endpoint only (no Gemini/AWS keys).
    Gemini and Bedrock lines appear only when that provider is selected.
    """
    active = normalize_provider(provider or get_default_provider())
    orchestrator = (os.environ.get("AGENT_ORCHESTRATOR") or "pi").strip().lower()
    if orchestrator in {"agentcore", "agentcore-harness"}:
        try:
            from redaction_prompt import doc_redaction_gradio_url

            backend = doc_redaction_gradio_url()
        except ImportError:
            backend = (os.environ.get("DOC_REDACTION_GRADIO_URL") or "—").strip()
        region = _bedrock_region()
        return (
            f"**Credentials:** AWS `{_aws_credential_status()}` · region `{region}` "
            f"(AgentCore orchestration)  \n"
            f"**Redaction tools call:** `{backend}` (sent to runtime each invoke)"
        )
    if active == PROVIDER_HF:
        return (
            f"**Credentials:** HF token `{_hf_token_status()}` · "
            f"router `{resolve_hf_base_url()}`"
        )
    if is_hf_space_profile():
        gemini = (
            "set"
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            else "missing"
        )
        return (
            f"**Credentials:** Gemini `{gemini}` · "
            f"HF token (redaction backend) `{_hf_token_status()}`"
        )
    if active == PROVIDER_LLAMA:
        return (
            f"**Credentials:** local llama-cpp at `{LLAMA_BASE_URL}` "
            f"(no API key; AWS/Gemini not used for agentic orchestration)"
        )
    if active == PROVIDER_GEMINI:
        gemini = (
            "set"
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            else "missing"
        )
        return f"**Credentials:** Gemini `{gemini}`"
    region = _bedrock_region()
    return f"**Credentials:** AWS `{_aws_credential_status()}` · region `{region}`"


def provider_choices() -> list[str]:
    if is_hf_space_profile():
        return [PROVIDER_GEMINI, PROVIDER_HF]
    return list(PROVIDER_LABELS.keys())


def gemini_api_key_configured() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def provider_label(provider: str) -> str:
    return PROVIDER_LABELS.get(provider, provider)


if __name__ == "__main__":
    configure_aws_credentials()
    models_path, settings_path = write_runtime_config()
    print(f"Wrote {models_path}")
    print(f"Wrote {settings_path}")
