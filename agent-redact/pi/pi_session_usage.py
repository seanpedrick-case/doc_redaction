"""Summarize Pi agent LLM token usage for usage-log CSV rows."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from pi_rpc_client import PiRpcClient, PiRpcError  # noqa: E402

try:
    from agent_runtime import AgentRuntime
except ImportError:
    AgentRuntime = PiRpcClient  # type: ignore[misc,assignment]


@dataclass(frozen=True)
class TokenUsageTotals:
    """Pi session usage (see Pi session-format ``Usage``)."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    @property
    def llm_input_tokens(self) -> int:
        """Input-side tokens for the main-app usage log (input + cache)."""
        return self.input + self.cache_read + self.cache_write

    @property
    def llm_output_tokens(self) -> int:
        return self.output


def _int_field(raw: Any) -> int:
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        return 0


def totals_from_usage_dict(usage: dict[str, Any] | None) -> TokenUsageTotals:
    if not usage:
        return TokenUsageTotals()
    return TokenUsageTotals(
        input=_int_field(usage.get("input")),
        output=_int_field(usage.get("output")),
        cache_read=_int_field(usage.get("cacheRead")),
        cache_write=_int_field(usage.get("cacheWrite")),
    )


def totals_from_stats_payload(data: dict[str, Any] | None) -> TokenUsageTotals:
    if not data:
        return TokenUsageTotals()
    tokens = data.get("tokens")
    if isinstance(tokens, dict):
        return totals_from_usage_dict(tokens)
    return TokenUsageTotals()


def subtract_usage(
    after: TokenUsageTotals, before: TokenUsageTotals
) -> TokenUsageTotals:
    return TokenUsageTotals(
        input=max(0, after.input - before.input),
        output=max(0, after.output - before.output),
        cache_read=max(0, after.cache_read - before.cache_read),
        cache_write=max(0, after.cache_write - before.cache_write),
    )


def add_usage(left: TokenUsageTotals, right: TokenUsageTotals) -> TokenUsageTotals:
    return TokenUsageTotals(
        input=left.input + right.input,
        output=left.output + right.output,
        cache_read=left.cache_read + right.cache_read,
        cache_write=left.cache_write + right.cache_write,
    )


def sum_usage_from_messages(
    messages: list[dict[str, Any]],
    *,
    since_last_user: bool = False,
) -> TokenUsageTotals:
    """Sum ``usage`` on assistant messages (optional: only after the last user turn)."""
    last_user = -1
    if since_last_user:
        for index, message in enumerate(messages):
            if message.get("role") == "user":
                last_user = index
        messages = messages[last_user + 1 :] if last_user >= 0 else messages

    total = TokenUsageTotals()
    for message in messages:
        if message.get("role") != "assistant":
            continue
        usage = message.get("usage")
        if isinstance(usage, dict):
            total = add_usage(total, totals_from_usage_dict(usage))
    return total


def sum_usage_from_jsonl(path: Path) -> TokenUsageTotals:
    """Parse a Pi session JSONL file and sum assistant ``usage`` blocks."""
    total = TokenUsageTotals()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return total
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if entry.get("type") != "message":
            continue
        message = entry.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        usage = message.get("usage")
        if isinstance(usage, dict):
            total = add_usage(total, totals_from_usage_dict(usage))
    return total


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def _message_text(message: dict[str, Any]) -> str:
    """Flatten a Pi message's content blocks into one string for token counting."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            parts.append(str(block.get("text") or ""))
        elif block_type == "thinking":
            parts.append(str(block.get("thinking") or ""))
        elif block_type == "toolCall":
            parts.append(
                json.dumps(
                    {
                        "tool": block.get("toolName"),
                        "arguments": block.get("arguments"),
                    },
                    ensure_ascii=False,
                    default=str,
                )
            )
        elif block_type == "image":
            parts.append("<image>")
        else:
            parts.append(json.dumps(block, ensure_ascii=False, default=str))
    return "\n".join(part for part in parts if part)


def _llama_cpp_token_counter() -> Callable[[str], int] | None:
    """
    Exact tokenizer via the llama.cpp server ``POST /tokenize`` endpoint.

    Uses ``AGENT_LLAMA_BASE_URL`` (e.g. ``http://localhost:8006/v1``); returns None
    when unset or unreachable so callers can fall back to a char-based estimate.
    """
    base = (os.environ.get("AGENT_LLAMA_BASE_URL") or "").strip()
    if not base:
        return None
    base = base.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    url = f"{base}/tokenize"

    def count(text: str) -> int:
        request = urllib.request.Request(
            url,
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        tokens = payload.get("tokens")
        if isinstance(tokens, list):
            return len(tokens)
        raise ValueError("tokenize response missing tokens list")

    return count


def _char_token_counter() -> Callable[[str], int]:
    """Fallback estimate: characters / PI_SESSION_CHARS_PER_TOKEN (default 4)."""
    try:
        chars_per_token = max(
            1.0, float(os.environ.get("PI_SESSION_CHARS_PER_TOKEN") or 4)
        )
    except ValueError:
        chars_per_token = 4.0

    def count(text: str) -> int:
        return max(1, round(len(text) / chars_per_token)) if text else 0

    return count


def _default_token_counter() -> Callable[[str], int]:
    counter = _llama_cpp_token_counter()
    if counter is not None:
        try:
            counter("tokenizer probe")
            return counter
        except Exception:
            pass
    return _char_token_counter()


def estimate_usage_from_jsonl(
    path: Path,
    count_tokens: Callable[[str], int] | None = None,
) -> TokenUsageTotals:
    """
    Estimate token usage from a Pi session JSONL when ``usage`` blocks are zero
    (llama.cpp backend does not report usage).

    Each LLM call re-sends the full history, so input for an assistant message is
    approximated by the cumulative tokens of all preceding messages; a
    ``compaction`` entry resets the base to its summary. Output is the summed
    tokens of assistant message content.
    """
    if count_tokens is None:
        count_tokens = _default_token_counter()
    total = TokenUsageTotals()
    context_tokens = 0
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return total
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        entry_type = entry.get("type")
        if entry_type == "compaction":
            summary = entry.get("summary")
            context_tokens = (
                count_tokens(str(summary)) if isinstance(summary, str) else 0
            )
            continue
        if entry_type != "message":
            continue
        message = entry.get("message")
        if not isinstance(message, dict):
            continue
        message_tokens = count_tokens(_message_text(message))
        if message.get("role") == "assistant":
            total = add_usage(
                total,
                TokenUsageTotals(input=context_tokens, output=message_tokens),
            )
        context_tokens += message_tokens
    return total


def last_assistant_text_from_messages(messages: list[dict[str, Any]]) -> str:
    """Text content of the last assistant message (for post-run eval judge input)."""
    for message in reversed(messages or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            text = _message_text(message)
            if text:
                return text
    return ""


def usage_from_jsonl(path: Path) -> TokenUsageTotals:
    """
    Session totals from a Pi JSONL file: real ``usage`` blocks when present,
    otherwise a content-based estimate (``PI_SESSION_ESTIMATE_TOKENS``, default on).
    """
    totals = sum_usage_from_jsonl(path)
    if totals.input or totals.output or totals.cache_read or totals.cache_write:
        return totals
    if not _env_flag("PI_SESSION_ESTIMATE_TOKENS", True):
        return totals
    return estimate_usage_from_jsonl(path)


def resolve_session_token_usage(client: AgentRuntime | None) -> TokenUsageTotals:
    """
    Best-effort session usage from Pi RPC ``get_session_stats``, live messages, or JSONL.
    """
    if client is None or not client.running:
        return TokenUsageTotals()

    try:
        stats = client.get_session_stats()
        totals = totals_from_stats_payload(stats)
        if totals.input or totals.output or totals.cache_read or totals.cache_write:
            return totals
    except PiRpcError:
        pass

    try:
        messages = client.get_messages()
        totals = sum_usage_from_messages(messages)
        if totals.input or totals.output or totals.cache_read or totals.cache_write:
            return totals
    except PiRpcError:
        pass

    from session_logs import pi_session_file_from_client

    session_file = pi_session_file_from_client(client)
    if session_file is not None:
        return usage_from_jsonl(session_file)
    return TokenUsageTotals()


def usage_for_completed_turn(
    client: AgentRuntime | None,
    baseline: TokenUsageTotals | None,
) -> TokenUsageTotals:
    """
    Tokens consumed by the prompt that just finished.

    Prefers delta from *baseline* (captured before ``prompt_events``). Falls back to
    summing assistant ``usage`` since the last user message, then whole-session totals.
    """
    if client is None or not client.running:
        return TokenUsageTotals()

    current = resolve_session_token_usage(client)
    if baseline is not None:
        delta = subtract_usage(current, baseline)
        if delta.input or delta.output or delta.cache_read or delta.cache_write:
            return delta

    try:
        turn = sum_usage_from_messages(client.get_messages(), since_last_user=True)
        if turn.input or turn.output or turn.cache_read or turn.cache_write:
            return turn
    except PiRpcError:
        pass

    return current
