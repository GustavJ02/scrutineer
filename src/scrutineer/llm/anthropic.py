"""Anthropic Messages API adapter.

Notes (checked against the current API docs):
  * sampling parameters are rejected on current models, so ``temperature`` is only sent when
    ``send_temperature`` is true; every response records ``temperature_sent``;
  * thinking cannot be disabled; ``effort`` is pinned in the config and thinking tokens arrive inside
    ``usage.output_tokens``;
  * forced ``tool_choice`` is rejected, so the final answer is requested via the prompt;
  * assistant content (including thinking blocks) is replayed unchanged;
  * server-side refusal fallbacks are NOT enabled (they would silently change the answering model);
    ``stop_reason == "refusal"`` and the answering model are recorded instead.
"""

from __future__ import annotations

import time
from typing import Any

import anthropic

from .base import (
    LLM,
    AssistantMessage,
    LLMError,
    LLMResponse,
    Message,
    ModelConfig,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
    UserMessage,
)


def _dump(block: Any) -> Any:
    return block.model_dump(mode="json") if hasattr(block, "model_dump") else block


def to_api_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal pending
        if pending:
            out.append({"role": "user", "content": pending})
            pending = []

    for m in messages:
        if isinstance(m, ToolResult):
            block: dict[str, Any] = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
            if m.is_error:
                block["is_error"] = True
            pending.append(block)
            continue
        if isinstance(m, UserMessage) and pending:  # text right after tool results joins that same user turn
            pending.append({"type": "text", "text": m.content})
            flush()
            continue
        flush()
        if isinstance(m, UserMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AssistantMessage):
            if m.raw is not None:
                out.append({"role": "assistant", "content": m.raw})
            else:
                blocks: list[dict[str, Any]] = [{"type": "text", "text": m.text}] if m.text else []
                blocks += [{"type": "tool_use", "id": t.id, "name": t.name, "input": t.arguments} for t in m.tool_calls]
                out.append({"role": "assistant", "content": blocks})
    flush()
    return out


def to_api_tools(tools: list[ToolSpec], strict_tools: bool) -> list[dict[str, Any]]:
    out = []
    for t in tools:
        d: dict[str, Any] = {"name": t.name, "description": t.description, "input_schema": t.parameters}
        if t.strict and strict_tools:
            d["strict"] = True
        out.append(d)
    return out


class AnthropicLLM(LLM):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        # The API key is read from ANTHROPIC_API_KEY by the SDK.
        self.client = anthropic.Anthropic(max_retries=config.max_retries, timeout=config.timeout_s)

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        c = self.config
        params: dict[str, Any] = {"model": c.model_id, "max_tokens": c.max_tokens}
        if c.effort:
            params["output_config"] = {"effort": c.effort}
        temperature_sent = c.send_temperature and c.temperature is not None
        if temperature_sent:
            # The current SDK has no `temperature` keyword; extra_body lets us probe the raw API behaviour.
            params["extra_body"] = {"temperature": c.temperature}
        if c.thinking_display:
            params.setdefault("extra_body", {})["thinking"] = {"type": "adaptive", "display": c.thinking_display}
        api_tools = to_api_tools(tools, c.strict_tools)
        if api_tools:
            params["tools"] = api_tools
        t0 = time.perf_counter()
        try:
            resp = self.client.messages.create(system=system, messages=to_api_messages(messages), **params)  # type: ignore[arg-type]
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"Anthropic connection error: {e}") from e
        latency = time.perf_counter() - t0
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        u = resp.usage
        usage = Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            usage=usage,
            stop_reason=str(resp.stop_reason),
            model=resp.model,
            latency_s=latency,
            raw=list(resp.content),
            request_id=getattr(resp, "_request_id", None),
            raw_json=[_dump(b) for b in resp.content],
            params={**{k: v for k, v in params.items() if k != "tools"}, "temperature_sent": temperature_sent,
                    "tools": [t["name"] for t in api_tools]},
        )
