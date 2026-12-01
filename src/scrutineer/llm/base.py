"""Provider-independent LLM interface.

Messages are neutral dataclasses. An assistant message may carry ``raw``: the provider-native content blocks
exactly as returned (e.g. Anthropic thinking blocks), which the adapter replays unchanged on the next request.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class Pricing(BaseModel):
    """USD per million tokens. Estimates for comparison; the provider console is the billing truth."""

    model_config = ConfigDict(extra="forbid")

    input: float = 0.0
    output: float = 0.0  # also applies to thinking tokens, which providers return inside output_tokens
    cache_read: float = 0.0
    cache_write: float = 0.0


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    provider: Literal["anthropic", "openai_compat"]
    model_id: str
    temperature: float | None = 0.0
    send_temperature: bool = False  # Anthropic rejects temperature on current models, so off by default
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None  # Anthropic only
    strict_tools: bool = True  # Anthropic strict tool schemas for submit_answer
    max_tokens: int = 16000
    timeout_s: float = 600.0
    max_retries: int = 3
    base_url: str | None = None  # openai_compat
    pricing: Pricing = Pricing()
    pricing_verified: bool = False  # dollars are only as good as these prices; tokens are the primary metric


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema
    strict: bool = False


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens

    def cost_usd(self, p: Pricing) -> float:
        return (
            self.input_tokens * p.input
            + self.output_tokens * p.output
            + self.cache_read_tokens * p.cache_read
            + self.cache_write_tokens * p.cache_write
        ) / 1e6


@dataclass
class UserMessage:
    content: str
    role: Literal["user"] = "user"


@dataclass
class AssistantMessage:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None  # provider-native blocks, replayed verbatim
    role: Literal["assistant"] = "assistant"


@dataclass
class ToolResult:
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False
    role: Literal["tool"] = "tool"


Message = UserMessage | AssistantMessage | ToolResult


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    stop_reason: str
    model: str  # model that actually answered
    latency_s: float
    raw: Any = None
    request_id: str | None = None
    raw_json: Any = None  # serialisable copy of the content blocks for traces
    params: dict[str, Any] = field(default_factory=dict)  # request parameters actually sent


class LLMError(RuntimeError):
    pass


class LLM(ABC):
    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    @abstractmethod
    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse: ...


def build_llm(config: ModelConfig) -> LLM:
    if config.provider == "anthropic":
        from .anthropic import AnthropicLLM

        return AnthropicLLM(config)
    raise NotImplementedError(f"provider {config.provider!r} is not implemented yet (phase 2)")
