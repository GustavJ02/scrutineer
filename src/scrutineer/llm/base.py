"""Provider-independent LLM interface.

Messages are neutral dataclasses. An assistant message may carry ``raw``: the provider-native content blocks
exactly as returned (e.g. Anthropic thinking blocks), which the adapter replays unchanged on the next request.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator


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
    # Anthropic only: whether the API returns the thinking text. By default the thinking blocks come back with empty text (only a
    # signature), so the reasoning is not in the trace; "summarized" returns a summary. Display only: tokens and answers are unchanged.
    thinking_display: Literal["summarized", "omitted"] | None = None
    strict_tools: bool = True  # Anthropic strict tool schemas for submit_answer
    max_tokens: int = 16000
    timeout_s: float = 600.0
    max_retries: int = 3
    # --- openai_compat (local open-weight models behind vLLM, llama.cpp or Ollama) -------------------------------------
    # Local models use the sampling the model's authors recommend (``sampling``), not temperature 0, so repeats differ;
    # ``temperature`` / ``send_temperature`` above are Anthropic-only. No seed is ever sent.
    server: Literal["vllm", "llama_cpp", "ollama", "openai_chat"] = "vllm"  # ollama: native /api/chat; others: /v1/chat/completions
    base_url: str | None = None  # vllm/llama.cpp: .../v1 ; ollama: the host root, e.g. http://localhost:11434
    base_url_env: str | None = None  # env var that overrides base_url (keep machine-specific hosts out of the repo)
    api_key_env: str | None = None  # env var holding a bearer token, if the server wants one
    context_window: int | None = None  # tokens; REQUIRED for openai_compat. Ollama: sent as num_ctx. vLLM: must equal --max-model-len
    # Exact weights that were served (recorded in the config hash; the server is started from these, see README):
    checkpoint: str | None = None  # Hugging Face repo id of the served checkpoint
    checkpoint_revision: str | None = None  # commit sha of that repo, passed to `vllm serve --revision`
    quantization: str | None = None  # method, bits and who made the quantised build
    thinking: bool | None = None  # True/False switches the model's thinking; None leaves the model's default
    thinking_kwarg: str = "enable_thinking"  # chat-template kwarg for vllm / llama.cpp (the key differs between model families)
    sampling: dict[str, float | int] = {}  # temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty, ...
    extra_body: dict[str, Any] = {}  # merged into every request body as is
    chars_per_token: float = 3.0  # conservative prompt-size estimate for the context pre-check
    est_output_tok_s: float | None = None  # decode speed of this model on its server; for --dry-run runtime estimates only
    est_prefill_tok_s: float | None = None  # prompt-processing speed; for --dry-run runtime estimates only
    est_output_multiplier: float = 1.0  # --dry-run only: output tokens of this model relative to the Haiku measurements
    pricing: Pricing = Pricing()
    pricing_verified: bool = False  # dollars are only as good as these prices; tokens are the primary metric

    @model_validator(mode="after")
    def _check_provider_fields(self) -> ModelConfig:
        if self.provider == "openai_compat":
            if not (self.base_url or self.base_url_env):
                raise ValueError("openai_compat needs base_url (or base_url_env)")
            if not self.context_window or self.context_window <= 0:
                raise ValueError("openai_compat needs an explicit context_window (tokens); the server's context is never guessed")
            if self.max_tokens >= self.context_window:
                raise ValueError("max_tokens must be smaller than context_window")
        return self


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
    if config.provider == "openai_compat":
        from .openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(config)
    raise NotImplementedError(f"provider {config.provider!r} is not implemented")
