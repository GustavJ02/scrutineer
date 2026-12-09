"""Adapter for local open-weight models: vLLM, llama.cpp (OpenAI chat-completions protocol) and Ollama (native API).

Why Ollama uses its native ``/api/chat`` and not ``/v1``: on the OpenAI-compatible endpoint a per-request context size
(``num_ctx``) cannot be set and the thinking switch is not honoured (checked against Ollama 0.40.4: ``think``,
``reasoning_effort`` and ``chat_template_kwargs`` all left thinking on). The native API takes ``think`` and
``options.num_ctx`` and reports exact token counts. Everything else about the two protocols is mapped to the same
neutral interface, so the agent code is identical to the Anthropic path.

Design notes:
  * sampling comes from the model config (the authors' recommended values), no seed is sent, so repeats differ;
  * thinking is switched per server (vLLM / llama.cpp: a chat-template kwarg; Ollama: ``think``), settings live in config;
  * the reasoning text is kept in ``raw_json`` for traces and never sent back on the next turn;
  * ``output_tokens`` is the server's completion count, which includes thinking tokens (same meaning as for Claude);
    ``reasoning_tokens`` is logged in ``params`` when the server reports it;
  * the context window is explicit in the config. Before every call the prompt size is estimated (characters per
    token, tightened from the token counts the server has reported so far) and the call is refused
    (``ContextOverflow``) when prompt + ``max_tokens`` cannot fit; vLLM's own 400 for an over-long prompt is mapped to
    the same error. Limit, verified against Ollama: Ollama truncates an over-long prompt silently and then reports the
    truncated count, so only the pre-check can keep a truncated prompt out of a run. The post-call check catches the
    cases the counts do reveal (prompt filling the window, output cut by the window). The run then records an error
    instead of a quietly degraded answer;
  * tool-call ids are generated when the server returns none (Ollama) or repeats one; malformed argument JSON is
    passed on as an invalid payload, so the loop's "invalid submission, try once more" path handles it;
  * transport is the standard library (no SDK), injectable for tests.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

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


class ContextOverflow(LLMError):
    """The prompt plus the output budget does not fit the configured context window (or the server truncated)."""


Post = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def _http_post(url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (the URL is operator-configured)
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise _HttpStatus(e.code, e.read().decode(errors="replace")[:1000]) from e
    if not isinstance(data, dict):
        raise LLMError(f"unexpected response from {url}: {str(data)[:200]}")
    return data


class _HttpStatus(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body}")
        self.status, self.body = status, body


_THINK_BLOCK = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)


def split_think(content: str) -> tuple[str, str]:
    """(visible text, reasoning) for servers that leave ``<think>`` in the content (no reasoning parser)."""
    m = _THINK_BLOCK.match(content)
    if m:
        return content[m.end():], m.group(1).strip()
    if "</think>" in content:  # template opened the block itself, only the closing tag comes back
        head, _, tail = content.rpartition("</think>")
        return tail.lstrip(), head.replace("<think>", "").strip()
    return content, ""


def _args(value: Any) -> dict[str, Any]:
    """Tool-call arguments as a dict. Malformed JSON becomes a payload that no tool schema accepts."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            data = json.loads(value) if value.strip() else {}
        except json.JSONDecodeError:
            return {"_invalid_arguments": value[:500]}
        return data if isinstance(data, dict) else {"_invalid_arguments": value[:500]}
    return {"_invalid_arguments": str(value)[:500]}


class OpenAICompatLLM(LLM):
    def __init__(self, config: ModelConfig, *, post: Post | None = None) -> None:
        super().__init__(config)
        if config.provider != "openai_compat" or not config.context_window:
            raise ValueError("OpenAICompatLLM needs an openai_compat model config with context_window")
        self.native = config.server == "ollama"
        base = (os.environ.get(config.base_url_env or "") or config.base_url or "").rstrip("/")
        if not base:
            raise LLMError(f"no base_url: set it in the config or in ${config.base_url_env}")
        self.base_url = base
        self.url = f"{base}/api/chat" if self.native else f"{base}/chat/completions"
        key = os.environ.get(config.api_key_env or "") if config.api_key_env else None
        if config.api_key_env and not key:
            raise LLMError(f"environment variable {config.api_key_env} (api_key_env) is not set")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.post: Post = post or _http_post
        self._checked_server = post is not None  # the vLLM context check talks to the real server only
        self._call_ids = itertools.count(1)
        self._cpt = config.chars_per_token  # prompt-size estimate; only ever tightened by what the server reports

    # -- request construction ---------------------------------------------------------------------------------------
    def _messages(self, system: str, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        pending: list[tuple[str, str]] = []  # (original id, unique id) of the last assistant turn's calls, in order
        used: set[str] = set()
        n = 0
        for m in messages:
            if isinstance(m, UserMessage):
                out.append({"role": "user", "content": m.content})
            elif isinstance(m, AssistantMessage):
                msg: dict[str, Any] = {"role": "assistant", "content": m.text or ""}
                pending = []
                if m.tool_calls:
                    calls = []
                    for c in m.tool_calls:
                        n += 1
                        uid = c.id if c.id and c.id not in used else f"call_{n}"
                        used.add(uid)
                        pending.append((c.id, uid))
                        fn: dict[str, Any] = {"name": c.name, "arguments": c.arguments if self.native else json.dumps(c.arguments)}
                        calls.append({"id": uid, "type": "function", "function": fn} if not self.native else {"function": fn})
                    msg["tool_calls"] = calls
                out.append(msg)
            elif isinstance(m, ToolResult):
                tool: dict[str, Any] = {"role": "tool", "content": m.content}
                if self.native:
                    tool["tool_name"] = m.name
                else:  # pair the result with the first not yet answered call of that id: repeated or empty ids stay in order
                    match = next((p for p in pending if p[0] == m.tool_call_id), None)
                    if match:
                        pending.remove(match)
                    tool["tool_call_id"] = match[1] if match else m.tool_call_id
                out.append(tool)
        return out

    def _sampling(self) -> dict[str, Any]:
        s = dict(self.config.sampling)
        if self.native:
            if "repetition_penalty" in s:
                s["repeat_penalty"] = s.pop("repetition_penalty")
            return s
        return s  # vLLM and llama.cpp accept top_k, min_p, repetition_penalty at the top level of the body

    def build_body(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> dict[str, Any]:
        c = self.config
        body: dict[str, Any] = {"model": c.model_id, "messages": self._messages(system, messages), "stream": False}
        if tools:
            body["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                              "parameters": t.parameters}} for t in tools]  # never "strict"
        if self.native:
            opts: dict[str, Any] = {"num_ctx": c.context_window, "num_predict": c.max_tokens, **self._sampling()}
            body["options"] = opts
            if c.thinking is not None:
                body["think"] = c.thinking
        else:
            body["max_tokens"] = c.max_tokens
            body.update(self._sampling())
            if c.thinking is not None:
                body["chat_template_kwargs"] = {c.thinking_kwarg: c.thinking}
        for k, v in c.extra_body.items():
            if isinstance(v, dict) and isinstance(body.get(k), dict):
                body[k] = {**body[k], **v}
            else:
                body[k] = v
        return body

    # -- context guard --------------------------------------------------------------------------------------------
    def estimate_prompt_tokens(self, body: dict[str, Any]) -> int:
        chars = len(json.dumps(body["messages"], ensure_ascii=False)) + len(json.dumps(body.get("tools", []), ensure_ascii=False))
        return int(chars / self._cpt) + 1

    def _calibrate(self, body: dict[str, Any], prompt_tokens: int) -> None:
        """Tighten the estimate when real text tokenised denser than assumed. A count at or near the window may be
        a truncated one and says nothing about density, so it is ignored."""
        ctx = self.config.context_window or 0
        if 0 < prompt_tokens < 0.9 * ctx:
            chars = len(json.dumps(body["messages"], ensure_ascii=False)) + len(json.dumps(body.get("tools", []), ensure_ascii=False))
            self._cpt = min(self._cpt, max(chars / prompt_tokens, 1.0))

    def _preflight(self, body: dict[str, Any]) -> None:
        ctx, out = self.config.context_window or 0, self.config.max_tokens
        est = self.estimate_prompt_tokens(body)
        if est + out > ctx:
            raise ContextOverflow(
                f"prompt (~{est} tokens, estimated at {self._cpt:.2f} chars/token) + max_tokens ({out}) "
                f"exceeds context_window ({ctx}); raise the context window or shorten the run")

    def _check_server_context(self) -> None:
        """vLLM reports its max_model_len; refuse to run when the config promises more than the server has."""
        self._checked_server = True
        if self.config.server != "vllm":
            return
        try:
            req = urllib.request.Request(f"{self.base_url}/models", headers=self.headers)
            with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310
                data = json.loads(r.read())
        except Exception:  # noqa: BLE001 - best effort; the per-call 400 from vLLM is the backstop
            return
        for m in data.get("data", []):
            if m.get("id") == self.config.model_id and isinstance(m.get("max_model_len"), int):
                if m["max_model_len"] < (self.config.context_window or 0):
                    raise ContextOverflow(f"config context_window {self.config.context_window} exceeds the server's "
                                          f"max_model_len {m['max_model_len']}; start vLLM with a larger --max-model-len")

    # -- the call -----------------------------------------------------------------------------------------------
    def _send(self, body: dict[str, Any]) -> dict[str, Any]:
        c = self.config
        for attempt in range(c.max_retries + 1):
            try:
                return self.post(self.url, self.headers, body, c.timeout_s)
            except _HttpStatus as e:
                transient = e.status == 429 or e.status >= 500
                if transient and attempt < c.max_retries:
                    time.sleep(min(2.0**attempt, 20.0))
                    continue
                raise (ContextOverflow if "context" in e.body.lower() and e.status == 400 else LLMError)(
                    f"{c.server} error {e.status} from {self.url}: {e.body[:500]}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < c.max_retries:
                    time.sleep(min(2.0**attempt, 20.0))
                    continue
                raise LLMError(f"cannot reach {self.url}: {e}") from e
        raise LLMError("unreachable")

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        c = self.config
        if not self._checked_server:
            self._check_server_context()
        body = self.build_body(system, messages, tools)
        self._preflight(body)
        t0 = time.perf_counter()
        data = self._send(body)
        latency = time.perf_counter() - t0
        resp = self._parse_native(data, body, latency) if self.native else self._parse_chat(data, body, latency)
        self._calibrate(body, resp.usage.input_tokens)
        return resp

    # -- response parsing -----------------------------------------------------------------------------------------
    def _finish(self, text: str, reasoning: str, calls: list[ToolCall], usage: Usage, stop: str, model: str, latency: float,
                body: dict[str, Any], raw_json: Any, extra_params: dict[str, Any]) -> LLMResponse:
        ctx = self.config.context_window or 0
        if usage.input_tokens + usage.output_tokens >= ctx - 4 and stop == "length":
            raise ContextOverflow(f"the context window ({ctx}) was exhausted (prompt {usage.input_tokens} + output "
                                  f"{usage.output_tokens} tokens); the server truncated or cut the reply")
        if usage.input_tokens >= ctx - 4:
            raise ContextOverflow(f"the server reports a prompt of {usage.input_tokens} tokens for a context window of {ctx}; "
                                  "it was probably truncated")
        sent = {k: v for k, v in body.items() if k not in ("messages", "tools")}
        params = {**sent, "server": self.config.server, "context_window": ctx, "thinking": self.config.thinking,
                  "tools": [t["function"]["name"] for t in body.get("tools", [])], "temperature_sent": "temperature" in self.config.sampling,
                  **extra_params}
        return LLMResponse(text=text, tool_calls=calls, usage=usage, stop_reason=stop, model=model, latency_s=latency,
                           raw=None, request_id=None, raw_json=raw_json, params=params)

    def _calls(self, raw_calls: list[dict[str, Any]], seen: set[str]) -> list[ToolCall]:
        calls = []
        for tc in raw_calls:
            fn = tc.get("function") or {}
            cid = str(tc.get("id") or "")
            if not cid or cid in seen:
                cid = f"call_{next(self._call_ids)}"
            seen.add(cid)
            calls.append(ToolCall(cid, str(fn.get("name", "")), _args(fn.get("arguments"))))
        return calls

    def _parse_chat(self, data: dict[str, Any], body: dict[str, Any], latency: float) -> LLMResponse:
        try:
            choice = data["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected chat-completions response: {str(data)[:300]}") from e
        content = msg.get("content") or ""
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        if not reasoning:
            content, reasoning = split_think(content)
        calls = self._calls(msg.get("tool_calls") or [], set())
        u = data.get("usage") or {}
        usage = Usage(input_tokens=int(u.get("prompt_tokens") or 0), output_tokens=int(u.get("completion_tokens") or 0))
        details = u.get("completion_tokens_details") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        extra = {"reasoning_tokens": details.get("reasoning_tokens"), "cached_prompt_tokens": cached}
        stop = str(choice.get("finish_reason") or "")
        raw_json = {"content": content, "reasoning": reasoning, "tool_calls": msg.get("tool_calls") or []}
        return self._finish(content, reasoning, calls, usage, stop, str(data.get("model") or self.config.model_id), latency,
                            body, raw_json, extra)

    def _parse_native(self, data: dict[str, Any], body: dict[str, Any], latency: float) -> LLMResponse:
        msg = data.get("message")
        if not isinstance(msg, dict):
            raise LLMError(f"unexpected Ollama response: {str(data)[:300]}")
        content = msg.get("content") or ""
        reasoning = str(msg.get("thinking") or "")
        if not reasoning:
            content, reasoning = split_think(content)
        calls = self._calls(msg.get("tool_calls") or [], set())
        usage = Usage(input_tokens=int(data.get("prompt_eval_count") or 0), output_tokens=int(data.get("eval_count") or 0))
        stop = str(data.get("done_reason") or "")
        if calls and stop == "stop":
            stop = "tool_calls"
        raw_json = {"content": content, "reasoning": reasoning, "tool_calls": msg.get("tool_calls") or []}
        extra = {"load_duration_s": (data.get("load_duration") or 0) / 1e9}
        return self._finish(content, reasoning, calls, usage, stop, str(data.get("model") or self.config.model_id), latency,
                            body, raw_json, extra)
