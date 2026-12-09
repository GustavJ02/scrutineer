from __future__ import annotations

import json
import urllib.error
from typing import Any

import pytest
from pydantic import ValidationError

from scrutineer.agents.answer import SUBMIT_ANSWER
from scrutineer.agents.loop import run_agent
from scrutineer.llm.base import (
    AssistantMessage,
    LLMError,
    ModelConfig,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
    build_llm,
)
from scrutineer.llm.openai_compat import ContextOverflow, OpenAICompatLLM, split_think


def cfg(**kw: Any) -> ModelConfig:
    base: dict[str, Any] = dict(name="loc", provider="openai_compat", model_id="m", server="vllm",
                                base_url="http://gpu:8000/v1", context_window=8192, max_tokens=1024)
    base.update(kw)
    return ModelConfig(**base)


class Server:
    """A fake server: records every request, answers from a script (dict responses or exceptions)."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def __call__(self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> dict[str, Any]:
        self.requests.append((url, headers, body))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r  # type: ignore[no-any-return]


def chat(content: str = "", calls: list[dict[str, Any]] | None = None, finish: str = "stop", prompt: int = 100,
         completion: int = 20, **msg: Any) -> dict[str, Any]:
    m = {"role": "assistant", "content": content, **msg}
    if calls:
        m["tool_calls"] = calls
    return {"model": "m", "choices": [{"message": m, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


def oa_call(name: str, args: Any, cid: str = "c1") -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


SPEC = ToolSpec("get_rule", "Read a rule", {"type": "object", "properties": {"rule_id": {"type": "string"}}}, strict=True)


def test_config_requires_an_explicit_context_and_a_server_address() -> None:
    with pytest.raises(ValidationError, match="context_window"):
        cfg(context_window=None)
    with pytest.raises(ValidationError, match="base_url"):
        cfg(base_url=None)
    with pytest.raises(ValidationError, match="max_tokens"):
        cfg(max_tokens=9000)
    assert cfg(base_url=None, base_url_env="X_URL").base_url_env == "X_URL"
    assert isinstance(build_llm(cfg()), OpenAICompatLLM)


def test_vllm_request_has_sampling_thinking_switch_no_seed_and_no_strict() -> None:
    srv = Server(chat("hi"))
    llm = OpenAICompatLLM(cfg(thinking=False, sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
                                                         "repetition_penalty": 1.0}), post=srv)
    llm.complete("SYS", [UserMessage("q")], [SPEC])
    url, headers, body = srv.requests[0]
    assert url == "http://gpu:8000/v1/chat/completions" and headers == {}
    assert body["messages"][0] == {"role": "system", "content": "SYS"} and body["messages"][1] == {"role": "user", "content": "q"}
    assert body["temperature"] == 0.7 and body["top_k"] == 20 and body["presence_penalty"] == 1.5 and body["max_tokens"] == 1024
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "seed" not in body and body["stream"] is False
    assert body["tools"] == [{"type": "function", "function": {"name": "get_rule", "description": "Read a rule",
                                                              "parameters": SPEC.parameters}}]  # no "strict" anywhere
    assert "strict" not in json.dumps(body)


def test_thinking_none_leaves_the_model_default_and_kwarg_name_is_configurable() -> None:
    srv = Server(chat("a"), chat("b"))
    OpenAICompatLLM(cfg(), post=srv).complete("", [UserMessage("q")], [])
    OpenAICompatLLM(cfg(thinking=True, thinking_kwarg="thinking", extra_body={"chat_template_kwargs": {"x": 1}, "top_k": 5}),
                    post=srv).complete("", [UserMessage("q")], [])
    assert "chat_template_kwargs" not in srv.requests[0][2] and "tools" not in srv.requests[0][2]
    assert srv.requests[1][2]["chat_template_kwargs"] == {"thinking": True, "x": 1} and srv.requests[1][2]["top_k"] == 5


def test_assistant_tool_calls_and_tool_results_round_trip_with_json_string_arguments() -> None:
    srv = Server(chat("ok"))
    msgs = [UserMessage("q"),
            AssistantMessage("let me look", [ToolCall("a", "get_rule", {"rule_id": "T 1.1"}), ToolCall("", "get_rule", {"rule_id": "T 1.2"}),
                                            ToolCall("a", "get_rule", {"rule_id": "T 1.3"})]),  # empty and repeated ids
            ToolResult("a", "get_rule", "text one"), ToolResult("", "get_rule", "text two", True), ToolResult("a", "get_rule", "text three")]
    OpenAICompatLLM(cfg(), post=srv).complete("", msgs, [])
    out = srv.requests[0][2]["messages"]
    asst = out[1]
    assert asst["content"] == "let me look" and all(c["type"] == "function" for c in asst["tool_calls"])
    assert all(isinstance(c["function"]["arguments"], str) for c in asst["tool_calls"])
    assert json.loads(asst["tool_calls"][0]["function"]["arguments"]) == {"rule_id": "T 1.1"}
    ids = [c["id"] for c in asst["tool_calls"]]
    assert len(set(ids)) == 3 and ids[0] == "a"  # the empty and the repeated id were replaced by unique ones
    assert [m["role"] for m in out[2:]] == ["tool", "tool", "tool"]
    assert [m["tool_call_id"] for m in out[2:]] == ids  # each result is paired with its own call, in order


def test_response_tool_calls_reasoning_and_token_accounting() -> None:
    resp = chat("", [oa_call("get_rule", {"rule_id": "T 1.1"}), oa_call("get_rule", {"rule_id": "T 1.2"}, cid="c1")],
                "tool_calls", prompt=300, completion=80, reasoning_content="private thoughts")
    resp["usage"]["completion_tokens_details"] = {"reasoning_tokens": 55}
    resp["usage"]["prompt_tokens_details"] = {"cached_tokens": 250}
    r = OpenAICompatLLM(cfg(), post=Server(resp)).complete("", [UserMessage("q")], [SPEC])
    assert [c.name for c in r.tool_calls] == ["get_rule", "get_rule"] and len({c.id for c in r.tool_calls}) == 2  # duplicate id repaired
    assert r.tool_calls[0].arguments == {"rule_id": "T 1.1"} and r.stop_reason == "tool_calls"
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.cache_read_tokens) == (300, 80, 0)  # output includes thinking
    assert r.params["reasoning_tokens"] == 55 and r.params["cached_prompt_tokens"] == 250 and r.params["server"] == "vllm"
    assert r.raw_json["reasoning"] == "private thoughts" and r.raw is None and "private" not in r.text  # kept for traces only
    # and it is never sent back on the next turn
    srv = Server(chat("x"))
    OpenAICompatLLM(cfg(), post=srv).complete("", [UserMessage("q"), AssistantMessage(r.text, r.tool_calls, r.raw)], [])
    assert "private thoughts" not in json.dumps(srv.requests[0][2])


def test_think_blocks_left_in_the_content_are_moved_to_the_reasoning() -> None:
    assert split_think("<think>abc</think>\nanswer") == ("answer", "abc")
    assert split_think("abc</think>answer") == ("answer", "abc")
    assert split_think("plain") == ("plain", "")
    r = OpenAICompatLLM(cfg(), post=Server(chat("<think>hmm</think>{\"verdict\": \"allowed\"}"))).complete("", [UserMessage("q")], [])
    assert r.text == '{"verdict": "allowed"}' and r.raw_json["reasoning"] == "hmm"


def test_malformed_tool_arguments_fail_the_submission_not_the_run() -> None:
    bad = chat("", [oa_call("submit_answer", "{not json")], "tool_calls")
    good = chat("", [oa_call("submit_answer", {"verdict": "allowed", "answer": "a", "short_answer": "", "cited_rule_ids": []})], "tool_calls")
    run = run_agent(OpenAICompatLLM(cfg(), post=Server(bad, good)), "sys", "q", None, 3)
    assert run.invalid_submits == 1 and run.answer is not None and run.answer.verdict.value == "allowed" and run.stop == "submitted"


def test_agent_loop_runs_tools_and_submits_over_the_adapter() -> None:
    class Tools:
        def specs(self) -> list[ToolSpec]:
            return [SPEC]

        def execute(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
            return f"text of {arguments['rule_id']}", False

    srv = Server(chat("", [oa_call("get_rule", {"rule_id": "T 1.1"})], "tool_calls"),
                 chat("", [oa_call("submit_answer", {"verdict": "not_applicable", "answer": "a", "short_answer": "25 mm",
                                                     "cited_rule_ids": ["T 1.1"]}, "c2")], "tool_calls"))
    run = run_agent(OpenAICompatLLM(cfg(), post=srv), "sys", "q", Tools(), 5)
    assert run.stop == "submitted" and run.answer is not None and run.answer.short_answer == "25 mm" and run.tool_rounds == 1
    second = srv.requests[1][2]["messages"]
    assert second[-1]["role"] == "tool" and second[-1]["content"] == "text of T 1.1" and second[-1]["tool_call_id"] == "c1"
    assert SUBMIT_ANSWER.name in [t["function"]["name"] for t in srv.requests[1][2]["tools"]]


# -- Ollama (native API) ---------------------------------------------------------------------------------------------
def ollama_cfg(**kw: Any) -> ModelConfig:
    return cfg(server="ollama", base_url="http://localhost:11434", model_id="qwen3:4b", context_window=4096, max_tokens=512, **kw)


def native(content: str = "", calls: list[dict[str, Any]] | None = None, done: str = "stop", prompt: int = 50, out: int = 10,
           thinking: str = "") -> dict[str, Any]:
    m: dict[str, Any] = {"role": "assistant", "content": content}
    if thinking:
        m["thinking"] = thinking
    if calls:
        m["tool_calls"] = calls
    return {"model": "qwen3:4b", "message": m, "done_reason": done, "prompt_eval_count": prompt, "eval_count": out}


def test_ollama_uses_the_native_api_with_num_ctx_think_and_option_names() -> None:
    srv = Server(native("hi", thinking="t"))
    llm = OpenAICompatLLM(ollama_cfg(thinking=False, sampling={"temperature": 0.7, "top_k": 20, "repetition_penalty": 1.1}), post=srv)
    r = llm.complete("S", [UserMessage("q")], [SPEC])
    url, _, body = srv.requests[0]
    assert url == "http://localhost:11434/api/chat" and body["think"] is False and body["stream"] is False
    assert body["options"] == {"num_ctx": 4096, "num_predict": 512, "temperature": 0.7, "top_k": 20, "repeat_penalty": 1.1}
    assert "chat_template_kwargs" not in body and "max_tokens" not in body
    assert (r.usage.input_tokens, r.usage.output_tokens) == (50, 10) and r.raw_json["reasoning"] == "t"
    srv2 = Server(native("hi"))
    OpenAICompatLLM(ollama_cfg(), post=srv2).complete("", [UserMessage("q")], [])
    assert "think" not in srv2.requests[0][2]  # thinking None: the model's default


def test_ollama_tool_calls_get_generated_ids_and_dict_arguments_round_trip() -> None:
    resp = native("", [{"function": {"name": "get_rule", "arguments": {"rule_id": "T 1.1"}}},
                       {"function": {"name": "get_rule", "arguments": {"rule_id": "T 1.2"}}}])
    r = OpenAICompatLLM(ollama_cfg(), post=Server(resp)).complete("", [UserMessage("q")], [SPEC])
    assert len({c.id for c in r.tool_calls}) == 2 and all(c.id for c in r.tool_calls) and r.stop_reason == "tool_calls"
    srv = Server(native("ok"))
    OpenAICompatLLM(ollama_cfg(), post=srv).complete("", [UserMessage("q"), AssistantMessage("", r.tool_calls),
                                                          ToolResult(r.tool_calls[0].id, "get_rule", "txt")], [])
    msgs = srv.requests[0][2]["messages"]
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] == {"rule_id": "T 1.1"}  # an object, not a JSON string
    assert msgs[2] == {"role": "tool", "content": "txt", "tool_name": "get_rule"}


# -- the context guard ---------------------------------------------------------------------------------------------
def test_preflight_refuses_a_prompt_that_cannot_fit_before_calling_the_server() -> None:
    srv = Server(chat("never"))
    llm = OpenAICompatLLM(cfg(context_window=2048, max_tokens=1024, chars_per_token=3.0), post=srv)
    with pytest.raises(ContextOverflow, match="exceeds context_window"):
        llm.complete("", [UserMessage("x" * 4000)], [])  # ~1334 estimated tokens + 1024 > 2048
    assert srv.requests == []  # nothing was sent
    ok = OpenAICompatLLM(cfg(context_window=2048, max_tokens=1024), post=Server(chat("fine")))
    assert ok.complete("", [UserMessage("x" * 1000)], []).text == "fine"


def test_a_server_side_truncation_is_detected_from_the_reported_counts() -> None:
    llm = OpenAICompatLLM(ollama_cfg(), post=Server(native("cut", prompt=4094, out=2, done="length")))
    with pytest.raises(ContextOverflow, match="context window"):
        llm.complete("", [UserMessage("q")], [])
    llm = OpenAICompatLLM(ollama_cfg(), post=Server(native("x", prompt=4096, out=5)))  # prompt alone fills the window
    with pytest.raises(ContextOverflow, match="truncated"):
        llm.complete("", [UserMessage("q")], [])
    # hitting max_tokens inside a roomy window is just a long reply, not an overflow
    r = OpenAICompatLLM(ollama_cfg(), post=Server(native("long", prompt=100, out=512, done="length"))).complete("", [UserMessage("q")], [])
    assert r.stop_reason == "length"


def test_overflow_ends_the_run_with_an_error_not_a_degraded_answer() -> None:
    run = run_agent(OpenAICompatLLM(cfg(context_window=2048, max_tokens=1024), post=Server(chat("x"))), "s", "y" * 9000, None, 3)
    assert run.stop == "error" and run.answer is None and "context_window" in (run.error or "")


def test_vllm_400_about_the_context_is_reported_as_an_overflow() -> None:
    from scrutineer.llm.openai_compat import _HttpStatus

    llm = OpenAICompatLLM(cfg(), post=Server(_HttpStatus(400, "This model's maximum context length is 8192 tokens")))
    with pytest.raises(ContextOverflow):
        llm.complete("", [UserMessage("q")], [])


# -- transport behaviour -------------------------------------------------------------------------------------------
def test_transient_errors_are_retried_and_client_errors_are_not(monkeypatch: pytest.MonkeyPatch) -> None:
    from scrutineer.llm import openai_compat as oc

    monkeypatch.setattr(oc.time, "sleep", lambda s: None)
    srv = Server(oc._HttpStatus(503, "busy"), urllib.error.URLError("refused"), chat("ok"))
    assert OpenAICompatLLM(cfg(max_retries=3), post=srv).complete("", [UserMessage("q")], []).text == "ok" and len(srv.requests) == 3
    srv = Server(oc._HttpStatus(404, "no such model"))
    with pytest.raises(LLMError, match="404"):
        OpenAICompatLLM(cfg(max_retries=3), post=srv).complete("", [UserMessage("q")], [])
    assert len(srv.requests) == 1
    srv = Server(*[oc._HttpStatus(500, "x")] * 3)
    with pytest.raises(LLMError, match="500"):
        OpenAICompatLLM(cfg(max_retries=2), post=srv).complete("", [UserMessage("q")], [])
    assert len(srv.requests) == 3


def test_base_url_and_api_key_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_URL", "http://10.0.0.5:8000/v1/")
    monkeypatch.setenv("LOCAL_KEY", "sekret")
    srv = Server(chat("ok"))
    OpenAICompatLLM(cfg(base_url="http://localhost:8000/v1", base_url_env="LOCAL_URL", api_key_env="LOCAL_KEY"), post=srv) \
        .complete("", [UserMessage("q")], [])
    assert srv.requests[0][0] == "http://10.0.0.5:8000/v1/chat/completions" and srv.requests[0][1] == {"Authorization": "Bearer sekret"}
    monkeypatch.delenv("LOCAL_KEY")
    with pytest.raises(LLMError, match="LOCAL_KEY"):
        OpenAICompatLLM(cfg(api_key_env="LOCAL_KEY"), post=Server())


def test_the_prompt_estimate_tightens_from_the_servers_reported_counts() -> None:
    text = "x" * 3000  # ~1000 tokens at the assumed 3 chars/token
    srv = Server(chat("a", prompt=2000), chat("b"))  # the server says this text really is ~1.5 chars/token
    llm = OpenAICompatLLM(cfg(context_window=4096, max_tokens=1024), post=srv)
    llm.complete("", [UserMessage(text)], [])  # accepted at the lax estimate
    with pytest.raises(ContextOverflow):  # the same size is now estimated at ~2000 tokens: 2000 + 1024 + more > 4096
        llm.complete("", [UserMessage(text + "y" * 2400)], [])
    assert len(srv.requests) == 1
    # a count at the window may be truncated and must not be trusted as a density
    srv2 = Server(native("a", prompt=4094, out=1), native("b"))
    llm2 = OpenAICompatLLM(ollama_cfg(), post=srv2)
    with pytest.raises(ContextOverflow):
        llm2.complete("", [UserMessage("q")], [])
    assert llm2._cpt == 3.0
