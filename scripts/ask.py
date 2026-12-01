#!/usr/bin/env python3
"""Ask one ad-hoc question through one setup (smoke test). Needs ANTHROPIC_API_KEY (env or .env)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from scrutineer.agents.systems import System, SystemConfig
from scrutineer.config import ROOT, load_named
from scrutineer.env import load_dotenv
from scrutineer.llm.base import ModelConfig, build_llm
from scrutineer.retrieval.embeddings import E5Embedder
from scrutineer.retrieval.index import RuleIndex
from scrutineer.retrieval.settings import RetrievalSettings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--system", default="single")
    ap.add_argument("--retrieval", default="default")
    ap.add_argument("--effort", help="override the model's effort")
    ap.add_argument("--force-reject", metavar="REASON", help="DEBUG, single_verifier only: skip the verifier and "
                    "reject the first answer with REASON, to exercise the revise path against the real API")
    ap.add_argument("--send-temperature", action="store_true", help="probe whether the API accepts temperature")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    over: dict[str, object] = {}
    if args.effort:
        over["effort"] = args.effort
    if args.send_temperature:
        over["send_temperature"] = True
    model = ModelConfig(**load_named("models", args.model, over))
    system_cfg = SystemConfig(**load_named("systems", args.system))
    index = None
    if system_cfg.type != "closed_book":
        settings = RetrievalSettings(**load_named("retrieval", args.retrieval))
        index = RuleIndex(ROOT / "data" / "rulebook.db", E5Embedder(settings), settings)
    result = System(system_cfg, build_llm(model), index, debug_force_reject=args.force_reject).answer(args.question, None)
    run = result.run
    for st in run.steps:
        calls = ", ".join(f"{c['name']}({json.dumps(c['arguments'])})" for c in st.tool_calls) or "-"
        print(f"[{st.agent}] step {st.index}: {st.latency_s:.1f}s stop={st.stop_reason} model={st.model} calls: {calls}")
    print(f"\nstop={run.stop} error={run.error}")
    print(f"answer: {run.answer}")
    print(f"retrieved: {result.retrieved_ids}")
    u = run.usage
    print(f"tokens in/out(incl. thinking)/cache_r/cache_w: {u.input_tokens}/{u.output_tokens}/"
          f"{u.cache_read_tokens}/{u.cache_write_tokens}  cost ${u.cost_usd(model.pricing):.4f}")
    if result.verification:
        v = result.verification
        print(f"verification: decision={v['decision']} changed={v['verdict_changed']} revision_failed={v['revision_failed']}"
              f"\n  reason: {v['reason']}\n  initial answer: {v['initial_answer']}")
        for name, u in (result.agent_usage or {}).items():
            print(f"  tokens {name}: in={u.input_tokens} out={u.output_tokens}")
    if result.orchestration:
        o = result.orchestration
        print(f"routing: parts={o['routing']['parts']} failed={o['routing']['routing_failed']} "
              f"truncated={o['routing']['routing_truncated']}\n  reason: {o['routing']['reason']}")
        for part, sp in o["specialists"].items():
            a = sp["answer"]
            print(f"  specialist {part}: stop={sp['stop']} relevant={sp.get('relevant_rules_found')} "
                  f"verdict={a['verdict'] if a else None} "
                  f"cited={a['cited_rule_ids'] if a else None} tokens in/out={sp['tokens']['input']}/{sp['tokens']['output']}")
        t, ov = o["timing"], o["overlap"]
        print(f"  timing (wall s): router {t['router_s']:.1f}, specialists {t['specialists_wall_s']:.1f} "
              f"(sum of individual {t['specialists_sum_s']:.1f}, parallel={t['parallel']}), merger {t['merger_s']:.1f}")
        print(f"  overlap: shared rules {ov['shared_ids']} share={ov['share']} redundant={ov['redundant_share']}")
        print(f"  merge: {o['merge']}")
        for name, u in (result.agent_usage or {}).items():
            print(f"  tokens {name}: in={u.input_tokens} out={u.output_tokens}")
    print("params sent:", run.steps[0].params if run.steps else None)


if __name__ == "__main__":
    main()
