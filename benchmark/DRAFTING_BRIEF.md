# Drafting brief for new benchmark questions

You draft questions about the **Formula Student Rules 2027 v1.1** for a benchmark that compares single-agent and
multi-agent LLM setups. Each question is built from a *slot* (a line of a packets file) that fixes its tier and a few
constraints. A blind second labeler will answer your questions from the rulebook alone, and the author checks every
label, so a question whose answer you had to guess is worse than no question. Quality matters far more than speed.

## Verdict definitions (use exactly these)
- allowed: the rules explicitly permit it, or no rule forbids it and every applicable rule is satisfied
- not_allowed: a rule forbids it, or an applicable rule (or its intent, A 3.5.1) is violated
- not_specified: the rules do not settle it: the wording is ambiguous, rules conflict, or the answer depends on a rule's intent or an official interpretation (A 3.1.3-3.1.4, A 3.6)
- not_applicable (tier 1 only; `gold_verdict` is null): the question asks for a value or fact (a lookup), not a yes/no judgement

**The trap:** "the rulebook does not mention it" is **not** `not_specified`. If no rule forbids a design and every
applicable rule is satisfied, the verdict is `allowed`. `not_specified` needs a *named* reason: ambiguous wording
(say which words and the two readings), two rules that conflict (name both), or an answer that turns on a rule's
intent or an official interpretation.

## Tiers
1. **Lookup.** Ask for one value or fact in your own words ("How far must ...?"). `gold_verdict` is null and
   `gold_answer` is the bare value with its unit (e.g. `75 mm`). Add `accepted_answers` for unit variants (`0.5 in`).
2. **Single-rule yes/no.** A concrete situation (a team, a part, an event) whose verdict one rule decides.
3. **Multi-rule reasoning.** Several rules, an exception, a condition, or arithmetic must be combined. Say all the
   numbers the reasoning needs.
4. **Design scenario.** A short description of a design or procedure with several stated facts; the verdict is for the
   whole design. Include near misses: a value just over or just inside a limit.

Aim for a balance of `allowed` and `not_allowed` in tiers 2-4; do not make "allowed" the default.

## What goes into `gold_rule_ids`
The leaf rules needed to justify the verdict, and no others:
- `not_allowed`: the violated rule(s), plus any rule needed to show that they apply.
- `allowed`: the decisive rules, including every rule whose limit the scenario actually tests (the near misses). Rules
  that are merely satisfied and never tested go into `_notes.facts` only.
- Tier 2: a supporting rule goes into gold only if the verdict depends on it.
- A packet rule that gave you context (for example a cross-part partner) does not have to be in gold. The slot
  constraints below still apply: a cross-part slot needs gold rules from two parts, a changed slot needs a changed rule.

## Scoping a question
You may restrict a question to a named aspect ("Does the exhaust comply with the routing and outlet-position
rules?") so that unrelated rule families (noise, other structures, driver equipment) cannot change the answer. State the
scope in the question text, and then give every fact that the rules in that scope depend on.

## Slot constraints
- `changed`: the gold rules must include a rule that appears directly in the changelog (the packet marks them).
- `cross_part`: the gold rules must come from at least two rulebook parts (the packet's rules do).
- `ns_hunt`: look for a **genuine** `not_specified` among the packet's rules (ambiguity, conflict, intent). If there is
  none, write a normal question and say so in `_notes.ns_found: false`. Five real ones beat ten forced ones; this is a
  ceiling, not a quota. A slot with a one-rule packet will usually come back `false`: that is the expected outcome.
  Never invent an ambiguity by leaving a fact out of the scenario; a missing fact is a defect, not a `not_specified`.

## Hunting for a genuine `not_specified` (hunt slots, batch 2)
A hunt slot's packet is a whole chapter, not a single rule. Read all of it, follow the cross-references with
`scripts/rule_cli.py`, and look for a place where the rules really do not settle a situation:
1. **Conflict:** two rules that both apply and point to different outcomes (name both).
2. **Judgement left to officials:** a requirement worded by degree or discretion (sufficient, adequate, appropriate,
   reasonable, deemed, as determined by, intent) where the scenario cannot say what the officials would accept.
3. **Unscoped or undefined term:** a rule with no stated subject, or a word the rulebook never defines, where both
   readings are defensible *after* you have read the heading, the neighbouring rules and the definitions.
4. **Explicit gap:** a case the rules themselves say needs an official interpretation (A 3.1.3-3.1.4, A 3.6).
An ambiguity that a heading, the sentence structure, a neighbouring rule or a definition resolves is **not** an
ambiguity: the author has already resolved two such cases to a definite verdict. Write the question so that its verdict
turns on that one point and on nothing else (all other facts stated, all other rules clearly satisfied or irrelevant).
For `not_specified`, `_notes.risky_reading` is the best argument for a definite verdict (allowed or not_allowed) and
why it fails. Expect a genuine case in perhaps half of the chapters. If you find none, write a normal question from
the chapter and set `_notes.ns_found: false`; that is a good outcome, a forced ambiguity is a defect. Choose the
cleanest ambiguity if you find several; tier 2 = one rule is unclear, tier 3 = rules conflict or must be combined,
tier 4 = a design scenario that hits it.

## Hard requirements (the gates in `scripts/check_drafts.py` enforce most of them)
1. **Complete scenarios.** The question plus scenario must state **every fact the applicable rules depend on**
   (dimensions, materials, fluids, vehicle class, event, ...). **Say it in words, never by implication:** if a rule needs
   a property (valid, government-issued, mounted outside the cockpit), write that property down. List them in `_notes.facts`: one entry per fact with the
   rule it matters for and the exact words of the question/scenario that state it. A verdict that would change with an
   unstated fact is a defect. State CV or EV whenever any applicable rule is class-specific.
2. **No rule ids** in the question or scenario (no "T 3.2.1", no "chapter EV 5").
3. **No copied wording.** Never copy eight or more consecutive words from a rule into the question, scenario or gold
   answer. Paraphrase. Tier 2-4 gold answers are one or two sentences of your own.
4. **Check the verdict against more than the packet.** Read the cross-references and neighbouring rules
   (`.venv/bin/python scripts/rule_cli.py get "<id>"`, `follow "<id>"`, `search "<words>" --bm25`). Another rule may
   change the verdict. `gold_rule_ids` are the leaf rule ids needed to justify the verdict, and no others.
5. **No figures, tables or formulas** as the basis of the answer. Do not rely on FAQs, the Event Handbook or earlier
   editions: only the PDF text.
6. **`_notes.risky_reading` (tiers 2-4, required).** The most plausible *other* verdict a careful reader could reach, and
   why it is wrong. If you cannot argue it wrong from the rule text, the question is not ready: fix the scenario, or make
   it a genuine `not_specified`, or drop it. A reading that depends on one word of a rule ("the segments" without "all")
   is an ambiguity, not a case for a definite verdict.
7. **`not_specified`:** `_notes.ambiguity` names the ambiguity, the conflicting rules or the intent question, and
   `gold_rule_ids` are the rules involved.

## Output
One JSON object per line, in the file you are told to write. Use the slot id exactly.
```
{"id": "b1-t3-05", "tier": 3, "question": "...", "scenario": "...", "gold_verdict": "allowed|not_allowed|not_specified|null",
 "gold_answer": "...", "accepted_answers": [], "gold_rule_ids": ["T 3.2.1"],
 "_notes": {"facts": [{"fact": "wall thickness", "rule_id": "T 3.2.1", "scenario_phrase": "wall thickness of 1.5 mm"}],
            "risky_reading": "the other verdict a careful reader might reach, and why it is wrong",
            "ambiguity": "only for not_specified", "ns_found": false, "remarks": "anything the reviewer should know"}}
```
`scenario` is null for a question that needs none (tier 1-3). Then run
`.venv/bin/python scripts/check_drafts.py <your file>` (it checks against `--packets data/drafting/packets_b1.jsonl` by
default) and fix every error until it passes.
