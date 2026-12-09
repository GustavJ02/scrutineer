# Drafting brief for new benchmark questions

You draft questions about the **Formula Student Rules 2027 v1.1** for a benchmark that compares single-agent and
multi-agent LLM setups. Each question is built from a *slot* (a line of a packets file) that fixes its tier and a few
constraints. A blind second labeler will answer your questions from the rulebook alone, and the author checks every
label, so a question whose answer you had to guess is worse than no question. Quality matters far more than speed.

## Verdict definitions (use exactly these)
- allowed: the rules explicitly permit it, or no rule forbids it and every applicable rule is satisfied
- not_allowed: a rule forbids it, or an applicable rule (or its intent, A 3.5.1) is violated
- not_specified: the rules themselves leave the deciding value, deadline, form or procedure to the Event Handbook or another document outside the rulebook (A 3.1.3-3.1.4) and do not state it, so the rules text cannot settle the case; ambiguous wording, conflicting rules and questions of intent are not this case: decide them with the reading the rules best support, as allowed or not_allowed
- not_applicable (tier 1 only; `gold_verdict` is null): the question asks for a value or fact (a lookup), not a yes/no judgement

**The trap:** "the rulebook does not mention it" is **not** `not_specified`. If no rule forbids a design and every
applicable rule is satisfied, the verdict is `allowed`. `not_specified` needs a *named deferral*: a rule that itself leaves the
deciding value, deadline, form or procedure to the Event Handbook (or another document outside the rulebook). Ambiguous
wording, conflicting rules and questions of intent are decided with the best-supported reading and labelled `allowed` or
`not_allowed`.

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
- `ns_hunt`: retired (batch 2 hunted for real ambiguities; none held up, see below). Draft a normal question. A missing fact in
  a scenario is a defect, never a `not_specified`.

## `not_specified` questions (deferral only)
`not_specified` is used only where the rulebook itself leaves the deciding value, deadline, form or procedure to the Event
Handbook (or another document outside the rulebook): the gold rule is that deferral rule (for example "the deadline specified in
the Event Handbook"), and the scenario states a case that only that value decides. Before drafting one, search the whole PDF to
confirm that no other rule states the value. Ambiguous wording, conflicting rules and questions of intent are **not**
`not_specified`: choose the reading the rules best support, label it `allowed` or `not_allowed`, and argue the other reading
wrong in `_notes.risky_reading`. (Batches 1-2 hunted for genuine ambiguities; the author resolved every candidate to a definite
verdict, so that hunt was retired. Batch 3 holds the deferral questions.)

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
   why it is wrong. If you cannot argue it wrong from the rule text, the question is not ready: fix the scenario or drop it.
   A reading that depends on one word of a rule ("the segments" without "all") is an ambiguity: decide it with the
   best-supported reading, or drop the question.
7. **`not_specified`:** `_notes.ambiguity` names the deferral (which rule leaves which value, form or procedure to the Event
   Handbook), and `gold_rule_ids` is that rule.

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
