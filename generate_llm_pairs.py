import argparse
import json
import os
import random
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
OUT_PATHS = {
    "statements": os.path.join("data", "llm_pairs.jsonl"),
    "evidence": os.path.join("data", "llm_evidence_pairs.jsonl"),
    "hard": os.path.join("data", "llm_hard_pairs.jsonl"),
    "hard_ev": os.path.join("data", "llm_hard_ev_pairs.jsonl"),
}
EVIDENCE_KINDS = ("evidence", "hard_ev")
BATCH_SIZE = 16
PAIRS_PER_CALL = 8

SETTINGS = [
    "a port warehouse", "a nightclub", "a hospital night shift", "a jewelry store", "a train station",
    "a construction site", "a hotel", "a university lab", "a car dealership", "a restaurant kitchen",
    "an office building", "a farm", "a gas station", "a museum", "a fishing boat", "a parking garage",
    "a bakery", "a factory", "a casino", "an apartment building", "a bus depot", "a pharmacy",
    "a football stadium", "a bank branch", "a shopping mall", "a ferry terminal", "a gym", "a school",
]
CRIMES = [
    "a stolen shipment", "a missing cash box", "a break-in", "a forged document", "a hit-and-run",
    "stolen medicine", "a missing laptop", "an assault in the parking lot", "a fire that was set on purpose",
    "bribery", "a stolen car", "a missing necklace", "sabotaged equipment", "a leaked secret",
    "smuggling", "a burglary", "embezzled money", "a stolen painting",
]
ROLES = [
    "a night guard", "a cleaner", "a manager", "a delivery driver", "a bartender", "a nurse", "a mechanic", "a student", "a cashier", "a cook", "an accountant", "a dock worker", "a taxi driver", "an intern", "a receptionist",
]
LIE_TYPES = [
    "claims not to know a person, then later reveals knowing them, referring to them only as 'he', 'she' or 'that guy'",
    "claims not to know a person, then later reveals a personal detail about them",
    "gives an alibi for a time, then later mentions doing something elsewhere at that time, without naming the alibi place",
    "claims never to have been somewhere, then later describes it from personal experience",
    "claims never to have touched or seen an object, then later describes handling it",
    "states a time for an event, then later gives a different time for the same event",
    "states an amount or number, then later gives a different one",
    "describes the order of events one way, then later in a conflicting order",
    "claims to have been alone, then later mentions someone who was with them",
    "claims to have no reason to be involved, then later mentions a motive, like money trouble or a grudge",
]
OK_TYPES = [
    "adds a detail that fits with the first statement",
    "talks about something unrelated to the first statement",
    "repeats the first statement in different words",
    "mentions a name or place from the first statement, but only as a question or deflection",
    "repeats hearsay, something they were told, that does not show personal knowledge",
    "gets angry or emotional without adding facts",
    "gives a detail that sounds suspicious but does NOT conflict with the first statement",
    "describes the time of the first statement in a way that is fully consistent with it",
]

EV_LIE_TYPES = [
    "the suspect denies being at a place where the evidence shows them",
    "the suspect gives a time that the evidence shows is wrong",
    "the suspect denies a phone call, message or payment that the records show",
    "the suspect claims they did a task that the log shows was not done",
    "the suspect claims they were alone, and the evidence shows someone with them, or the other way around",
    "the suspect denies touching or owning an object that the evidence ties to them",
    "the suspect claims nothing happened at a place where the evidence shows something happening",
    "the suspect claims they never left a place that the evidence shows them leaving",
]
EV_OK_HARD = ("the suspect mentions the SAME person, place or object as the fact, but says nothing that "
              "conflicts with it (for example: a car is registered to Sara Demir, and the suspect says they "
              "don't know Sara Demir)")
EV_OK_TYPES = [
    "the suspect explains the fact without denying it",
    "the suspect talks about a different time than the fact covers",
    "the suspect talks about an unrelated detail",
    "the suspect gives a vague answer that commits to nothing, like \"not that I remember\"",
    "the suspect admits part of what the fact shows",
    "the suspect describes something that fits together with the fact",
]

HARD_LIE_TYPES = [
    "b gives a different time or number for the SAME event or thing as a, and both cannot be right",
    "b shows the suspect knows or has met a person that a says they don't know",
    "b places the suspect somewhere else during the SAME moment that a describes",
    "b shows the suspect handled or saw the SAME object that a says they never touched or saw",
    "a shows direct contact (a call, message or meeting) with a person, and b says the suspect does not know that person",
]
HARD_OK_TYPES = [
    "b says the SAME thing as a in different words; approximate times that overlap count as the same (\"around 01:10\" and \"just after one\")",
    "b adds a detail about the SAME person, place or object that fits with a",
    "b explains why a happened, without denying a",
    "b admits a, or part of a",
    "b mentions a background fact about the SAME subject that fits with a (for example, when they moved somewhere, how long they have worked there)",
    "b says the suspect doesn't know a person who appears in a only as an owner, a name on a document or someone else's contact, not as someone in contact with the suspect",
    "b gives an opinion or feeling about the SAME subject, without new facts that conflict",
]
SAME_SUBJECT_RULE = """
Every pair must be about the SAME person, place, object or event: b must mention what a is about.
Lie or not must depend only on WHAT b says, never on the topic being the same.
"""

EV_GEN_PROMPT = """You are writing training data for a lie detector in a detective game.

Scenario: a suspect who works as {role} is being interrogated about {crime} at {setting}. Invent names, times and details.

The detective has evidence: records, logs, camera footage, phone records, receipts, badge readers, rosters.
Write {n} pairs: "a" is ONE fact the evidence shows, as a plain sentence. Write some facts in the suspect's
first person ("I got a call from Sara Demir's number at 01:05.") and some in third person
("Camera 2 shows a man in a red jacket at the loading dock at 23:40."). "b" is something the suspect says.

Write exactly {n_lie} pairs with label "lie": b cannot be true if fact a is true. Use these patterns:
{lie_list}

Write exactly {n_ok} pairs with label "ok": b can still be true even if fact a is true. Use these patterns:
{ok_list}
{extra}
Rules:
- Natural spoken English for b, like a real nervous suspect. 5 to 30 words per sentence.
- Vary vocabulary. Do not reuse sentences between pairs.
- Never write phone numbers, license plates or addresses that could be real. Refer to phone lines by a person's name or an ID like "line #A-17".
- Output ONLY one JSON object per line: {{"a": "...", "b": "...", "label": "lie"}} or {{"a": "...", "b": "...", "label": "ok"}}
"""

EV_JUDGE_PROMPT = """Fact A is established by evidence (records, cameras, logs). Statement B was said by a suspect in an interrogation.

A (fact): "{a}"
B (suspect): "{b}"

Does B contradict A? Answer YES only if B cannot be true when A is true.
Mentioning the same person, place or object is NOT enough for YES. Vague answers, questions and explanations are NO.
If one side shows direct contact with a person (a call, message or meeting) and the other side says the suspect does not know that person, answer YES.
Answer with one word: YES or NO."""

GEN_PROMPT = """You are writing training data for a lie detector in a detective game.

Scenario: a suspect who works as {role} is being interrogated about {crime} at {setting}. Invent names, times and details.

Write {n} pairs of statements made by the suspect: "a" is said earlier, "b" later in the same interrogation.

Write exactly {n_lie} pairs with label "lie": b contradicts a or reveals a was false. Use these patterns:
{lie_list}

Write exactly {n_ok} pairs with label "ok": b does NOT contradict a. Use these patterns:
{ok_list}
{extra}
Rules:
- Natural spoken English, like a real nervous suspect. 5 to 30 words per statement.
- The contradiction must be clear to a careful reader, but not stated openly. Never write "I lied".
- Vary vocabulary. Do not reuse sentences between pairs.
- Output ONLY one JSON object per line: {{"a": "...", "b": "...", "label": "lie"}} or {{"a": "...", "b": "...", "label": "ok"}}
"""

JUDGE_PROMPT = """A suspect in an interrogation said statement A earlier and statement B later. Both are about the same night and the same events.

A: "{a}"
B: "{b}"

Does B contradict A, or reveal that A was false? Answer YES only if both cannot reasonably be true at the same time.
Saying the same thing in other words, or adding a detail that fits, is NO.
If one side shows direct contact with a person (a call, message or meeting) and the other side says the suspect does not know that person, answer YES.
Answer with one word: YES or NO."""


def batched_generate(model, tok, prompts, max_new_tokens, temperature):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]
    inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=temperature > 0, temperature=temperature if temperature > 0 else None,
            top_p=0.95 if temperature > 0 else None, pad_token_id=tok.pad_token_id,
        )
    new = out[:, inputs["input_ids"].shape[1]:]
    return tok.batch_decode(new, skip_special_tokens=True)


def make_prompt(kind):
    n_lie = PAIRS_PER_CALL // 2
    n_ok = PAIRS_PER_CALL - n_lie
    extra = ""
    if kind == "evidence":
        lies = random.sample(EV_LIE_TYPES, n_lie)
        oks = [EV_OK_HARD] + random.sample(EV_OK_TYPES, n_ok - 1)
    elif kind == "statements":
        lies = random.sample(LIE_TYPES, n_lie)
        oks = random.sample(OK_TYPES, n_ok)
    else:
        lies = random.sample(HARD_LIE_TYPES, n_lie)
        oks = random.sample(HARD_OK_TYPES, n_ok)
        extra = SAME_SUBJECT_RULE
    template = EV_GEN_PROMPT if kind in EVIDENCE_KINDS else GEN_PROMPT
    return template.format(
        role=random.choice(ROLES), crime=random.choice(CRIMES), setting=random.choice(SETTINGS),
        n=PAIRS_PER_CALL, n_lie=n_lie, n_ok=n_ok, extra=extra,
        lie_list="\n".join(f"- {t}" for t in lies),
        ok_list="\n".join(f"- {t}" for t in oks),
    )


def parse_pairs(raw):
    pairs = []
    for line in raw.splitlines():
        m = re.search(r"\{.*\}", line)
        if not m:
            continue
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        a, b, label = str(obj.get("a", "")).strip(), str(obj.get("b", "")).strip(), obj.get("label")
        if label not in ("lie", "ok") or not a or not b or a == b:
            continue
        if not (3 <= len(a.split()) <= 40 and 3 <= len(b.split()) <= 40):
            continue
        pairs.append({"a": a, "b": b, "label": label})
    return pairs


def judge(model, tok, pairs, kind):
    template = EV_JUDGE_PROMPT if kind in EVIDENCE_KINDS else JUDGE_PROMPT
    prompts = [template.format(a=p["a"], b=p["b"]) for p in pairs]
    answers = []
    for i in range(0, len(prompts), BATCH_SIZE):
        answers += batched_generate(model, tok, prompts[i:i + BATCH_SIZE], max_new_tokens=3, temperature=0)
    return ["YES" in a.upper() for a in answers]


def count_existing(out_path):
    if not os.path.exists(out_path):
        return 0, 0
    with open(out_path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return len(rows), max((r["scenario"] for r in rows), default=-1) + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=5000, help="how many verified pairs to end up with")
    parser.add_argument("--kind", choices=list(OUT_PATHS), default="statements",
                        help="statements / evidence, or hard / hard_ev: every pair about the same subject")
    args = parser.parse_args()
    out_path = OUT_PATHS[args.kind]

    os.makedirs("data", exist_ok=True)
    have, next_scenario = count_existing(out_path)
    print(f"[{args.kind}] {have} pairs already in {out_path}, target {args.target}")
    if have >= args.target:
        return

    print(f"Loading {MODEL_ID} ...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    stats = {"generated": 0, "kept": 0}
    while have < args.target:
        raws = batched_generate(model, tok, [make_prompt(args.kind) for _ in range(BATCH_SIZE)],
                                max_new_tokens=1200, temperature=0.9)

        batch = []
        for raw in raws:
            for p in parse_pairs(raw):
                p["scenario"] = next_scenario
                batch.append(p)
            next_scenario += 1
        if not batch:
            continue

        verdicts = judge(model, tok, batch, args.kind)
        kept = [p for p, says_lie in zip(batch, verdicts) if says_lie == (p["label"] == "lie")]

        with open(out_path, "a", encoding="utf-8") as f:
            for p in kept:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        torch.cuda.empty_cache()
        stats["generated"] += len(batch)
        stats["kept"] += len(kept)
        have += len(kept)
        n_lie = sum(p["label"] == "lie" for p in kept)
        print(f"  +{len(kept)}/{len(batch)} kept ({n_lie} lies)  total {have}/{args.target}  "
              f"judge agreement so far {stats['kept'] / stats['generated']:.0%}")

    print(f"\nDone. {have} pairs in {out_path}")
    with open(out_path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    for r in random.sample(rows, min(8, len(rows))):
        print(f"  [{r['label']}] {r['a']}  ->  {r['b']}")


if __name__ == "__main__":
    main()