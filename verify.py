import json
import os
import shutil
import sys

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

BATCH_SIZE = 16

DATA_DIR = "data"
PAIR_FILES = [
    ("statements", os.path.join(DATA_DIR, "llm_pairs.jsonl"), os.path.join(DATA_DIR, "llm_pairs.raw.jsonl")),
    ("evidence", os.path.join(DATA_DIR, "llm_evidence_pairs.jsonl"), os.path.join(DATA_DIR, "llm_evidence_pairs.raw.jsonl")),
    ("hard", os.path.join(DATA_DIR, "llm_hard_pairs.jsonl"), os.path.join(DATA_DIR, "llm_hard_pairs.raw.jsonl")),
    ("hard_ev", os.path.join(DATA_DIR, "llm_hard_ev_pairs.jsonl"), os.path.join(DATA_DIR, "llm_hard_ev_pairs.raw.jsonl")),
]
EVIDENCE_KINDS = ("evidence", "hard_ev")
TEMPLATES_PATH = os.path.join(DATA_DIR, "templates_augmented.json")
TEMPLATES_RAW = os.path.join(DATA_DIR, "templates_augmented.raw.json")

CANONICAL = {
    "person": ("I've never heard of {x}, I don't know who that is.", "Daniel"),
    "place": ("I've never been to {x} in my life.", "the warehouse"),
    "object": ("I've never seen or touched {x}.", "the briefcase"),
    "alibi": ("I was at {x} the whole night and never left.", "my post"),
}

JUDGE_PROMPT = """You are checking labels for a lie-detection dataset.

A suspect in an interrogation said statement A earlier and statement B later, about the same events.

A: "{a}"
B: "{b}"

Answer YES only if ALL of these are true:
- B is said by the suspect about themselves or what they know. Not words of the detective.
- B is a statement, not a question.
- A and B cannot both be true, or B shows the suspect knows something that A denied knowing.

Answer NO if B is a question, hearsay ("I heard", "someone told me"), a guess about other people, an extra detail that fits with A, or anything that could still be true together with A.
Saying the same thing as A in other words is NO.
If one side shows direct contact with a person (a call, message or meeting) and the other side says the suspect does not know that person, answer YES.

Answer with one word: YES or NO."""

EV_JUDGE_PROMPT = """You are checking labels for a lie-detection dataset.

Fact A is established by evidence (records, cameras, logs). Statement B was said by a suspect in an interrogation.

A (fact): "{a}"
B (suspect): "{b}"

Answer YES only if B cannot be true when A is true.

Answer NO if B is a question, a vague answer ("not that I remember"), hearsay, about a different time or thing,
an explanation of A, or anything that could still be true together with A.
Mentioning the same person, place or object as A is NOT enough for YES.
If one side shows direct contact with a person (a call, message or meeting) and the other side says the suspect does not know that person, answer YES.

Answer with one word: YES or NO."""


def pick_setup():
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    name = torch.cuda.get_device_name(0)
    if gb >= 70:
        return "Qwen/Qwen2.5-32B-Instruct", False, 16, f"{name} ({gb:.0f} GB): 32B in bf16"
    if gb >= 22:
        return "Qwen/Qwen2.5-32B-Instruct", True, 4, f"{name} ({gb:.0f} GB): 32B in 4-bit"
    return "Qwen/Qwen2.5-14B-Instruct", True, 4, f"{name} ({gb:.0f} GB): 14B in 4-bit"


def load_model():
    global BATCH_SIZE
    model_id, four_bit, BATCH_SIZE, desc = pick_setup()
    print(f"Judge: {desc}")
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if four_bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    yes_id = tok.encode("YES", add_special_tokens=False)[0]
    no_id = tok.encode("NO", add_special_tokens=False)[0]
    return tok, model, yes_id, no_id


def judge(tok, model, yes_id, no_id, pairs, template=JUDGE_PROMPT):
    verdicts = []
    for i in range(0, len(pairs), BATCH_SIZE):
        chunk = pairs[i:i + BATCH_SIZE]
        texts = [tok.apply_chat_template(
            [{"role": "user", "content": template.format(a=a, b=b)}],
            tokenize=False, add_generation_prompt=True) for a, b in chunk]
        inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits[:, -1, :]
        verdicts += (logits[:, yes_id] > logits[:, no_id]).tolist()
        print(f"\r  judged {min(i + BATCH_SIZE, len(pairs))}/{len(pairs)}", end="")
    print()
    return verdicts


def backup(path, raw_path):
    if not os.path.exists(raw_path):
        shutil.copy(path, raw_path)
        print(f"Backed up {path} -> {raw_path}")


def verify_pairs(tok, model, yes_id, no_id, kind, path, raw_path):
    if not os.path.exists(path):
        print(f"No {path}, skipping {kind} pairs")
        return
    backup(path, raw_path)
    with open(raw_path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    template = EV_JUDGE_PROMPT if kind in EVIDENCE_KINDS else JUDGE_PROMPT
    print(f"\nVerifying {len(rows)} {kind} pairs")
    verdicts = judge(tok, model, yes_id, no_id, [(r["a"], r["b"]) for r in rows], template)
    kept = [r for r, says_lie in zip(rows, verdicts) if says_lie == (r["label"] == "lie")]
    dropped = [r for r, says_lie in zip(rows, verdicts) if says_lie != (r["label"] == "lie")]

    with open(path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for label in ["lie", "ok"]:
        total = sum(r["label"] == label for r in rows)
        left = sum(r["label"] == label for r in kept)
        print(f"  {label}: kept {left}/{total}")
    print("  Some dropped pairs:")
    for r in dropped[:6]:
        print(f"    [{r['label']}] {r['a']}  ->  {r['b']}")


def verify_templates(tok, model, yes_id, no_id):
    if not os.path.exists(TEMPLATES_PATH):
        print(f"No {TEMPLATES_PATH}, skipping templates")
        return
    backup(TEMPLATES_PATH, TEMPLATES_RAW)
    with open(TEMPLATES_RAW, encoding="utf-8") as f:
        templates = json.load(f)

    with open(TEMPLATES_PATH, encoding="utf-8") as f:
        current = json.load(f)
    new_kinds = [k for k in current if k not in templates]
    if new_kinds:
        for k in new_kinds:
            templates[k] = current[k]
        with open(TEMPLATES_RAW, "w", encoding="utf-8") as f:
            json.dump(templates, f, indent=2, ensure_ascii=False)
        print(f"Added new kinds to {TEMPLATES_RAW}: {', '.join(new_kinds)}")

    for kind, roles in templates.items():
        if kind not in CANONICAL:
            continue
        a_template, filler = CANONICAL[kind]
        a = a_template.format(x=filler)
        for role, want_lie in [("reveals", True), ("safe", False)]:
            lines = roles[role]
            print(f"\nVerifying {kind}/{role} ({len(lines)} lines)")
            verdicts = judge(tok, model, yes_id, no_id, [(a, l.format(x=filler)) for l in lines])
            kept = [l for l, says_lie in zip(lines, verdicts) if says_lie == want_lie]
            dropped = [l for l, says_lie in zip(lines, verdicts) if says_lie != want_lie]
            roles[role] = kept
            print(f"  kept {len(kept)}/{len(lines)}")
            for l in dropped[:4]:
                print(f"    dropped: {l}")

    with open(TEMPLATES_PATH, "w", encoding="utf-8") as f:
        json.dump(templates, f, indent=2, ensure_ascii=False)


def main():
    parts = sys.argv[1:] or ["templates"] + [k for k, _, _ in PAIR_FILES]
    print(f"Verifying: {', '.join(parts)}")
    tok, model, yes_id, no_id = load_model()
    if "templates" in parts:
        verify_templates(tok, model, yes_id, no_id)
    for kind, path, raw_path in PAIR_FILES:
        if kind in parts:
            verify_pairs(tok, model, yes_id, no_id, kind, path, raw_path)
    print("\nDone. Originals are kept as *.raw.* files; run this again any time, it always starts from them.")


if __name__ == "__main__":
    main()