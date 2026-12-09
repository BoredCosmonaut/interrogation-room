import argparse
"""
generate_data.py
Builds a synthetic dataset of "knowledge contradiction" pairs for the
Interrogation Room contradiction detector.

Each example is a pair of statements from the same suspect:
    statement_a: an earlier claim (usually a denial)
    statement_b: a later claim
    label:       1 = contradiction, 0 = no contradiction

Output: data/train.jsonl, data/val.jsonl, data/test.jsonl
"""

import json
import os
import random

random.seed(42)


FILLERS = {
    "train": {
        "person": ["Alex", "Sarah", "Michael", "Emma", "David", "Olivia", "James",
                   "Sophia", "Daniel", "Grace", "Ryan", "Chloe", "Nathan", "Lucy"],
        "place": ["the warehouse", "the parking lot", "the loading dock", "the bar",
                  "the train station", "the old factory", "the gas station",
                  "the back alley", "the harbor", "the motel"],
        "object": ["the red van", "the briefcase", "the black jacket", "the phone",
                   "the toolbox", "the envelope", "the keys", "the laptop"],
        "alibi": ["my post", "the guard booth", "my apartment", "the office",
                  "my parents' house", "the front gate", "the control room", "my cousin's place"],
    },
    "val": {
        "person": ["Thomas", "Hannah", "Lucas", "Mia", "Ethan"],
        "place": ["the pier", "the garage", "the diner", "the bridge"],
        "object": ["the backpack", "the white truck", "the wallet", "the camera"],
        "alibi": ["the security desk", "my flat", "the night shop"],
    },
    "test": {
        "person": ["Victor", "Julia", "Oscar", "Nora", "Felix"],
        "place": ["the casino", "the rooftop", "the storage unit", "the bus depot"],
        "object": ["the suitcase", "the green sedan", "the receipt", "the radio"],
        "alibi": ["the watchtower", "my brother's house", "the reception desk"],
    },
}


TEMPLATES = {
    "person": {
        "denials": [
            "I've never heard of {x}.",
            "I don't know anyone named {x}.",
            "I have no idea who {x} is.",
            "I've never met {x} in my life.",
            "That name, {x}, means nothing to me.",
        ],
        "reveals": [
            "{x} wouldn't do something like that.",
            "{x} lives far from here.",
            "{x} always drinks too much on weekends.",
            "I lent {x} some money last year.",
            "{x} and I used to play cards together.",
            "{x} has a bad temper, everyone knows that.",
            "{x} called me last night.",
            "I saw {x} at the bar on Friday.",
        ],
        "safe": [
            "Who is {x}?",
            "Why do you keep asking me about {x}?",
            "You mentioned {x} earlier, but I still don't know them.",
            "Someone named {x} was in the news, I think.",
            "If {x} said something about me, they're lying.",
            "I've never spoken to {x}.",
        ],
    },
    "place": {
        "denials": [
            "I wasn't anywhere near {x} that night.",
            "I've never been to {x}.",
            "I don't even know where {x} is.",
            "I didn't go to {x}.",
        ],
        "reveals": [
            "The lights at {x} were off when I got there.",
            "It was freezing at {x} that night.",
            "I parked right in front of {x}.",
            "The back door of {x} was unlocked.",
            "I only stayed at {x} for ten minutes.",
            "There was nobody else at {x} when I arrived.",
        ],
        "safe": [
            "Where exactly is {x}?",
            "I've heard {x} is a rough area.",
            "I was home all night, not at {x}.",
            "Why would I go to {x}?",
            "Plenty of people go to {x}, it doesn't mean anything.",
        ],
    },
    "object": {
        "denials": [
            "I never saw {x}.",
            "I don't know anything about {x}.",
            "I've never touched {x}.",
            "{x}? I have no idea what you're talking about.",
        ],
        "reveals": [
            "{x} was already scratched when I found it.",
            "I put {x} back where it was.",
            "{x} was heavier than it looked.",
            "I only held {x} for a second.",
            "Someone else must have moved {x} after I left it.",
        ],
        "safe": [
            "What's so important about {x}?",
            "You'll have to show me {x}, I've never seen it.",
            "If my fingerprints are on {x}, someone planted them.",
            "Is {x} even connected to this case?",
        ],
    },
    "alibi": {
        "denials": [
            "I was at {x} the whole night.",
            "I never left {x} until morning.",
            "I was at {x} from ten until six.",
            "Ask anyone, I stayed at {x} all night.",
            "I didn't go anywhere, I was at {x}.",
        ],
        "reveals": [
            "I stepped out of {x} for a while around one.",
            "I got back to {x} a little after two.",
            "When I left {x} the streets were empty.",
            "I wasn't at {x} the whole time, I went to get food.",
            "Someone else covered for me at {x} for an hour.",
            "I only got to {x} around midnight.",
            "By the time I returned to {x} it had started raining.",
        ],
        "safe": [
            "The night at {x} was quiet, nothing happened.",
            "It gets cold at {x} after midnight.",
            "I watched a movie on my phone at {x}.",
            "Nobody came by {x} all night.",
            "I made tea at {x} around three.",
            "I was bored out of my mind at {x}.",
            "The lights at {x} flickered a couple of times.",
        ],
    },
}


_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = _HERE if os.path.basename(_HERE) == "data" else os.path.join(_HERE, "data")
AUGMENTED_PATH = os.path.join(DATA_DIR, "templates_augmented.json")

K_PER_DENIAL = 6


def load_templates():
    if os.path.exists(AUGMENTED_PATH):
        with open(AUGMENTED_PATH, encoding="utf-8") as f:
            augmented = json.load(f)
        print(f"Using augmented templates from {AUGMENTED_PATH}")
        for kind in TEMPLATES:
            if kind not in augmented:
                print(f"  ({kind} not augmented yet, using built-in templates)")
                augmented[kind] = TEMPLATES[kind]
        return augmented
    print("Using built-in templates (run paraphrase.py to augment)")
    return TEMPLATES


def split_templates(templates):
    rng = random.Random(123)
    splits = {"train": {}, "val": {}, "test": {}}
    for kind, roles in templates.items():
        for s in splits.values():
            s[kind] = {}
        for role, items in roles.items():
            items = items[:]
            rng.shuffle(items)
            n = len(items)
            n_test = max(1, round(0.15 * n))
            n_val = max(1, round(0.15 * n))
            splits["test"][kind][role] = items[:n_test]
            splits["val"][kind][role] = items[n_test:n_test + n_val]
            splits["train"][kind][role] = items[n_test + n_val:]
    return splits


LLM_PAIR_FILES = [
    ("llm", os.path.join(DATA_DIR, "llm_pairs.jsonl")),
    ("ev", os.path.join(DATA_DIR, "llm_evidence_pairs.jsonl")),
    ("hard", os.path.join(DATA_DIR, "llm_hard_pairs.jsonl")),
    ("hard_ev", os.path.join(DATA_DIR, "llm_hard_ev_pairs.jsonl")),
]


def load_llm_pairs(prefix, path):
    splits = {"train": [], "val": [], "test": []}
    if not os.path.exists(path):
        return splits
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    for r in rows:
        bucket = random.Random(f"{prefix}-{r['scenario']}").random()
        split = "train" if bucket < 0.8 else "val" if bucket < 0.9 else "test"
        label = 1 if r["label"] == "lie" else 0
        splits[split].append(make_example(r["a"], r["b"], label, prefix, f"{prefix}_{r['label']}"))
    print(f"Using {len(rows)} pairs from {path}")
    return splits


def pick(items, k):
    return random.sample(items, min(k, len(items)))


def make_pairs(split_name, split_templates_):
    fillers = FILLERS[split_name]
    examples = []

    for kind, templates in split_templates_.items():
        if not all(templates[r] for r in ("denials", "reveals", "safe")):
            print(f"  warning: {split_name}/{kind} has an empty template list, skipping it")
            continue
        values = fillers[kind]

        for x in values:
            for denial in templates["denials"]:
                a = denial.format(x=x)

                for reveal in pick(templates["reveals"], K_PER_DENIAL):
                    examples.append(make_example(a, reveal.format(x=x), 1, kind, "reveal"))

                for safe in pick(templates["safe"], K_PER_DENIAL):
                    examples.append(make_example(a, safe.format(x=x), 0, kind, "safe"))

                if kind != "alibi":
                    other = random.choice([v for v in values if v != x])
                    reveal = random.choice(templates["reveals"])
                    examples.append(make_example(a, reveal.format(x=other), 0, kind, "other_entity"))

                role = random.choice(["reveals", "safe"])
                other_kinds = [k for k in split_templates_
                               if k != kind and {k, kind} != {"alibi", "place"} and split_templates_[k][role]]
                if other_kinds:
                    ok = random.choice(other_kinds)
                    line = random.choice(split_templates_[ok][role])
                    examples.append(make_example(a, line.format(x=random.choice(fillers[ok])), 0, kind, "unrelated"))

                others = [d for d in templates["denials"] if d != denial]
                if others:
                    examples.append(make_example(a, random.choice(others).format(x=x), 0, kind, "consistent"))

    return examples


def make_example(a, b, label, kind, pair_type):
    a = a[0].upper() + a[1:]
    b = b[0].upper() + b[1:]
    return {
        "statement_a": a,
        "statement_b": b,
        "label": label,
        "kind": kind,
        "pair_type": pair_type,
    }


def balance(examples):
    pos = [e for e in examples if e["label"] == 1]
    neg = [e for e in examples if e["label"] == 0]
    n = min(len(pos), len(neg))
    out = random.sample(pos, n) + random.sample(neg, n)
    random.shuffle(out)
    return out


def save_jsonl(examples, path):
    with open(path, "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def main():
    out_dir = DATA_DIR
    os.makedirs(out_dir, exist_ok=True)
    splits = split_templates(load_templates())
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", nargs="*", default=[], choices=[p for p, _ in LLM_PAIR_FILES],
                        help="leave out LLM pair files, e.g. --skip ev")
    parser.add_argument("--template-share", type=float, default=1.0,
                        help="fraction of template examples kept in TRAIN (0 = none, 1 = all); val/test unchanged")
    args = parser.parse_args()
    if args.template_share < 1.0:
        print(f"Keeping {args.template_share:.0%} of template examples in train")
    if args.skip:
        print(f"Leaving out: {', '.join(args.skip)}")
    loaded = [load_llm_pairs(prefix, path) for prefix, path in LLM_PAIR_FILES if prefix not in args.skip]

    for split in ["train", "val", "test"]:
        examples = balance(make_pairs(split, splits[split]))
        if split == "train" and args.template_share < 1.0:
            examples = balance(random.sample(examples, int(len(examples) * args.template_share)))
        n_templates = len(examples)
        for llm in loaded:
            examples += balance(llm[split])
        random.shuffle(examples)
        save_jsonl(examples, os.path.join(out_dir, f"{split}.jsonl"))

        n_pos = sum(e["label"] for e in examples)
        print(f"{split:5s}: {len(examples):6d} examples ({n_pos} contradictions, {n_templates} from templates)")

    print("\nSample:")
    for e in random.sample(examples, 5):
        print(f"  [{e['label']}] {e['statement_a']}  ->  {e['statement_b']}   ({e['pair_type']})")


if __name__ == "__main__":
    main()