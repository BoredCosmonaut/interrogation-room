import json
import os
import re
from collections import Counter

FILES = [
    ("statements", "data/llm_pairs.raw.jsonl", "data/llm_pairs.jsonl"),
    ("evidence", "data/llm_evidence_pairs.raw.jsonl", "data/llm_evidence_pairs.jsonl"),
]

STOP = set("""a an the and or but if so to of in on at by for with from as is was were be been am are i me my
you your he him his she her it its we our they them their this that these those there here not no never
do did does done have has had just about around what who why how when where which all any some
one would could should can will may might must said say says know get got go went""".split())


def words(text):
    return set(re.findall(r"[a-zçğıöşü0-9']+", text.lower())) - STOP


def names(text):
    return set(re.findall(r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]+\b", text)) - {"I"}


def same_subject(row):
    return bool(names(row["a"]) & names(row["b"])) or len(words(row["a"]) & words(row["b"])) >= 2


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def key(r):
    return (r["a"], r["b"], r["label"])


def main():
    for kind, raw_path, kept_path in FILES:
        raw, kept = load(raw_path), load(kept_path)
        if raw is None or kept is None:
            print(f"\n[{kind}] missing {raw_path} or {kept_path}, skipping")
            continue
        kept_keys = {key(r) for r in kept}

        print(f"\n===== {kind}: {len(raw)} generated, {len(kept)} kept =====")
        print(f"{'':28}{'generated':>10}{'kept':>8}{'kept %':>9}")
        for label in ["lie", "ok"]:
            for same in [True, False]:
                group = [r for r in raw if r["label"] == label and same_subject(r) == same]
                survived = [r for r in group if key(r) in kept_keys]
                name = f"{label:4} {'same subject' if same else 'different subject'}"
                pct = len(survived) / len(group) if group else 0
                print(f"  {name:26}{len(group):10}{len(survived):8}{pct:9.0%}")

        kept_ok = [r for r in kept if r["label"] == "ok"]
        share = sum(same_subject(r) for r in kept_ok) / max(len(kept_ok), 1)
        print(f"\n  Of the kept 'ok' pairs, {share:.0%} are about the same subject as A.")

        dropped_same_ok = [r for r in raw if r["label"] == "ok" and same_subject(r) and key(r) not in kept_keys]
        print("  Dropped same-subject 'ok' pairs (did the judge get these right?):")
        for r in dropped_same_ok[:6]:
            print(f"    {r['a']}  ->  {r['b']}")


if __name__ == "__main__":
    main()