import json
import sys

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DETECTOR_DIR = "checkpoints/detector"
THRESHOLD = 0.5


def resolve(ref, case):
    """'E3' = evidence 3, 'C1' = connection 1, anything else is a plain statement."""
    if len(ref) <= 3 and ref[0] in "EC" and ref[1:].isdigit():
        items = case["evidence"] if ref[0] == "E" else case["connections"]
        item = items[int(ref[1:]) - 1]
        return item.get("fact", item["detail"])
    return ref


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "tests/referee_mert.json"
    with open(path, encoding="utf-8") as f:
        suite = json.load(f)
    with open(suite["case"], encoding="utf-8") as f:
        case = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(DETECTOR_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(DETECTOR_DIR).to(device).eval()

    results = {"lie": [0, 0], "ok": [0, 0]}
    failures = []
    print(f"\n{'score':>6}  {'want':4}  {'':4}  test")
    for t in suite["tests"]:
        a, b = resolve(t["a"], case), t["b"]
        inputs = tok(a, b, return_tensors="pt").to(device)
        with torch.no_grad():
            p = model(**inputs).logits.softmax(-1)[0, 1].item()
        got = "lie" if p >= THRESHOLD else "ok"
        passed = got == t["expect"]
        results[t["expect"]][0] += passed
        results[t["expect"]][1] += 1
        if not passed:
            failures.append(t)
        print(f"{p:6.2f}  {t['expect']:4}  {'PASS' if passed else 'FAIL'}  {t['a'] if len(t['a']) <= 3 else 'claim'} vs \"{b}\"  ({t['note']})")

    caught, lies = results["lie"]
    cleared, oks = results["ok"]
    print(f"\nLies caught:          {caught}/{lies}")
    print(f"Innocent lines clear: {cleared}/{oks}  (false accusations: {oks - cleared})")
    print(f"Total:                {caught + cleared}/{lies + oks}")


if __name__ == "__main__":
    main()