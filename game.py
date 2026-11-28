import json
import os
import re
import sys
from datetime import datetime

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification

SUSPECT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DETECTOR_DIR = "checkpoints/detector"
LOG_PATH = os.path.join("data", "playlog.jsonl")

THRESHOLD = 0.6
STRIKES_TO_WIN = 3
MISTAKES_TO_LOSE = 3


def load_case(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_claims(text):
    sentences = re.split(r"(?<=[.!?])[\"”']?\s+", text.strip())
    claims = []
    for s in sentences:
        s = s.strip().strip('"“”').strip()
        if s.endswith("?") or len(s.split()) < 3:
            continue
        claims.append(s)
    return claims


def clean_reply(text):
    text = re.sub(r"^\w+:\s*", "", text.strip())
    text = re.sub(r"\[[^\]]*\]|\*[^*]*\*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_number(command, limit):
    numbers = re.findall(r"\d+", command)
    if len(numbers) != 1 or not 1 <= int(numbers[0]) <= limit:
        return None
    return int(numbers[0])


def parse_objection(command, n_claims):
    numbers = re.findall(r"\d+", command)
    if len(numbers) != 2:
        return None, "Usage: /objection <claim> <claim>, for example /objection 2 5"
    i, j = sorted(int(n) for n in numbers)
    if i == j:
        return None, "Pick two different claims."
    if i < 1 or j > n_claims:
        return None, f"Claims go from 1 to {n_claims}."
    return (i, j), None


class Suspect:
    def __init__(self, case):
        print(f"Loading suspect model {SUSPECT_MODEL} ...")
        self.tok = AutoTokenizer.from_pretrained(SUSPECT_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(
            SUSPECT_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
        self.model.eval()
        self.history = [{"role": "system", "content": case["persona"]}]

    def say(self, message):
        self.history.append({"role": "user", "content": message})
        inputs = self.tok.apply_chat_template(
            self.history, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=150, do_sample=True, temperature=0.8)
        reply = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        reply = clean_reply(reply)
        self.history.append({"role": "assistant", "content": reply})
        return reply


class Detector:
    def __init__(self):
        print(f"Loading detector from {DETECTOR_DIR} ...")
        self.tok = AutoTokenizer.from_pretrained(DETECTOR_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(DETECTOR_DIR)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def score(self, a, b):
        inputs = self.tok(a, b, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            return self.model(**inputs).logits.softmax(-1)[0, 1].item()


def log(entry):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    entry["time"] = datetime.now().isoformat(timespec="seconds")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def show_evidence(evidence):
    print("\n--- Evidence ---")
    for n, e in enumerate(evidence, 1):
        print(f"  E{n}. {e['name']}: {e['detail']}")
    print()


def record_reply(name, reply, claims):
    print(f"\n{name}: {reply}")
    for c in split_claims(reply):
        claims.append(c)
        print(f"  [{len(claims)}] {c}")
    print()


def show_claims(claims):
    print("\n--- Statements on record ---")
    for n, c in enumerate(claims, 1):
        print(f"  [{n}] {c}")
    print()


def ask_feedback(a, b, p, verdict):
    answer = input("  Was the referee right? (y / n / Enter to skip): ").strip().lower()
    if answer in ("y", "n"):
        is_lie = verdict if answer == "y" else not verdict
        log({"type": "feedback", "a": a, "b": b, "score": round(p, 3),
             "model_said_lie": verdict, "label": "lie" if is_lie else "ok"})


def main():
    case = load_case(sys.argv[1] if len(sys.argv) > 1 else os.path.join("cases", "mert.json"))
    suspect = Suspect(case)
    detector = Detector()
    name = case["name"]

    claims, strikes, mistakes = [], 0, 0
    caught = set()
    print("\n" + "=" * 60)
    print(case["intro"])
    print("=" * 60)
    evidence = case.get("evidence", [])
    show_evidence(evidence)
    print("Ask questions in plain text.")
    print("  /evidence            show the evidence again")
    print("  /present 3           confront the suspect with evidence E3")
    print("  /claims              list everything the suspect has said")
    print("  /objection 2 5       claim 2 and claim 5 contradict each other")
    print("  /quit                stop")
    print(f"Catch {STRIKES_TO_WIN} contradictions to break him. {MISTAKES_TO_LOSE} wrong objections and he walks.\n")

    while True:
        command = input("Detective: ").strip()
        if not command:
            continue
        if command == "/quit":
            break
        if command == "/claims":
            show_claims(claims)
            continue
        if command == "/evidence":
            show_evidence(evidence)
            continue
        if command.startswith("/present"):
            n = parse_number(command, len(evidence))
            if n is None:
                print(f"  Usage: /present <number>, evidence goes from 1 to {len(evidence)}")
                continue
            e = evidence[n - 1]
            print(f"\n  You slide the {e['name']} across the table.")
            note = (f"[Narrator: the detective shows you evidence. {e['name']}: {e['detail']} "
                    f"React to it in character and try to explain it away.]")
            record_reply(name, suspect.say(note), claims)
            continue

        if command.startswith("/objection"):
            pair, error = parse_objection(command, len(claims))
            if error:
                print(f"  {error}")
                continue
            i, j = pair
            if pair in caught:
                print("  You already caught that one. Find a new contradiction.")
                continue
            a, b = claims[i - 1], claims[j - 1]
            p = detector.score(a, b)
            verdict = p >= THRESHOLD
            print(f"\n  [{i}] {a}\n  [{j}] {b}")

            if verdict:
                strikes += 1
                caught.add(pair)
                print(f"  OBJECTION SUSTAINED ({p:.2f}). Strikes: {strikes}/{STRIKES_TO_WIN}")
                note = (f"[Narrator: the detective caught you contradicting yourself. You said \"{a}\" "
                        f"and later \"{b}\". React to being caught: get defensive and try to explain it away.]")
            else:
                mistakes += 1
                print(f"  OBJECTION OVERRULED ({p:.2f}). Wrong objections: {mistakes}/{MISTAKES_TO_LOSE}")
                note = (f"[Narrator: the detective wrongly accused you of contradicting yourself between \"{a}\" "
                        f"and \"{b}\". Act relieved and smug.]")

            log({"type": "objection", "a": a, "b": b, "score": round(p, 3), "sustained": verdict})
            ask_feedback(a, b, p, verdict)

            if strikes >= STRIKES_TO_WIN:
                note = (f"[Narrator: you are broken. Confess now, in character, in 3 to 5 sentences. "
                        f"Tell exactly this truth and nothing invented: {case['truth']}]")
                print(f"\n{name}: {suspect.say(note)}")
                print("\n*** CASE CLOSED. You broke the suspect. ***")
                break
            if mistakes >= MISTAKES_TO_LOSE:
                print(f"\n{name}: {suspect.say('[Narrator: the detective has run out of credibility. Your lawyer arrives and you leave. Say one last line.]')}")
                print("\n*** CASE LOST. The suspect walks free. ***")
                break

            print(f"\n{name}: {suspect.say(note)}\n")
            continue

        record_reply(name, suspect.say(command), claims)

    log({"type": "game_end", "strikes": strikes, "mistakes": mistakes, "claims": claims})


if __name__ == "__main__":
    main()