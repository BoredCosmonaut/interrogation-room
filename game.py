import json
import os
import re
import sys
from datetime import datetime

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, BitsAndBytesConfig

DETECTOR_DIR = "checkpoints/detector"
LOG_PATH = os.path.join("data", "playlog.jsonl")

THRESHOLD = 0.5
STRIKES_TO_WIN = 3
MISTAKES_TO_LOSE = 3
CONTEXT_TURNS = 3

COMMANDS = ["/evidence", "/present", "/claims", "/objection", "/quit"]

REWRITE_PROMPT = """Rewrite each statement so it can be understood on its own, without the conversation.

Replace vague words like he, she, him, it, they, that, there, the area, the name, that guy, the truck
with the exact person, place, thing or time they refer to, using the conversation below.
If a statement answers a question about a specific time, place or person, add that time, place or person
to the statement (for example "I was doing my rounds" answering "where were you at 01:00?" becomes
"I was doing my rounds at 01:00").
Keep the speaker's "I". Do not add new facts, do not change the meaning, do not correct lies.
If a statement is already clear on its own, copy it unchanged.

Conversation so far:
{context}

Statements:
{statements}

Answer with exactly {n} lines, numbered the same way, and nothing else."""


def pick_suspect_model():
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    if gb >= 20:
        return "Qwen/Qwen2.5-7B-Instruct", False, gb
    try:
        import bitsandbytes
        return "Qwen/Qwen2.5-7B-Instruct", True, gb
    except ImportError:
        return "Qwen/Qwen2.5-3B-Instruct", False, gb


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


def parse_numbered_lines(text, n):
    lines = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)[\.\)]\s*(.+)", line)
        if m:
            lines[int(m.group(1))] = m.group(2).strip().strip('"')
    if sorted(lines) != list(range(1, n + 1)):
        return None
    return [lines[i] for i in range(1, n + 1)]


def parse_numbers(command, limit):
    numbers = [int(n) for n in re.findall(r"\d+", command)]
    if not 1 <= len(numbers) <= 2 or len(set(numbers)) != len(numbers):
        return None
    if not all(1 <= n <= limit for n in numbers):
        return None
    return numbers


def parse_objection(command, n_claims, n_evidence):
    refs = re.findall(r"\b([Ee]?)(\d+)\b", command.split(maxsplit=1)[1] if " " in command else "")
    if len(refs) != 2:
        return None, "Usage: /objection 2 5 (two claims) or /objection E2 5 (evidence vs claim)"
    parsed = []
    for prefix, num in refs:
        kind, idx = ("E" if prefix else "C"), int(num)
        limit = n_evidence if kind == "E" else n_claims
        if not 1 <= idx <= limit:
            what = "Evidence goes from E1" if kind == "E" else "Claims go from 1"
            return None, f"{what} to {'E' if kind == 'E' else ''}{limit}."
        parsed.append((kind, idx))
    if parsed[0] == parsed[1]:
        return None, "Pick two different things."
    if parsed[0][0] == "E" and parsed[1][0] == "E":
        return None, "At least one side has to be something the suspect said."
    parsed.sort(key=lambda r: (r[0] != "E", r[1]))
    return tuple(parsed), None


def label(ref):
    kind, idx = ref
    return f"E{idx}" if kind == "E" else f"[{idx}]"


def half_dtype():
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


class LLM:
    def __init__(self):
        model_id, four_bit, gb = pick_suspect_model()
        print(f"GPU memory: {gb:.0f} GB -> model {model_id}{' in 4-bit' if four_bit else ''}")
        if gb < 20 and not four_bit:
            print("  (run !pip install bitsandbytes to use the better 7B model on this GPU)")
        print("Loading, this takes 1-3 minutes ...")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if four_bit:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=half_dtype())
            self.model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant, device_map="auto")
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=half_dtype(), device_map="auto")
        self.model.eval()

    def generate(self, messages, temperature, max_new_tokens):
        inputs = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=temperature > 0, temperature=temperature if temperature > 0 else None,
                top_p=None, top_k=None)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class Suspect:
    def __init__(self, case, llm):
        self.llm = llm
        self.history = [{"role": "system", "content": case["persona"]}]

    def _generate(self, messages, temperature, max_new_tokens):
        return self.llm.generate(messages, temperature, max_new_tokens)

    def say(self, message, max_new_tokens=150):
        self.history.append({"role": "user", "content": message})
        reply = ""
        for _ in range(2):
            raw = self._generate(self.history, temperature=0.8, max_new_tokens=max_new_tokens)
            reply = clean_reply(raw)
            if reply:
                break
        if not reply:
            reply = re.sub(r"\*[^*]*\*", "", raw)
            reply = re.sub(r"\s+", " ", reply.replace("[", "").replace("]", "")).strip()
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def standalone(self, context, sentences):
        if not sentences:
            return []
        prompt = REWRITE_PROMPT.format(
            context="\n".join(context),
            statements="\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1)),
            n=len(sentences))
        raw = self._generate([{"role": "user", "content": prompt}], temperature=0, max_new_tokens=300)
        return parse_numbered_lines(raw, len(sentences)) or sentences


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


def show_claims(claims):
    print("\n--- Statements on record (as the referee reads them) ---")
    for n, c in enumerate(claims, 1):
        print(f"  [{n}] {c['standalone']}")
    print()


def ask_feedback(a, b, p, verdict):
    answer = input("  Was the referee right? (y / n / Enter to skip): ").strip().lower()
    if answer in ("y", "n"):
        is_lie = verdict if answer == "y" else not verdict
        log({"type": "feedback", "a": a, "b": b, "score": round(p, 3),
             "model_said_lie": verdict, "label": "lie" if is_lie else "ok"})


class Game:
    def __init__(self, case, llm, detector):
        self.case = case
        self.name = case["name"]
        self.evidence = list(case.get("evidence", []))
        self.connections = [dict(c) for c in case.get("connections", [])]
        self.strikes_to_win = case.get("strikes_to_win", STRIKES_TO_WIN)
        self.mistakes_to_lose = case.get("mistakes_to_lose", MISTAKES_TO_LOSE)
        self.suspect = Suspect(case, llm)
        self.detector = detector
        self.claims = []
        self.context = []
        self.strikes = 0
        self.mistakes = 0
        self.caught = set()

    def remember(self, line):
        self.context = (self.context + [line])[-2 * CONTEXT_TURNS:]

    def handle_reply(self, reply, cause):
        self.remember(cause)
        sentences = split_claims(reply)
        rewritten = self.suspect.standalone(self.context, sentences)
        self.remember(f"{self.name}: {reply}")

        print(f"\n{self.name}: {reply}")
        for said, alone in zip(sentences, rewritten):
            self.claims.append({"said": said, "standalone": alone})
            print(f"  [{len(self.claims)}] {alone}")
        print()

    def text_of(self, ref):
        kind, idx = ref
        if kind == "E":
            e = self.evidence[idx - 1]
            return e.get("fact", e["detail"]), f"{e['name']}: {e['detail']}"
        c = self.claims[idx - 1]
        return c["standalone"], c["said"]

    def ask(self, question):
        self.handle_reply(self.suspect.say(question), f"Detective: {question}")

    def present(self, command):
        numbers = parse_numbers(command, len(self.evidence))
        if numbers is None:
            print(f"  Usage: /present 3 (one piece) or /present 4 6 (two pieces together), "
                  f"evidence goes from 1 to {len(self.evidence)}")
            return
        shown = [self.evidence[n - 1] for n in numbers]
        print(f"\n  You slide the {' and the '.join(e['name'] for e in shown)} across the table.")
        described = " ".join(f"{e['name']}: {e['detail']}" for e in shown)
        cause = f"Detective shows evidence. {described}"

        found = self.find_connection(numbers)
        if found:
            self.evidence.append(found)
            print(f"\n  CONNECTION FOUND. New evidence E{len(self.evidence)}. {found['name']}: {found['detail']}")
            note = (f"[Narrator: the detective puts two pieces of evidence together. {described} "
                    f"The detective concludes: {found['detail']} React to it in character and try to explain it away.]")
            cause += f" The detective concludes: {found['detail']}"
        else:
            note = (f"[Narrator: the detective shows you evidence. {described} "
                    f"React to it in character and try to explain it away.]")
        self.handle_reply(self.suspect.say(note), cause)

    def find_connection(self, numbers):
        if len(numbers) != 2:
            return None
        for c in self.connections:
            if set(c["evidence"]) == set(numbers) and not c.get("found"):
                c["found"] = True
                return {"name": c["name"], "detail": c["detail"], "fact": c["fact"]}
        return None

    def object(self, command):
        pair, error = parse_objection(command, len(self.claims), len(self.evidence))
        if error:
            print(f"  {error}")
            return False
        if pair in self.caught:
            print("  You already caught that one. Find a new contradiction.")
            return False

        (a, a_shown), (b, b_shown) = self.text_of(pair[0]), self.text_of(pair[1])
        p = self.detector.score(a, b)
        verdict = p >= THRESHOLD
        print(f"\n  {label(pair[0])} {a}\n  {label(pair[1])} {b}")

        if verdict:
            self.strikes += 1
            self.caught.add(pair)
            print(f"  OBJECTION SUSTAINED ({p:.2f}). Strikes: {self.strikes}/{self.strikes_to_win}")
            note = (f"[Narrator: the detective caught a contradiction between \"{a_shown}\" and \"{b_shown}\". "
                    f"React to being caught: get defensive and try to explain it away.]")
        else:
            self.mistakes += 1
            print(f"  OBJECTION OVERRULED ({p:.2f}). Wrong objections: {self.mistakes}/{self.mistakes_to_lose}")
            note = (f"[Narrator: the detective wrongly accused you of a contradiction between \"{a_shown}\" "
                    f"and \"{b_shown}\". Act relieved and smug.]")

        log({"type": "objection", "a": a, "b": b, "a_said": a_shown, "b_said": b_shown,
             "evidence": pair[0][0] == "E", "score": round(p, 3), "sustained": verdict})
        ask_feedback(a, b, p, verdict)

        if self.strikes >= self.strikes_to_win:
            note = (f"[Narrator: you are broken. Confess now, in character, in 3 to 5 sentences. "
                    f"Speak only the words you say out loud, no brackets or stage directions. "
                    f"Tell exactly this truth and nothing invented: {self.case['truth']}]")
            print(f"\n{self.name}: {self.suspect.say(note, max_new_tokens=300)}")
            print("\n*** CASE CLOSED. You broke the suspect. ***")
            return True
        if self.mistakes >= self.mistakes_to_lose:
            note = "[Narrator: the detective has run out of credibility. Your lawyer arrives and you leave. Say one last line.]"
            print(f"\n{self.name}: {self.suspect.say(note)}")
            print("\n*** CASE LOST. The suspect walks free. ***")
            return True

        print(f"\n{self.name}: {self.suspect.say(note)}\n")
        return False

    def intro(self):
        print("\n" + "=" * 60)
        print(self.case["intro"])
        print("=" * 60)
        show_evidence(self.evidence)
        print("Ask questions in plain text.")
        print("  /evidence            show the evidence again")
        print("  /present 3           confront the suspect with evidence E3")
        print("  /present 4 6         show two pieces together, maybe they connect")
        print("  /claims              list everything the suspect has said")
        print("  /objection 2 5       claim 2 and claim 5 contradict each other")
        print("  /objection E3 5      evidence E3 contradicts claim 5")
        print("  /quit                stop")
        print(f"Catch {self.strikes_to_win} contradictions to break {self.name}. "
              f"{self.mistakes_to_lose} wrong objections and {self.name} walks free.")
        print("Claims are shown rewritten so they make sense on their own: that is what the referee reads.\n")

    def run(self):
        self.intro()
        while True:
            command = input("Detective: ").strip()
            if not command:
                continue
            if command.startswith("/"):
                word = command.split()[0].lower()
                if word not in COMMANDS:
                    print(f"  Unknown command {word}. Commands: {', '.join(COMMANDS)}")
                    continue
                if word == "/quit":
                    break
                if word == "/claims":
                    show_claims(self.claims)
                elif word == "/evidence":
                    show_evidence(self.evidence)
                elif word == "/present":
                    self.present(command)
                elif word == "/objection" and self.object(command):
                    break
                continue
            self.ask(command)

        log({"type": "game_end", "strikes": self.strikes, "mistakes": self.mistakes, "claims": self.claims})


def choose_case(llm, detector):
    print("\n=== INTERROGATION ROOM ===")
    print("  1. The Mersin port case (Mert)")
    print("  2. New case: easy")
    print("  3. New case: medium")
    print("  4. New case: hard")
    print("  5. Replay a generated case")
    while True:
        choice = input("Choose 1-5: ").strip()
        if choice == "1":
            return load_case(os.path.join("cases", "mert.json"))
        if choice in ("2", "3", "4"):
            from generate_case import generate_case, CaseError
            difficulty = {"2": "easy", "3": "medium", "4": "hard"}[choice]
            try:
                case, _ = generate_case(llm, detector, difficulty, threshold=THRESHOLD)
                return case
            except CaseError as e:
                print(f"  {e}. Try again, or pick another option.")
        if choice == "5":
            folder = os.path.join("cases", "generated")
            files = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
            if not files:
                print("  No generated cases yet.")
                continue
            for n, f in enumerate(files, 1):
                print(f"    {n}. {f}")
            pick = input("  Which one? ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(files):
                return load_case(os.path.join(folder, files[int(pick) - 1]))


def main():
    llm = LLM()
    detector = Detector()
    if len(sys.argv) > 1:
        case = load_case(sys.argv[1])
    else:
        case = choose_case(llm, detector)
    Game(case, llm, detector).run()


if __name__ == "__main__":
    main()