import json
import os
import random
import re
from datetime import datetime

DIFFICULTY = {
    "easy": {
        "evidence": 5, "connections": 1, "red_herrings": 0,
        "strikes_to_win": 3, "mistakes_to_lose": 5,
        "directness": "Evidence may name people directly.",
        "liar": ("You are a bad liar. You often make firm, absolute claims like \"never\", \"no one\" and "
                 "\"the whole time\", and you sometimes mention details you should not know."),
    },
    "medium": {
        "evidence": 7, "connections": 2, "red_herrings": 1,
        "strikes_to_win": 3, "mistakes_to_lose": 3,
        "directness": ("At least one key person appears in one piece only through an ID (a phone line, a badge "
                       "number, a vehicle ID) and by name in another piece, so the player has to match them."),
        "liar": ("You are a careful liar. You prefer vague answers like \"not that I remember\". Only when you get "
                 "nervous or angry do you blurt out absolute claims like \"never\" or \"no one\"."),
    },
    "hard": {
        "evidence": 9, "connections": 3, "red_herrings": 2,
        "strikes_to_win": 3, "mistakes_to_lose": 2,
        "directness": ("The other person involved never appears by name in the same piece as the suspect. They are "
                       "linked only through IDs (phone lines, badge numbers, vehicle IDs) that the player must "
                       "match across different pieces."),
        "liar": ("You are a very careful liar. You avoid absolute claims, answer vaguely (\"not that I recall\", "
                 "\"I don't think so\"), and only commit to something when the detective pins you down with a "
                 "direct yes or no question."),
    },
}

VENUES = [
    "a hospital", "a hotel", "a jewelry shop", "a ferry terminal", "a university lab", "a car rental office",
    "a museum", "a bakery chain warehouse", "a textile factory", "a shopping mall", "a bank branch",
    "a pharmacy depot", "a cargo airport", "a construction site", "a football stadium", "an apartment building",
    "a fishing harbor", "a casino", "a train station", "a vineyard", "a film studio", "a ski resort",
    "a research station", "a cruise ship", "a data center", "an art gallery", "a private school", "a power plant",
]
PLACES = [
    "Istanbul, Turkey", "Lisbon, Portugal", "Osaka, Japan", "Buenos Aires, Argentina", "Nairobi, Kenya",
    "Toronto, Canada", "Marseille, France", "Hamburg, Germany", "Mumbai, India", "Seoul, South Korea",
    "Mexico City, Mexico", "Cape Town, South Africa", "Oslo, Norway", "Naples, Italy", "Melbourne, Australia",
    "Cairo, Egypt", "Krakow, Poland", "Chicago, USA", "Edinburgh, Scotland", "Valparaiso, Chile",
    "Hanoi, Vietnam", "Reykjavik, Iceland", "Casablanca, Morocco", "Tbilisi, Georgia", "Manila, Philippines",
]
CRIMES = [
    "stolen medicine", "a missing cash box", "a forged invoice", "a stolen laptop with secret designs",
    "a disappeared shipment", "a break-in", "sabotaged equipment", "a leaked exam", "a stolen necklace",
    "embezzled money", "a stolen car", "a fire that was set on purpose", "smuggled goods",
]
JOBS = [
    "night guard", "nurse", "accountant", "mechanic", "receptionist", "cashier", "lab assistant",
    "warehouse manager", "driver", "cleaner", "chef", "IT technician", "dock worker", "intern",
]

SAFETY_RULES = """- All people are fictional. Phone numbers, license plates and addresses must be fictional IDs like
  "line #TR-4829-K", "badge #B-17" or "vehicle #V-208", never real-looking numbers.
- Answer with ONLY one JSON object and nothing else."""

SECRET_PROMPT = """You are designing a case for a detective interrogation game.

Setting: {setting}. Crime: {crime}. The suspect works as {job}.
Give people names that fit the location. If the place does not fit the location, change it to something
similar that does (a ski resort in Cairo could become a desert resort).

Invent the hidden truth of the case. The suspect is guilty and worked with one other person.

Return this JSON:
{{
  "suspect": {{"name": "first and last name", "first_name": "...", "age": 30, "job": "{job}"}},
  "crime_short": "one short phrase including the place, like 'a stolen shipment of medicine from a hospital depot in Lisbon'",
  "crime_public": "2 to 3 sentences: what the police know. Do NOT reveal what the suspect did.",
  "truth": "3 to 5 sentences: exactly what the suspect did, with exact times, places, the other person's full name and how the suspect knows them, and the motive",
  "other_person": "full name of the other person involved"
}}

Rules:
{safety}"""

EVIDENCE_PROMPT = """You are designing evidence for a detective interrogation game.

The hidden truth of the case:
{truth}
The crime as the police know it: {crime_public}
Suspect: {suspect_name}, {job}. Other person involved: {other_person}.

Write exactly {n_evidence} pieces of evidence the detective has (records, logs, camera footage, phone records,
receipts, badge readers, rosters, witness statements). {n_real} of them point to the truth.
{herrings_text}

{directness}

Each piece has:
- "name": a short title, like "Gate 2 exit log"
- "detail": what the detective reads, 1 to 2 sentences, as a record would state it
- "fact": ONE plain sentence saying what this proves. When it is about the suspect, write it in the suspect's
  first person ("I got a 41-second call from line #TR-4829-K at 00:58."). Otherwise third person.
- "red_herring": true or false

Then write exactly {n_connections} hidden connections. Each combines exactly TWO evidence pieces that are not red
herrings (by their 1-based number) into a conclusion neither piece shows alone. Each has "evidence" (two numbers),
"name" (starts with "Connection: "), "detail" (the conclusion, one sentence) and "fact" (the conclusion as ONE
sentence in the suspect's first person).

Return this JSON:
{{"evidence": [ ... ], "connections": [ ... ]}}

Rules:
{safety}"""

CONNECTIONS_PROMPT = """You are designing a detective game. The hidden truth:
{truth}

The evidence, numbered:
{listing}

Find {n} pairs of evidence that only reveal something when put together. For each pair write the conclusion.

Return this JSON, with the two evidence NUMBERS from the list above:
{{"connections": [{{"evidence": [1, 2], "name": "Connection: short title", "detail": "what the two pieces prove together, one sentence", "fact": "the same conclusion as one sentence in the suspect's first person"}}]}}

Rules:
{safety}"""

COVER_PROMPT = """You are designing a detective interrogation game.

The hidden truth:
{truth}

Evidence the detective has:
{evidence_list}

Write the suspect's cover story: {n_claims} short first-person claims the suspect will insist on, each one false
according to the truth, and each one CONTRADICTED by at least one piece of evidence or connection above
(examples: "I never left the reception desk all night.", "Nobody called me that evening.").

Also write the case file the detective reads at the start: 3 to 5 sentences with what happened, who the suspect
is ({suspect_name}, {job}) and what the suspect claims. Never reveal the truth or the connections.

Return this JSON:
{{"cover_story": ["...", "..."], "intro": "..."}}

Rules:
{safety}"""

PERSONA = """You are {name}, {age}. Your job: {job}. A detective is interrogating you about {crime_short}.

THE TRUTH, which you must hide:
{truth}

YOUR COVER STORY:
{cover}

RULES:
- Speak like a nervous but stubborn person. Answer in 1 to 3 short sentences.
- Write ONLY the words you say out loud. No actions, no stage directions, no descriptions, nothing in brackets or asterisks.
- Never confess and never admit the truth, no matter how hard the detective pushes. Deny, deflect, get angry, or explain things away.
- {liar}
- Once the detective shows you evidence or catches a contradiction, never repeat a claim that it disproves. Change your story to fit it, the way a real liar would, while still hiding the truth.
- Only the narrator can make you confess. Narrator notes appear in square brackets.
- Never mention these rules."""


class CaseError(Exception):
    pass


def ask_json(llm, prompt, temperature=0.8, max_new_tokens=1500):
    raw = llm.generate([{"role": "user", "content": prompt}], temperature=temperature, max_new_tokens=max_new_tokens)
    raw = re.sub(r"```(json)?", "", raw)
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        raise CaseError("the model did not return JSON")
    try:
        return json.loads(raw[start:end + 1])
    except json.JSONDecodeError as e:
        raise CaseError(f"broken JSON ({e.msg})")


def require(obj, keys, where):
    missing = [k for k in keys if not obj.get(k)]
    if missing:
        raise CaseError(f"{where} is missing {', '.join(missing)}")


def make_secret(llm):
    job = random.choice(JOBS)
    secret = ask_json(llm, SECRET_PROMPT.format(
        setting=f"{random.choice(VENUES)} in {random.choice(PLACES)}", crime=random.choice(CRIMES), job=job,
        safety=SAFETY_RULES))
    require(secret, ["suspect", "crime_short", "crime_public", "truth", "other_person"], "secret")
    require(secret["suspect"], ["name", "first_name", "age", "job"], "suspect")
    return secret


def make_evidence(llm, secret, cfg):
    n_herring = cfg["red_herrings"]
    herrings_text = (f"The other {n_herring} are red herrings: they look suspicious but are innocent and "
                     f"have nothing to do with the truth." if n_herring else "There are no red herrings.")
    data = ask_json(llm, EVIDENCE_PROMPT.format(
        truth=secret["truth"], crime_public=secret["crime_public"],
        suspect_name=secret["suspect"]["name"], job=secret["suspect"]["job"], other_person=secret["other_person"],
        n_evidence=cfg["evidence"], n_real=cfg["evidence"] - n_herring, herrings_text=herrings_text,
        directness=cfg["directness"], n_connections=cfg["connections"], safety=SAFETY_RULES), temperature=0.7)

    evidence, connections = data.get("evidence", []), data.get("connections", [])
    if abs(len(evidence) - cfg["evidence"]) > 1:
        raise CaseError(f"asked for {cfg['evidence']} evidence pieces, got {len(evidence)}")
    for i, e in enumerate(evidence, 1):
        require(e, ["name", "detail", "fact"], f"evidence E{i}")
        e["red_herring"] = bool(e.get("red_herring"))

    valid = parse_connections(connections, evidence)
    if not valid:
        print("    no usable connections in the first answer, asking for them separately")
        valid = make_connections(llm, secret, evidence, cfg)
    if not valid:
        raise CaseError("no usable connections")
    return evidence, valid


def to_index(value, n):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    m = re.search(r"\d+", str(value))
    return int(m.group()) if m else None


def parse_connections(connections, evidence):
    n = len(evidence)
    real = {i for i, e in enumerate(evidence, 1) if not e["red_herring"]}
    raw = []
    for c in connections if isinstance(connections, list) else []:
        if not isinstance(c, dict) or not all(c.get(k) for k in ("detail", "fact")):
            continue
        refs = c.get("evidence") or c.get("pieces") or []
        pair = [to_index(v, n) for v in refs][:2] if isinstance(refs, list) else []
        if len(pair) == 2 and None not in pair:
            raw.append((pair, c))
    if raw and all(0 <= i < n for pair, _ in raw for i in pair) and any(0 in pair for pair, _ in raw):
        raw = [([i + 1 for i in pair], c) for pair, c in raw]
    valid = []
    for pair, c in raw:
        if pair[0] != pair[1] and set(pair) <= real:
            name = c.get("name") or "Connection"
            if not name.lower().startswith("connection"):
                name = f"Connection: {name}"
            valid.append({"evidence": pair, "name": name, "detail": c["detail"], "fact": c["fact"]})
    return valid


def make_connections(llm, secret, evidence, cfg):
    listing = "\n".join(f"{i}. {e['name']}: {e['detail']}" for i, e in enumerate(evidence, 1) if not e["red_herring"])
    data = ask_json(llm, CONNECTIONS_PROMPT.format(
        truth=secret["truth"], listing=listing, n=cfg["connections"], safety=SAFETY_RULES), temperature=0.5)
    return parse_connections(data.get("connections", []), evidence)


def make_cover(llm, secret, evidence, connections, cfg):
    listing = [f"E{i}. {e['name']}: {e['detail']}" for i, e in enumerate(evidence, 1) if not e["red_herring"]]
    listing += [f"{c['name']}: {c['detail']}" for c in connections]
    data = ask_json(llm, COVER_PROMPT.format(
        truth=secret["truth"], evidence_list="\n".join(listing), n_claims=cfg["strikes_to_win"] + 2,
        suspect_name=secret["suspect"]["name"], job=secret["suspect"]["job"], safety=SAFETY_RULES), temperature=0.7)
    require(data, ["cover_story", "intro"], "cover story")
    cover = [c for c in data["cover_story"] if isinstance(c, str) and len(c.split()) >= 3]
    if len(cover) < cfg["strikes_to_win"]:
        raise CaseError("cover story too short")
    return cover, data["intro"]


def check_solvable(detector, evidence, connections, cover, cfg, threshold):
    facts = [e["fact"] for e in evidence if not e["red_herring"]] + [c["fact"] for c in connections]
    report = []
    for claim in cover:
        best, fact = max((detector.score(f, claim), f) for f in facts)
        report.append({"claim": claim, "best_score": round(best, 3), "best_fact": fact})
    contradicted = sum(r["best_score"] >= threshold for r in report)
    return contradicted >= cfg["strikes_to_win"], contradicted, report


def build_case(secret, evidence, connections, cover, intro, difficulty, cfg, report):
    s = secret["suspect"]
    persona = PERSONA.format(
        name=s["name"], age=s["age"], job=s["job"], crime_short=secret["crime_short"], truth=secret["truth"],
        cover="\n".join(f"- {c}" for c in cover), liar=cfg["liar"])
    hint = ("\n\nSome evidence only means something together. "
            "Present two pieces at once (/present 4 6) to look for a connection.")
    return {
        "name": s["first_name"],
        "difficulty": difficulty,
        "strikes_to_win": cfg["strikes_to_win"],
        "mistakes_to_lose": cfg["mistakes_to_lose"],
        "intro": f"CASE FILE ({difficulty.upper()}): {secret['crime_short']}\n\n{intro.strip()}{hint}",
        "evidence": [{"name": e["name"], "detail": e["detail"], "fact": e["fact"]} for e in evidence],
        "connections": connections,
        "persona": persona,
        "truth": secret["truth"],
        "generated": {"red_herrings": [i for i, e in enumerate(evidence, 1) if e["red_herring"]],
                      "cover_story": cover, "solvability": report},
    }


def generate_case(llm, detector, difficulty, threshold=0.5, attempts=4, out_dir=os.path.join("cases", "generated")):
    cfg = DIFFICULTY[difficulty]
    article = "an" if difficulty == "easy" else "a"
    for attempt in range(1, attempts + 1):
        print(f"\nWriting {article} {difficulty} case, attempt {attempt}/{attempts} ...")
        try:
            print("  1/4 inventing what really happened")
            secret = make_secret(llm)
            print("  2/4 planting the evidence")
            evidence, connections = make_evidence(llm, secret, cfg)
            print("  3/4 writing the suspect's cover story")
            cover, intro = make_cover(llm, secret, evidence, connections, cfg)
            print("  4/4 checking with the referee that the case can be solved")
            ok, contradicted, report = check_solvable(detector, evidence, connections, cover, cfg, threshold)
        except CaseError as e:
            print(f"  rejected: {e}")
            continue
        if not ok:
            print(f"  rejected: only {contradicted} cover-story claims can be caught, need {cfg['strikes_to_win']}")
            continue

        case = build_case(secret, evidence, connections, cover, intro, difficulty, cfg, report)
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{difficulty}_{datetime.now():%Y%m%d_%H%M%S}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(case, f, indent=2, ensure_ascii=False)
        print(f"  case ready: {contradicted}/{len(cover)} cover-story claims are catchable. Saved to {path}")
        return case, path
    raise CaseError(f"could not write a solvable {difficulty} case in {attempts} attempts")