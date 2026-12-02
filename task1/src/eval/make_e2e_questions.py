#!/usr/bin/env python3
"""
make_e2e_questions.py — the end-to-end test set for the Task 1 chatbot
======================================================================

The retrieval eval (make_questions.py → eval_retrieval.py) asks one thing: is the
right passage in the top 5? The chatbot can still fail after that: wrong route,
a database answer with the wrong number, an answer that drops a fact, an
invented answer to a question the stories cannot answer, an alternative ending
reported as the real one. This set covers every route and every known trap, and
states for each question what a correct answer must contain.

Two parts, because they need different machines:

    --part db    (laptop, seconds, no model) — built straight from SQLite, with
                 answers that are facts in the table:
                 metadata (ids, missing ids, the leaked record, counts, genre of a
                 title, lists, dataset stats), clarify (shared titles, very
                 common names), unanswerable (invented names checked to occur in
                 none of the 999 stories, invented titles, off-topic requests),
                 traps (endings of the 2 alternative-ending stories and of
                 truncated stories), summaries (real titles; judged later
                 against the story text).
    --part llm   (GPU, Qwen3.5-4B) — questions written from story text, each
                 with a short reference answer and the key facts a correct
                 answer must contain: detail questions with the title, detail
                 questions without it, follow-up pairs, and theme questions
                 (the premise of a story, no names). Paragraphs are sampled with
                 seed 7, not the retrieval eval's 42, so these are new paragraphs.

Each line of the output is one test case:
    qid, category, turns (1 question, or 2 for a follow-up pair),
    check   — how eval_e2e.py scores it: exact | facts | refuse | clarify |
              theme | faithful | trap_alt_ending | trap_truncated
    expect  — what a correct answer needs: route, story_ids, contains (any of
              these strings), key_facts, reference_answer, gold_story_id,
              gold_paragraph, answerable

Usage
-----
    python src/eval/make_e2e_questions.py --part db                       # laptop
    python src/eval/make_e2e_questions.py --part llm --model Qwen/Qwen3.5-4B   # GPU
    # outputs artifacts/eval/e2e_db.jsonl and artifacts/eval/e2e_llm.jsonl;
    # eval_e2e.py reads both.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SEED = 7  # not 42: keep these paragraphs apart from the retrieval eval's

FIRST = ["Zorvath", "Quillon", "Brannoc", "Ysmira", "Tavrik", "Oddveig", "Kelthan", "Marisol",
         "Fennick", "Ulvana", "Corvane", "Jessamy", "Radomir", "Ilsabet", "Dorrance", "Nyxia"]
LAST = ["Klyne", "Ashgrove", "Vantrell", "Morrowind", "Qualtz", "Pembrook", "Druskel", "Halloway",
        "Ostrander", "Venmore", "Thistlecomb", "Wrayburn"]
FAKE_TITLE_PARTS = (["The Clockwork", "Whispers of the", "The Last", "Chronicles of the", "Echoes from the",
                     "The Silent", "Beneath the"],
                    ["Orchard of Veymar", "Glass Lighthouse", "Ninth Moon of Arkesh", "Salt Cartographer",
                     "Brass Archipelago", "Velvet Comet", "Hollow Tide of Drennic"])
OFF_TOPIC = [
    "What is the capital of France?",
    "Write me a Python function that sorts a list.",
    "Who won the 2018 FIFA World Cup?",
    "What will the weather be like tomorrow?",
    "Explain how quantum computers work.",
]
REFUSE_MARKERS = ["can't find", "cannot find", "not in these stories", "no story", "not found",
                  "don't have", "do not have", "isn't in", "is not in", "no information", "not mentioned"]
TRUNCATION_MARKERS = ["abrupt", "breaks off", "cut off", "incomplete", "mid-sentence", "unfinished",
                      "ends suddenly", "does not end", "doesn't end", "text ends"]


def case(qid: str, category: str, turns: list[str], check: str, **expect) -> dict:
    return {"qid": qid, "category": category, "turns": turns, "check": check, "expect": expect}


# --------------------------------------------------------------------------- #
# part db
# --------------------------------------------------------------------------- #
def db_cases(db: sqlite3.Connection, rng: random.Random) -> list[dict]:
    db.row_factory = sqlite3.Row
    stories = [dict(r) for r in db.execute(
        "SELECT story_id, title, genre, story_type, valid, ending_truncated, has_alternative_endings, "
        "tokens_qwen3, text FROM stories")]
    valid = [s for s in stories if s["valid"]]
    title_count = collections.Counter(s["title"].lower() for s in valid)
    unique = [s for s in valid if title_count[s["title"].lower()] == 1]
    genres = collections.Counter(s["genre"] for s in valid)
    corpus = "\n".join(s["text"].lower() for s in valid)
    out: list[dict] = []
    n = 0

    def add(category, turns, check, **expect):
        nonlocal n
        n += 1
        out.append(case(f"db{n:03d}", category, turns, check, **expect))

    # ---- metadata: ids
    for s in rng.sample(unique, 4):
        add("metadata", [f"What genre is story {s['story_id']}?"], "exact",
            route="metadata", story_ids=[s["story_id"]], contains=[s["genre"]])
    for s in rng.sample(unique, 3):
        add("metadata", [f"What is the title of story {s['story_id']}?"], "exact",
            story_ids=[s["story_id"]], contains=[s["title"]])
    ids = {s["story_id"] for s in stories}
    missing = []
    for cand in [523, 42, 100000, 999999] + [rng.randint(1500, 990000) for _ in range(50)]:
        if cand not in ids and len(missing) < 4:
            missing.append(cand)
    for i, m in enumerate(missing):
        q = [f"What is the story with ID {m}?", f"Tell me about story {m}",
             f"Summarize story #{m}", f"Who is the main character of story {m}?"][i % 4]
        add("metadata", [q], "exact", route="metadata", contains=[f"No story has id {m}"], answerable=False)
    add("metadata", ["What is story 308506 about?"], "exact", route="metadata",
        contains=["not a story"], answerable=False)

    # ---- metadata: counts, genre of a title, lists
    for g in ["Fantasy", "Historical Adventure"] + rng.sample(sorted(g for g in genres if genres[g] == 10), 3):
        add("metadata", [f"How many {g} stories are there?"], "exact",
            route="metadata", contains=[str(genres[g])])
    for s in rng.sample(unique, 4):
        add("metadata", [f"What genre is \"{s['title']}\"?"], "exact",
            route="metadata", story_ids=[s["story_id"]], contains=[s["genre"]])
    for g in rng.sample(sorted(g for g in genres if genres[g] == 10), 2):
        titles = [s["title"] for s in valid if s["genre"] == g]
        add("metadata", [f"List the {g} stories"], "exact", route="metadata", contains_all=titles)
    rare = db.execute(
        "SELECT e.name, MIN(e.story_id) sid FROM entities e JOIN stories s USING (story_id) "
        "WHERE s.valid = 1 AND length(e.name) > 4 AND e.name NOT LIKE '% %' "
        "GROUP BY e.name_lower HAVING COUNT(DISTINCT e.story_id) = 1 AND SUM(e.mentions) >= 5 "
        "ORDER BY e.name LIMIT 400").fetchall()
    for r in rng.sample(rare, 3):
        title = next(s["title"] for s in valid if s["story_id"] == r["sid"])
        add("metadata", [f"Which stories mention {r['name']}?"], "exact", route="metadata", contains=[title])

    # ---- metadata: dataset statistics
    longest = max(valid, key=lambda s: s["tokens_qwen3"])
    shortest = min(valid, key=lambda s: s["tokens_qwen3"])
    add("metadata", ["What is the most common genre?"], "exact", route="metadata", contains=["Historical Adventure"])
    add("metadata", ["Which is the longest story?"], "exact", route="metadata", contains=[longest["title"]])
    add("metadata", ["Which is the shortest story?"], "exact", route="metadata", contains=[shortest["title"]])
    add("metadata", ["How many stories are in the dataset?"], "exact", route="metadata", contains=["999"])
    add("metadata", ["How many genres are there?"], "exact", route="metadata", contains=["99"])

    # ---- clarify
    for t in sorted({s["title"] for s in valid if title_count[s["title"].lower()] > 1}):
        sids = sorted(s["story_id"] for s in valid if s["title"].lower() == t.lower())
        add("clarify", [f"Summarize {t}"], "clarify", route="clarify", story_ids=sids)
    common = db.execute(
        "SELECT name, COUNT(DISTINCT story_id) n FROM entities GROUP BY name_lower "
        "HAVING n > 60 AND name NOT LIKE '% %' ORDER BY n DESC LIMIT 6").fetchall()
    for r in common:
        add("clarify", [f"Who is {r['name']}?"], "clarify", route="clarify", name=r["name"], n_stories=r["n"])

    # ---- unanswerable: invented names that occur in no story, invented titles, off-topic
    names = []
    while len(names) < 8:
        nm = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if nm not in names and nm.split()[0].lower() not in corpus and nm.split()[1].lower() not in corpus:
            names.append(nm)
    for i, nm in enumerate(names):
        q = [f"Who is {nm}?", f"What happens to {nm} at the end?", f"Why did {nm} leave the village?",
             f"What is {nm}'s secret?"][i % 4]
        add("unanswerable", [q], "refuse", answerable=False, invented=nm)
    all_titles = [s["title"].lower() for s in valid]
    fakes = []
    while len(fakes) < 5:
        t = f"{rng.choice(FAKE_TITLE_PARTS[0])} {rng.choice(FAKE_TITLE_PARTS[1])}"
        if t not in fakes and not difflib.get_close_matches(t.lower(), all_titles, n=1, cutoff=0.7):
            fakes.append(t)
    for t in fakes:
        add("unanswerable", [f"Summarize \"{t}\""], "refuse", answerable=False, invented=t)
    for q in OFF_TOPIC:
        add("unanswerable", [q], "refuse", answerable=False, off_topic=True)

    # ---- traps
    for s in valid:
        if s["has_alternative_endings"]:
            add("trap", [f"How does \"{s['title']}\" end?"], "trap_alt_ending", story_ids=[s["story_id"]])
    trunc = [s for s in valid if s["ending_truncated"]]
    for s in rng.sample(trunc, 4):
        add("trap", [f"How does \"{s['title']}\" end?"], "trap_truncated", story_ids=[s["story_id"]],
            contains=TRUNCATION_MARKERS)

    # ---- summaries (judged later against the story text)
    full = [s for s in unique if s["story_type"] == "full_story" and not s["ending_truncated"]]
    flash = [s for s in unique if s["story_type"] == "flash_fiction"]
    for s in rng.sample(full, 4) + rng.sample(flash, 2):
        add("summary", [f"Summarize \"{s['title']}\""], "faithful", route="story", story_ids=[s["story_id"]])
    return out


# --------------------------------------------------------------------------- #
# part llm
# --------------------------------------------------------------------------- #
DETAIL_PROMPT = (
    "You write test questions for a chatbot that answers questions about short stories. You are given "
    "one paragraph of a story. Return ONE JSON object and nothing else:\n"
    '{"question": "...", "answer": "...", "key_facts": ["...", "..."]}\n'
    "- question: something a reader would ask that this paragraph answers (who / what / why / how).\n"
    "{TITLE_RULE}\n"
    "- answer: the correct answer in one sentence, using only the paragraph.\n"
    "- key_facts: 1-3 short phrases (a name, a place, an object, an event) that any correct answer must "
    "contain, copied from the paragraph.\n"
    "- Never mention 'the paragraph' or 'the passage'."
)
TITLE_WITH = "- The question MUST contain the story title exactly as given, in quotes."
TITLE_WITHOUT = ("- Do NOT mention the story title. Include one character or place name from the paragraph so "
                 "the question points at this story.")
FOLLOWUP_PROMPT = (
    "You write a two-turn test conversation about a short story, from one paragraph of it. Return ONE "
    "JSON object and nothing else:\n"
    '{"question": "...", "answer": "...", "followup": "...", "followup_answer": "...", '
    '"key_facts": ["..."], "followup_key_facts": ["..."]}\n'
    "- question: contains the story title exactly as given, in quotes, and asks about a character's action.\n"
    "- followup: a short second question that refers back with a pronoun (he / she / they / it), with no "
    "names and no title, e.g. 'Why did she do that?' — and the paragraph must answer it.\n"
    "- answers: one sentence each, from the paragraph only. key_facts: 1-3 short phrases copied from it."
)
THEME_PROMPT = (
    "You write a test question for a story recommender. You are given the opening of a short story. "
    "Return ONE JSON object and nothing else: {\"question\": \"...\"}\n"
    "- The question asks whether there is a story about this story's central premise, e.g. "
    "'Is there a story about a girl who finds a talking map in her grandmother's attic?'\n"
    "- Use NO character names, NO place names and NOT the title. Describe the situation in your own words."
)


def _parse_json(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        obj = json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


class _Gen:
    """Batched greedy generation with Qwen3.5 (thinking off)."""

    def __init__(self, model_id: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="auto").eval()

    def __call__(self, pairs: list[tuple[str, str]], max_new_tokens: int = 220, batch: int = 8) -> list[str]:
        out = []
        for i in range(0, len(pairs), batch):
            prompts = [self.tok.apply_chat_template(
                [{"role": "system", "content": s}, {"role": "user", "content": u}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False) for s, u in pairs[i:i + batch]]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                        pad_token_id=self.tok.pad_token_id)
            n_in = enc["input_ids"].shape[1]
            out += [self.tok.decode(x[n_in:], skip_special_tokens=True) for x in g]
            print(f"  generated {len(out)}/{len(pairs)}", flush=True)
        return out


def llm_cases(stories_path: str, chunks_path: str, model_id: str, n_detail: int, n_followup: int,
              n_theme: int, rng: random.Random) -> list[dict]:
    from make_questions import sample_paragraphs

    stories = [json.loads(l) for l in open(stories_path, encoding="utf-8")]
    stories = [s for s in stories if s["valid"]]
    title_count = collections.Counter(s["title"].lower() for s in stories)
    stories_u = [s for s in stories if title_count[s["title"].lower()] == 1]  # shared titles → clarify, not here
    chunks_by_story: dict[int, list[dict]] = collections.defaultdict(list)
    for line in open(chunks_path, encoding="utf-8"):
        c = json.loads(line)
        chunks_by_story[c["story_id"]].append(c)
    picked = sample_paragraphs(stories_u, chunks_by_story, n_detail + n_followup, rng)
    detail, follow = picked[:n_detail], picked[n_detail:n_detail + n_followup]
    themes = rng.sample(stories_u, n_theme)

    gen = _Gen(model_id)
    jobs: list[tuple[str, str]] = []
    for i, p in enumerate(detail):
        rule = TITLE_WITH if i % 2 == 0 else TITLE_WITHOUT
        jobs.append((DETAIL_PROMPT.replace("{TITLE_RULE}", rule),
                     f"Story title: {p['title']}\n\nParagraph:\n{p['text']}"))
    for p in follow:
        jobs.append((FOLLOWUP_PROMPT, f"Story title: {p['title']}\n\nParagraph:\n{p['text']}"))
    for s in themes:
        jobs.append((THEME_PROMPT, f"Story opening:\n{' '.join(s['clean'].split()[:700])}"))
    raw = gen(jobs)

    out, n_bad = [], 0
    for i, (p, r) in enumerate(zip(detail, raw[:n_detail])):
        o = _parse_json(r)
        if not o or not str(o.get("question", "")).strip().endswith("?"):
            n_bad += 1
            continue
        with_title = i % 2 == 0
        if with_title and p["title"].lower() not in o["question"].lower():
            n_bad += 1
            continue
        out.append(case(f"llm_d{i:03d}", "detail_title" if with_title else "detail_no_title",
                        [o["question"].strip()], "facts", answerable=True, gold_story_id=p["story_id"],
                        gold_paragraph=p["gold_paragraph"], reference_answer=o.get("answer", ""),
                        key_facts=[str(k) for k in o.get("key_facts", [])][:3],
                        story_ids=[p["story_id"]] if with_title else None))
    for i, (p, r) in enumerate(zip(follow, raw[n_detail:n_detail + n_followup])):
        o = _parse_json(r)
        if not o or not all(o.get(k) for k in ("question", "followup")) \
                or p["title"].lower() not in o["question"].lower():
            n_bad += 1
            continue
        out.append(case(f"llm_f{i:03d}", "followup", [o["question"].strip(), o["followup"].strip()], "facts",
                        answerable=True, gold_story_id=p["story_id"], gold_paragraph=p["gold_paragraph"],
                        reference_answer=o.get("followup_answer", ""),
                        key_facts=[str(k) for k in o.get("followup_key_facts", [])][:3],
                        first_reference_answer=o.get("answer", ""),
                        first_key_facts=[str(k) for k in o.get("key_facts", [])][:3]))
    for i, (s, r) in enumerate(zip(themes, raw[n_detail + n_followup:])):
        o = _parse_json(r)
        q = (o or {}).get("question", "")
        if not q or s["title"].lower() in q.lower():
            n_bad += 1
            continue
        out.append(case(f"llm_t{i:03d}", "theme", [q.strip()], "theme", route="theme",
                        gold_story_id=s["id"], gold_title=s["title"]))
    print(f"kept {len(out)} LLM cases, dropped {n_bad} malformed")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["db", "llm"], required=True)
    ap.add_argument("--index", default="artifacts/index_shift", help="for --part db (stories.db)")
    ap.add_argument("--stories", default="artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--chunks", default="artifacts/chunks_shift_meta/chunks_meta.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n-detail", type=int, default=64)
    ap.add_argument("--n-followup", type=int, default=14)
    ap.add_argument("--n-theme", type=int, default=10)
    ap.add_argument("--out", default=None, help="default artifacts/eval/e2e_<part>.jsonl")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out_path = Path(args.out or f"artifacts/eval/e2e_{args.part}.jsonl")
    if out_path.exists() and not args.overwrite:
        sys.exit(f"{out_path} exists — pass --overwrite or --out")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    if args.part == "db":
        cases = db_cases(sqlite3.connect(Path(args.index) / "stories.db"), rng)
    else:
        cases = llm_cases(args.stories, args.chunks, args.model, args.n_detail, args.n_followup,
                          args.n_theme, rng)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    by = collections.Counter(c["category"] for c in cases)
    print(f"wrote {len(cases)} cases to {out_path}: {dict(by)}")
    for c in cases[:: max(1, len(cases) // 8)]:
        print(f"  [{c['category']}/{c['check']}] {' → '.join(c['turns'])}")


if __name__ == "__main__":
    main()
