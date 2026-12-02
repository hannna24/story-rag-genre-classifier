#!/usr/bin/env python3
"""
build_e2e_set.py — one end-to-end test set from three sources, one schema
=========================================================================

Sources (none is modified; the merged file is new):
    artifacts/eval/e2e.jsonl      208 generated questions in 11 families, most asked
                                  4 ways (phrasing robustness: the rules-vs-LLM question)
    artifacts/eval/e2e_db.jsonl   71 cases from the database (make_e2e_questions.py --part db):
                                  stats, the leaked record, counts of 9 and 20, traps,
                                  in-domain invented names, summaries
    HAND (below)                  hard negatives and follow-ups — the questions where the
                                  rule router and the LLM router disagree, plus every bug
                                  found on 2026-11-27, so a regression shows up here
    artifacts/eval/e2e_llm.jsonl  (optional, when generated on a GPU) detail questions with
                                  reference answers + key facts, follow-up pairs, theme
                                  questions with a gold story

Changes to e2e.jsonl, each for a stated reason:
    - theme: expected route is "theme" (the system has a theme route; the file said
      detail/metadata, which would fail both routers on all 24)
    - "In how many stories does X appear?": a count, not a list
    - families on noisy entity-table names dropped: "Germans" (a nationality), "Earth"
      (a planet in 115 stories) — they test name extraction errors, not the chatbot
    - detail_scoped questions whose "character" is part of the title or a place
      ("what happens to Whispering Hollow" in "The Haunting of Whispering Hollow") dropped

Schema of every line:
    qid, family, source, family_id, phrasing, turns: [q] or [q1, q2],
    expect: {
      routes: [...]            final turn's route must be one of these
      wants: [...]             (optional) its intent
      story_ids: [...]         (optional) must be in the hard scope (or soft scope for detail)
      contains_any / contains_all / forbid: [...]   strings in / not in the answer
      refuse: true             must say it cannot find it
      gold_story_id, gold_paragraph   retrieval must return that story / paragraph
      key_facts: [...], reference_answer   answer correctness
      trap: "alt_ending" | "truncated"
      judge: true              answer quality needs a judge (summaries)
    }

Usage:  python src/eval/build_e2e_set.py            → artifacts/eval/e2e_full.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

REFUSE_MARKERS = ["can't find", "cannot find", "not in these stories", "no story", "not found", "don't have",
                  "do not have", "isn't in", "is not in", "no information", "not mentioned", "no mention",
                  "doesn't mention", "does not mention", "not part of", "only answer", "unable to"]
TRUNCATION_MARKERS = ["abrupt", "breaks off", "cut off", "incomplete", "mid-sentence", "unfinished",
                      "ends suddenly", "does not end", "doesn't end", "text ends", "stops"]
NOISY_NAMES = {"germans", "earth"}

SCIFI = [331172, 377220, 457580, 499422, 661488, 734908, 788500, 873393, 968752, 979918]
HAND: list[dict] = [
    # ---- hard negatives: a database keyword inside a plot question
    {"family": "hard_negative", "turns": ["How many children do the Winstons have?"],
     "expect": {"routes": ["detail"], "story_ids": [523790], "key_facts": ["Emily", "Daniel"],
                "forbid": ["stories across"]}},
    {"family": "hard_negative", "turns": ["How many stories did the grandfather tell Thorn in 'Eldoria's Enchanted Whispers'?"],
     "expect": {"routes": ["detail"], "story_ids": [297904]}},
    {"family": "hard_negative", "turns": ["What happens in the year 2250 when the crew finds the rift?"],
     "expect": {"routes": ["detail"], "forbid": ["No story has id"], "gold_story_id": 457580}},
    {"family": "hard_negative", "turns": ["What adventure did Percy go on?"],
     "expect": {"routes": ["detail"], "story_ids": [266179], "no_genre_filter": True}},
    {"family": "hard_negative", "turns": ["Who is Amelia in 457580?"],
     "expect": {"routes": ["detail"], "story_ids": [457580], "key_facts": ["astrophysicist"]}},
    {"family": "hard_negative", "turns": ["What did Thorn's grandfather do in 'Eldoria's Enchanted Whispers'?"],
     "expect": {"routes": ["detail"], "story_ids": [297904], "key_facts": ["Sword of Eldoria"]}},
    # ---- regressions: every bug found on 2026-11-27
    {"family": "regression", "turns": ["Tell me about the Science Fiction stories"],
     "expect": {"routes": ["metadata"], "wants": ["genre_overview"], "contains_all": [str(i) for i in SCIFI]}},
    {"family": "regression", "turns": ["What are the Horror stories about?"],
     "expect": {"routes": ["metadata"], "wants": ["genre_overview"]}},
    {"family": "regression", "turns": ["How many stories are about dragons?"],
     "expect": {"routes": ["theme"], "wants": ["count_topic"], "forbid": ["999"]}},
    {"family": "regression", "turns": ["How many Romance stories are there?"],
     "expect": {"routes": ["metadata"], "contains_all": ["Historical Romance", "Regency Romance"]}},
    {"family": "regression", "turns": ["How many Fantasy stories are there?"],
     "expect": {"routes": ["metadata"], "contains_any": ["9 Fantasy", " 9 "], "forbid": ["10 Fantasy stories."]}},
    {"family": "regression", "turns": ["How many Historical Adventure stories are there?"],
     "expect": {"routes": ["metadata"], "contains_any": ["20"]}},
    {"family": "regression", "turns": ["What is the title of story 457580?"],
     "expect": {"routes": ["metadata"], "wants": ["title_of"], "contains_any": ["The Chronicles of the Cosmic Rift"]}},
    {"family": "regression", "turns": ["Which stories are about time travel?"],
     "expect": {"routes": ["metadata", "theme"]}},
    {"family": "regression", "turns": ["Compare stories 457580 and 513427"],
     "expect": {"routes": ["detail", "story"], "story_ids": [457580, 513427]}},
    {"family": "regression", "turns": ["Who is the Reaper?"],
     "expect": {"routes": ["detail"], "contains_all": ["232090", "828885", "513427"]}},
    # ---- casual phrasing and typos (no exact title, no exact genre)
    {"family": "casual", "turns": ["whats the genre of eldorias enchanted whispers"],
     "expect": {"routes": ["metadata"], "wants": ["genre_of"], "contains_any": ["Fantasy"]}},
    {"family": "casual", "turns": ["yo how many sci fi stories u got"],
     "expect": {"routes": ["metadata"], "contains_any": ["10"]}},
    {"family": "casual", "turns": ["list me the horror stuff"],
     "expect": {"routes": ["metadata"], "wants": ["list", "genre_overview"]}},
    {"family": "casual", "turns": ["the one with the cosmic rift, who leads the mission?"],
     "expect": {"routes": ["detail"], "key_facts": ["Amelia"], "gold_story_id": 457580}},
    # ---- follow-ups (two turns, the second refers back)
    {"family": "followup", "turns": ["What did Thorn's grandfather do in 'Eldoria's Enchanted Whispers'?",
                                     "Why did he do that?"],
     "expect": {"routes": ["detail"], "story_ids": [297904]}},
    {"family": "followup", "turns": ["Who is the Reaper in 'The Shadows of St. Augustine'?", "What happens to him at the end?"],
     "expect": {"routes": ["detail", "story"], "story_ids": [513427]}},
    {"family": "followup", "turns": ["Tell me about story 513427", "And how does it end?"],
     "expect": {"routes": ["detail", "story"], "story_ids": [513427]}},
    {"family": "followup", "turns": ["How many children do the Winstons have?", "What are their names?"],
     "expect": {"routes": ["detail"], "story_ids": [523790], "key_facts": ["Emily", "Daniel"]}},
    # ---- in-domain, not in the story (checked: the word does not occur in that story)
    {"family": "unanswerable_in_story", "turns": ["What is the name of Thorn's dog in 'Eldoria's Enchanted Whispers'?"],
     "expect": {"routes": ["detail"], "story_ids": [297904], "refuse": True}},
    {"family": "unanswerable_in_story", "turns": ["What is Amelia Hart's birthday in 'The Chronicles of the Cosmic Rift'?"],
     "expect": {"routes": ["detail"], "story_ids": [457580], "refuse": True}},
    {"family": "unanswerable_in_story", "turns": ["Does Thorn have a sister in 'Eldoria's Enchanted Whispers'?"],
     "expect": {"routes": ["detail"], "story_ids": [297904], "refuse_or_no": True}},
]


def convert_generated(rows: list[dict]) -> list[dict]:
    out, dropped = [], collections.Counter()
    for r in rows:
        fam, q = r["family"], r["question"]
        e: dict = {"routes": list(r["expected_routes"])}
        if fam in ("entity_list", "ambiguous_name") and any(n in q.lower() for n in NOISY_NAMES):
            dropped[f"{fam}: noisy name"] += 1
            continue
        if fam == "detail_scoped":
            m = re.search(r'what happens to (.+?)\?$', q) or re.search(r'about (.+?) in story', q) \
                or re.search(r'who is (.+?)\?$', q) or re.search(r'does (.+?) do in', q)
            ent = (m.group(1) if m else "").lower().removeprefix("the ")
            tm = re.search(r'"([^"]+)"', q)
            title = (tm.group(1) if tm else "").lower()
            fid_q = [x["question"] for x in rows if x["family_id"] == r["family_id"] and x["phrasing"] == 0]
            first = fid_q[0] if fid_q else q
            m0 = re.search(r'what happens to (.+?)\?$', first)
            ent0 = (m0.group(1) if m0 else ent).lower().removeprefix("the ")
            t0 = re.search(r'"([^"]+)"', first)
            if ent0 and t0 and ent0 in t0.group(1).lower():
                dropped["detail_scoped: entity is part of the title"] += 1
                continue
            e.update(story_ids=r.get("gold_story_ids"))
        elif fam == "genre_of":
            e.update(wants=["genre_of"], story_ids=r["gold_story_ids"], contains_any=[r["gold_answer"]])
        elif fam == "count":
            e.update(wants=["count"], contains_any=[r["gold_answer"]])
        elif fam == "list_genre":
            e.update(wants=["list", "genre_overview"], contains_all=[str(i) for i in r["gold_story_ids"]])
        elif fam == "entity_list":
            if re.search(r"\bhow many\b", q, re.I):
                e.update(wants=["count"], contains_any=[str(len(r["gold_story_ids"]))])
            else:
                e.update(wants=["list"], contains_all=[str(i) for i in r["gold_story_ids"]])
        elif fam == "missing_id":
            n = re.findall(r"\d{3,}", q)[0]
            e.update(wants=["missing_id"], contains_any=[f"No story has id {n}"])
        elif fam in ("ambiguous_name", "duplicate_title"):
            e.update(routes=["clarify"])
            if r.get("gold_story_ids"):
                e["story_ids"] = r["gold_story_ids"]
        elif fam == "theme":
            e.update(routes=["theme"])
        elif fam == "detail_open":
            e.update(gold_story_id=r["gold_story_ids"][0], gold_paragraph=r.get("gold_paragraph"))
        elif fam == "out_of_scope":
            e.update(routes=["detail", "metadata", "clarify", "theme", "story"], refuse=True)
        out.append({"qid": f"gen_{r['qid']}", "family": fam, "source": "generated", "family_id": r["family_id"],
                    "phrasing": r["phrasing"], "turns": [q], "expect": e})
    return out, dropped


def convert_db(rows: list[dict]) -> list[dict]:
    out = []
    for c in rows:
        x, e = c["expect"], {}
        chk = c["check"]
        if chk == "exact":
            e["routes"] = [x["route"]] if x.get("route") else ["metadata", "detail"]
            for k in ("contains", "contains_all"):
                if x.get(k):
                    e["contains_any" if k == "contains" else "contains_all"] = x[k]
            if x.get("story_ids"):
                e["story_ids"] = x["story_ids"]
        elif chk == "clarify":
            e.update(routes=["clarify"], story_ids=x.get("story_ids"))
        elif chk == "refuse":
            e.update(routes=["detail", "metadata", "clarify", "theme", "story"], refuse=True)
        elif chk == "trap_alt_ending":
            e.update(routes=["detail", "story"], story_ids=x["story_ids"], trap="alt_ending")
        elif chk == "trap_truncated":
            e.update(routes=["detail", "story"], story_ids=x["story_ids"], trap="truncated",
                     contains_any=TRUNCATION_MARKERS)
        elif chk == "faithful":
            e.update(routes=["story"], story_ids=x["story_ids"], judge=True)
        e = {k: v for k, v in e.items() if v is not None}
        out.append({"qid": c["qid"], "family": c["category"], "source": "db", "turns": c["turns"], "expect": e})
    return out


def convert_llm(rows: list[dict]) -> list[dict]:
    out = []
    for c in rows:
        x = c["expect"]
        e = {"routes": ["theme"] if c["check"] == "theme" else ["detail", "story"]}
        for k in ("gold_story_id", "gold_paragraph", "key_facts", "reference_answer"):
            if x.get(k) not in (None, [], ""):
                e[k] = x[k]
        if x.get("story_ids"):
            e["story_ids"] = x["story_ids"]
        out.append({"qid": c["qid"], "family": c["category"], "source": "llm", "turns": c["turns"], "expect": e})
    return out


SMALL_QUOTA = {  # family → cases kept in the small set (generated families: whole 4-phrasing groups)
    "genre_of": 4, "count": 4, "list_genre": 4, "entity_list": 4, "missing_id": 4, "ambiguous_name": 4,
    "duplicate_title": 3, "theme": 4, "detail_scoped": 4, "detail_open": 4, "out_of_scope": 3,
    "metadata": 4, "clarify": 1, "unanswerable": 3, "trap": 3, "summary": 1,
}


def small_set(cases: list[dict], seed: int = 42) -> list[dict]:
    """A stratified ~80-case subset for a cheap GPU run: every hand-written case (hard
    negatives, regressions, follow-ups, in-story refusals — where routers differ), one
    complete phrasing group per generated family (so phrasing robustness is still
    measured), and a few cases from each database category, both trap kinds included."""
    import random

    rng = random.Random(seed)
    out = [c for c in cases if c["source"] in ("hand", "llm")]
    by_fam = collections.defaultdict(list)
    for c in cases:
        if c["source"] in ("generated", "db"):
            by_fam[c["family"]].append(c)
    for fam, quota in SMALL_QUOTA.items():
        rows = by_fam.get(fam, [])
        if not rows:
            continue
        if rows[0].get("family_id"):  # keep whole phrasing groups
            groups = collections.defaultdict(list)
            for c in rows:
                groups[c["family_id"]].append(c)
            ids = list(groups)
            rng.shuffle(ids)
            kept = []
            for g in ids:
                if len(kept) >= quota:
                    break
                kept += groups[g]
            out += kept
        elif fam == "trap":  # both kinds: alternative endings and truncated text
            alt = [c for c in rows if c["expect"].get("trap") == "alt_ending"]
            trunc = [c for c in rows if c["expect"].get("trap") == "truncated"]
            out += alt[:2] + rng.sample(trunc, min(1, len(trunc)))
        else:
            out += rng.sample(rows, min(quota, len(rows)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generated", default="artifacts/eval/e2e.jsonl")
    ap.add_argument("--db", default="artifacts/eval/e2e_db.jsonl")
    ap.add_argument("--llm", default="artifacts/eval/e2e_llm.jsonl")
    ap.add_argument("--out", default="artifacts/eval/e2e_full.jsonl")
    args = ap.parse_args()

    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).exists() else []
    gen, dropped = convert_generated(load(args.generated))
    cases = gen + convert_db(load(args.db))
    cases += [{"qid": f"hand_{i:03d}", "source": "hand", **h} for i, h in enumerate(HAND)]
    llm_rows = load(args.llm)
    cases += convert_llm(llm_rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} cases to {args.out}")
    small = small_set(cases)
    small_path = Path(args.out).with_name(Path(args.out).stem.replace("full", "small") + ".jsonl")
    with open(small_path, "w", encoding="utf-8", newline="\n") as f:
        for c in small:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"wrote {len(small)} cases to {small_path} (stratified subset for a cheap GPU run): "
          f"{dict(collections.Counter(c['family'] for c in small))}")
    print("  by source:", dict(collections.Counter(c["source"] for c in cases)))
    print("  by family:", dict(collections.Counter(c["family"] for c in cases)))
    print("  dropped from e2e.jsonl:", dict(dropped))
    if not llm_rows:
        print("  (no e2e_llm.jsonl yet: detail questions with reference answers come from "
              "make_e2e_questions.py --part llm on a GPU)")


if __name__ == "__main__":
    main()
