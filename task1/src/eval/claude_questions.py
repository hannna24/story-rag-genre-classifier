#!/usr/bin/env python3
"""
claude_questions.py — Task 1 / step 7: a harder retrieval test set, written by Claude
=====================================================================================

Why
---
The 170-question set (questions_llm_clean.jsonl) flatters the system: 149 of its 170 questions
contain a proper name of their own story, and most reuse the gold paragraph's words. On those,
recall@5 is already ~0.95, so no later improvement can be shown on it. A harder set is the ruler
the next changes are measured with; it does not improve anything by itself.

Design: the same gold paragraph asked three ways (paired)
---------------------------------------------------------
For the first N existing questions (default 100), Claude writes two more questions about the SAME
fact in the SAME gold paragraph:

    original   (existing)  Qwen3.5-4B's question: mostly the paragraph's own words, usually a name
    reworded   (new)       different words, exactly ONE character name kept
    no_name    (new)       different words, no proper name at all

Each step removes one crutch (the wording, then the name). Because the gold paragraph is the same,
a drop in recall is caused by the phrasing, not by a harder paragraph, and the three versions can be
compared question by question (McNemar), as in Task 2.

Plus false-premise questions (40 of the 100 items, 4 per batch, one per story): one character name
of the story and an event that does NOT happen in it. They have no gold paragraph, so they get no
recall number; they show whether retrieval scores can tell an unanswerable question from an
answerable one, and they are refusal cases for the end-to-end run.

Who writes, who checks
----------------------
The questions are written by Claude Code subagents, NOT by the deployed model. Three filters:
  1. `check`  — rules a script can verify (one name / no capital letters, no copied wording, form);
  2. verifier agents that did not write the questions and do not see the writer's notes: is the
     question answered by the gold paragraph, is it specific, is the premise really false;
  3. a random sample for a person to read (`set_report.md`).
Only questions that pass 1 and 2 reach the final files; everything rejected is kept with its reason.

Steps
-----
    python src/eval/claude_questions.py export          # batches + writer_instructions.md
    (writer agents: batches/batch_NN.json -> out/out_NN.json; fixes: out/fix_NN.json)
    python src/eval/claude_questions.py check           # rule checks, lists what to fix
    python src/eval/claude_questions.py export-verify   # verify/verify_NN.json + verifier_instructions.md
    (verifier agents: verify/verify_NN.json -> verify_out/verify_NN.json)
    python src/eval/claude_questions.py merge           # final files + rejected.jsonl + set_report.md

Outputs
-------
    artifacts/eval/questions_hard.jsonl            original + reworded + no_name (same schema as the
                                                   other question files, plus pair_id) → eval_retrieval.py
    artifacts/eval/questions_false_premise.jsonl   false-premise questions (no gold paragraph)
    artifacts/eval/hard_set/                       batches, outputs, checks, verification, report
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_questions import STOP, content_words  # noqa: E402  (same word list as the first set)

BATCH = 10
WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
I_FORMS = {"I", "I'm", "I'd", "I'll", "I've", "I’m", "I’d", "I’ll", "I’ve"}
MAX_WORDS = 45
SEED = 42

WRITER_INSTRUCTIONS = """\
# Writing test questions for a story search engine

You are writing test questions for a search engine over a collection of 999 short stories. The
questions measure whether the engine still finds the right passage when the person asking does not
use the story's own words or its names. Many of the 999 stories resemble each other (same genres,
same kinds of plot, and common first names such as Sarah or Jack appear in dozens of stories), so a
vague question fits many stories. Accuracy matters more than speed: a careless question corrupts
the test.

## Input
A JSON file with 10 items. Each item has:
- `item` — its id
- `title`, `genre`, `story_note`
- `story_paragraphs` — the whole story, one paragraph per entry, each starting with its number `[n]`
- `gold_paragraph_index`, `gold_paragraph` — the paragraph the questions must be answered by
- `original_question` — an existing test question that the gold paragraph answers
- `names_in_paragraph`, `names_in_story` — proper names found automatically (may be incomplete)
- `title_words` — the main words of the title
- `write_false_premise` — true or false

Read the whole story before writing anything for an item.

## What to write for every item

### 1. `reworded`
One question about the SAME fact as `original_question`, answered by the gold paragraph, asked in
different words.
- Use exactly ONE proper name: the name of a character who appears in the gold paragraph (if the
  paragraph names no character, a character of the story). Spell it as the story does and copy it
  into `reworded_name`.
- No other proper name of any kind: no second character, no place, no organisation, no ship, no
  nationality, no era, and never the title.
- Apart from that one name, do not reuse the gold paragraph's nouns, verbs or adjectives. Use
  synonyms or describe things differently ("the old wizard" -> "the elderly spellcaster").
- Never copy more than three consecutive words from the story.
- Prefer other words than those in `title_words`.

### 2. `no_name`
The same question, as asked by someone who remembers what happened but not a single name.
- No proper name at all: no people, places, organisations, ships, artefacts, invented terms,
  nationalities or eras; nothing from `names_in_story`; never the title. Rule of thumb that will be
  checked by a script: after the first word of the question, NO word starts with a capital letter.
- Refer to people and things by role or description ("the lighthouse keeper's daughter", "the
  rebel pilot", "the cursed amulet").
- Because the names are gone, the question must carry enough concrete detail to point to THIS story
  and THIS moment: at least two specific details (who is involved, described by role; where or
  when; what distinctive thing happens). "How does the hero defeat the villain?" is useless: it
  fits a hundred stories.
- Same wording rules as above: your own words, never more than three consecutive words from the
  story, prefer other words than those in `title_words`.

### 3. `false_premise` — only when `write_false_premise` is true (otherwise null)
A question that sounds reasonable for this story but assumes something that does NOT happen in it.
- Use exactly ONE proper name: a real character of this story (copy it into `false_premise_name`).
  No title, no other proper name.
- The assumption must be clearly false for the whole story: an event that never happens, a
  relationship that does not exist, or an outcome opposite to the real one (for example, asking
  why a character betrayed the group when nobody betrays anyone, or how a character died when the
  character survives). It must be plausible for the genre, not absurd.
- Not acceptable: a detail the story merely does not mention but that could be true (the colour of
  a coat, a character's age); something partly true; something that happens to another character.
- `why_false`: one sentence saying what the story says instead.

## Rules for every question
- One sentence, ending with a question mark, at most 40 words, natural English that a reader would
  type.
- Never mention "the paragraph", "the passage", "the text" or "the title". Ask about what happens
  in the story, not about the writing.
- If `original_question` is not really answered by the gold paragraph, ask about the main fact of
  the gold paragraph instead and say so in `note`.

## Before you write the file
Re-read every question against its rules: number of names, capital letters in `no_name`, the
three-consecutive-words rule, the question mark. Fix what breaks a rule.

## Output
Write ONE JSON file (UTF-8) at the output path you were given: a list with one object per item, in
the same order as the input:

    {"item": "...", "reworded": "...?", "reworded_name": "...", "no_name": "...?",
     "false_premise": "...?" or null, "false_premise_name": "..." or null,
     "why_false": "..." or null, "note": ""}

Then reply with the number of items written and the ids of any items where you could not fully
satisfy a rule (one line each, saying which rule).
"""

VERIFIER_INSTRUCTIONS = """\
# Checking test questions for a story search engine

You are checking test questions before they are used to measure a search engine. Someone else
wrote them. Be strict: a wrong question corrupts the measurement, and rejecting a doubtful one costs
nothing. Judge each check on its own; do not assume the questions are good.

## Input
A JSON file: a list of checks. Each check has `qid`, `kind`, `question` and either `paragraph`
(kinds `reworded` and `no_name`) or `story_paragraphs` (kind `false_premise`).

## What to decide

### kind `reworded` or `no_name` — you see ONE paragraph of a story
- `answerable`: "yes" if this paragraph alone contains the answer to the question. "no" if the
  answer is not in the paragraph, is only partly there, or the question assumes something the
  paragraph does not say.
- `specific`: "yes" if the question contains enough concrete detail that it clearly points to one
  particular story and situation. "no" if it is generic and would fit many stories of the same
  kind (for example "How does the hero overcome the final obstacle?").

### kind `false_premise` — you see the WHOLE story
The question is supposed to assume something that does not happen in the story.
- `premise`: "false" if the story clearly does not contain, or contradicts, what the question
  assumes. "true" if the story supports the assumption, even partly. "unclear" if the story is
  merely silent and the assumption could still be true, or you are not sure.

### always
- `reason`: a few words explaining the decision.

## Output
Write ONE JSON file (UTF-8) at the output path you were given: a list with one object per check, in
the same order as the input:

    {"qid": "...", "answerable": "yes" | "no" | null, "specific": "yes" | "no" | null,
     "premise": "false" | "true" | "unclear" | null, "reason": "..."}

Use null for the fields that do not apply to the kind. Then reply with how many checks you wrote and
how many you rejected of each kind.
"""


def jl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def words(text: str) -> list[str]:
    return WORD.findall(text)


def base(tok: str) -> str:
    """A token without its possessive: Isabella's -> Isabella."""
    return re.sub(r"['’]s$", "", tok)


def proper_spans(question: str, name_tokens: set[str]) -> list[str]:
    """Runs of capitalised words = proper names. The first word of a sentence is always
    capitalised, so it only counts when it is one of the story's name words."""
    spans, cur = [], []
    for i, t in enumerate(words(question)):
        b = base(t)
        cap = t[0].isupper() and t not in I_FORMS
        if i == 0:
            # The entity list is rule-based and holds some sentence-initial words ("What"), so a
            # function word never counts as a name at the start of a question.
            cap = b in name_tokens and b.lower() not in STOP
        if cap:
            cur.append(b)
        elif cur:
            spans.append(" ".join(cur))
            cur = []
    if cur:
        spans.append(" ".join(cur))
    return spans


def copied_run(question: str, story_norm: str, n: int = 4) -> str | None:
    """The first run of n consecutive question words that also stands in the story (the writers'
    rule is 'never more than three'). Runs made of function words ('at the end of') are ignored:
    at least two content words are required."""
    ws = [w.lower() for w in words(question)]
    for i in range(len(ws) - n + 1):
        gram = ws[i:i + n]
        if sum(w not in STOP and len(w) > 2 for w in gram) >= 2 and f" {' '.join(gram)} " in story_norm:
            return " ".join(gram)
    return None


def overlap_ex(question: str, paragraph: str, skip: set[str] = frozenset()) -> float:
    """Share of the question's content words that also occur in the gold paragraph (1.0 = all
    copied, 0.0 = fully reworded); `skip` = the allowed name, which is not wording."""
    qw = {w for w in content_words(question) if w not in skip}
    return round(len(qw & set(content_words(paragraph))) / max(len(qw), 1), 3)


def title_words(title: str) -> list[str]:
    return sorted({w.lower() for w in words(title) if len(w) >= 4 and w.lower() not in STOP})


class Data:
    def __init__(self, args):
        self.skip, self.fp_per_batch = args.skip, args.false_premise_per_batch
        self.qs = jl(args.questions)[args.skip:args.skip + args.n]
        self.stories = {s["id"]: s for s in jl(args.stories)}
        self.ents = {e["story_id"]: e["entities"] for e in jl(args.entities)}
        self.dir: Path = args.dir

    def names(self, story_id: int) -> list[str]:
        return [e["name"] for e in self.ents.get(story_id, [])]

    def name_tokens(self, story_id: int) -> set[str]:
        return {base(t) for n in self.names(story_id) for t in words(n)}

    def paragraph(self, q: dict) -> str:
        return self.stories[q["story_id"]]["paragraphs"][q["gold_paragraph"]]["text"]

    def story_norm(self, story_id: int) -> str:
        text = " ".join(p["text"] for p in self.stories[story_id]["paragraphs"])
        return " " + " ".join(w.lower() for w in words(text)) + " "

    def false_premise_items(self) -> set[str]:
        """4 per batch of 10 (positions 0, 2, 5, 7), never two for the same story."""
        picked, used = set(), set()
        for b in range(0, len(self.qs), BATCH):
            chunk = self.qs[b:b + BATCH]
            order = [0, 2, 5, 7] + [1, 3, 4, 6, 8, 9]
            n = 0
            for pos in order:
                if pos >= len(chunk) or n == self.fp_per_batch:
                    continue
                q = chunk[pos]
                if q["story_id"] in used:
                    continue
                used.add(q["story_id"])
                picked.add(q["qid"])
                n += 1
        return picked

    def outputs(self) -> dict[str, dict]:
        """Writer outputs by item; out/fix_NN.json entries override single fields."""
        got: dict[str, dict] = {}
        for f in sorted((self.dir / "out").glob("out_*.json")) + sorted((self.dir / "out").glob("fix_*.json")):
            for o in json.loads(f.read_text(encoding="utf-8")):
                got.setdefault(o["item"], {}).update({k: v for k, v in o.items() if k != "item"})
        return got


# --------------------------------------------------------------------------- #
def cmd_export(d: Data) -> None:
    fp = d.false_premise_items()
    (d.dir / "batches").mkdir(parents=True, exist_ok=True)
    (d.dir / "out").mkdir(parents=True, exist_ok=True)
    for b in range(0, len(d.qs), BATCH):
        items = []
        for q in d.qs[b:b + BATCH]:
            s = d.stories[q["story_id"]]
            para = d.paragraph(q)
            note = []
            if "ending_truncated" in s["flags"]:
                note.append("the source text breaks off mid-sentence at the end")
            if "alternative_twists_appendix" in s["flags"]:
                note.append("the source lists alternative endings after the story; they are not included "
                            "here and are not what happens")
            items.append({
                "item": q["qid"], "story_id": q["story_id"], "title": q["title"], "genre": q["genre"],
                "story_note": "; ".join(note),
                "story_paragraphs": [f"[{i}] {p['text']}" for i, p in enumerate(s["paragraphs"])],
                "gold_paragraph_index": q["gold_paragraph"], "gold_paragraph": para,
                "original_question": q["question"],
                "names_in_paragraph": [n for n in d.names(q["story_id"]) if n in para],
                "names_in_story": d.names(q["story_id"]),
                "title_words": title_words(q["title"]),
                "write_false_premise": q["qid"] in fp,
            })
        (d.dir / "batches" / f"batch_{b // BATCH:02d}.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    (d.dir / "writer_instructions.md").write_text(WRITER_INSTRUCTIONS, encoding="utf-8", newline="\n")
    print(f"{len(d.qs)} items ({len({q['story_id'] for q in d.qs})} stories) -> "
          f"{(len(d.qs) + BATCH - 1) // BATCH} batches in {d.dir / 'batches'}; "
          f"{len(fp)} items also get a false-premise question")


def rule_check(d: Data) -> tuple[dict[str, dict], dict]:
    """Every rule a script can verify. Returns per-question results keyed by the final qid
    (l0000_rw / _nn / _fp) and the summary."""
    got, fp = d.outputs(), d.false_premise_items()
    res: dict[str, dict] = {}
    missing = [q["qid"] for q in d.qs if q["qid"] not in got]
    for q in d.qs:
        o = got.get(q["qid"])
        if not o:
            continue
        sid, para = q["story_id"], d.paragraph(q)
        norm, ntoks = d.story_norm(sid), d.name_tokens(sid)
        story_text = " ".join(p["text"] for p in d.stories[sid]["paragraphs"])
        for kind, suffix in (("reworded", "rw"), ("no_name", "nn"), ("false_premise", "fp")):
            text = (o.get(kind) or "").strip()
            if kind == "false_premise" and q["qid"] not in fp:
                continue
            fails, warns = [], []
            name = (o.get(f"{kind}_name") or "").strip() if kind != "no_name" else ""
            if not text:
                fails.append("missing")
            else:
                if not text.endswith("?") or "\n" in text:
                    fails.append("not one question ending in '?'")
                if len(text.split()) > MAX_WORDS:
                    fails.append(f"too long ({len(text.split())} words)")
                if re.search(r"\b(the|this) (paragraph|passage|text|excerpt)\b|\btitle\b", text, re.I):
                    fails.append("mentions the paragraph / passage / text / title")
                if q["title"].lower() in text.lower():
                    fails.append("contains the title")
                run = copied_run(text, norm)
                if run:
                    fails.append(f"copies 4 consecutive words from the story: '{run}'")
                spans = proper_spans(text, ntoks)
                if kind == "no_name":
                    if spans:
                        fails.append(f"proper name(s): {spans}")
                    low = [n for n in d.names(sid) if re.search(rf"(?<![a-z]){re.escape(n.lower())}(?![a-z])",
                                                                text.lower())]
                    if low and not spans:
                        warns.append(f"lower-case match with a story name: {low}")
                else:
                    if not name:
                        fails.append("no name given")
                    elif name not in text:
                        fails.append(f"name '{name}' is not in the question")
                    elif name not in story_text:
                        fails.append(f"name '{name}' is not in the story")
                    if len(spans) != 1:
                        fails.append(f"{len(spans)} proper names instead of 1: {spans}")
                if kind == "false_premise" and not (o.get("why_false") or "").strip():
                    fails.append("no why_false")
            skip = {w.lower() for w in words(name)}
            ov = overlap_ex(text, para, skip) if text and kind != "false_premise" else None
            if ov is not None and ov > 0.5:
                warns.append(f"word overlap with the gold paragraph {ov}")
            res[f"{q['qid']}_{suffix}"] = {
                "item": q["qid"], "kind": kind, "question": text, "name": name or None, "fails": fails,
                "warns": warns, "overlap": ov,
                "title_words_used": [w for w in title_words(q["title"])
                                     if re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", text.lower())]}
    summary = {"items_expected": len(d.qs), "items_written": len(d.qs) - len(missing), "missing_items": missing,
               "questions": len(res), "failed": sum(bool(r["fails"]) for r in res.values()),
               "by_kind": {k: {"n": sum(r["kind"] == k for r in res.values()),
                               "failed": sum(r["kind"] == k and bool(r["fails"]) for r in res.values())}
                           for k in ("reworded", "no_name", "false_premise")}}
    return res, summary


def cmd_check(d: Data) -> None:
    res, summary = rule_check(d)
    (d.dir / "check.json").write_text(json.dumps({"summary": summary, "questions": res}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(json.dumps(summary, indent=1))
    for qid, r in res.items():
        if r["fails"]:
            print(f"FAIL {qid}: {'; '.join(r['fails'])}\n     {r['question']}")
    n_warn = sum(bool(r["warns"]) for r in res.values())
    print(f"{n_warn} questions with warnings (kept; see check.json)")


def cmd_export_verify(d: Data, n_files: int) -> None:
    res, _ = rule_check(d)
    ok = {qid: r for qid, r in res.items() if not r["fails"]}
    by_item = {q["qid"]: q for q in d.qs}
    checks = []
    for qid, r in ok.items():
        q = by_item[r["item"]]
        c = {"qid": qid, "kind": r["kind"], "question": r["question"]}
        if r["kind"] == "false_premise":
            c["story_paragraphs"] = [p["text"] for p in d.stories[q["story_id"]]["paragraphs"]]
        else:
            c["paragraph"] = d.paragraph(q)
        checks.append(c)
    random.Random(SEED).shuffle(checks)  # the two versions of one item are not read side by side
    (d.dir / "verify").mkdir(parents=True, exist_ok=True)
    (d.dir / "verify_out").mkdir(parents=True, exist_ok=True)
    for f in range(n_files):
        part = checks[f::n_files]
        (d.dir / "verify" / f"verify_{f:02d}.json").write_text(
            json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8")
    (d.dir / "verifier_instructions.md").write_text(VERIFIER_INSTRUCTIONS, encoding="utf-8", newline="\n")
    kinds = collections.Counter(c["kind"] for c in checks)
    print(f"{len(checks)} questions that passed the rule check -> {n_files} files in {d.dir / 'verify'}  {dict(kinds)}")


def cmd_merge(d: Data, out_hard: Path, out_fp: Path, writer: str, verifier: str) -> None:
    res, summary = rule_check(d)
    got = d.outputs()
    verdict: dict[str, dict] = {}
    for f in sorted((d.dir / "verify_out").glob("verify_*.json")):
        for v in json.loads(f.read_text(encoding="utf-8")):
            verdict[v["qid"]] = v
    by_item = {q["qid"]: q for q in d.qs}
    hard, fps, rejected = [], [], []
    # A writer's `note` means the original question was not really answered by the gold paragraph, so
    # the reworded / no-name versions ask the paragraph's main fact instead: that pair is not "the same
    # fact" and the paired comparison should leave it out (it stays in the file, flagged `pair_note`).
    notes = {qid: (got.get(qid, {}).get("note") or "").strip() or None for qid in by_item}
    for q in d.qs:  # the original question of every item, so one file holds all three versions
        hard.append({**q, "question_type": "original", "pair_id": q["qid"], "pair_note": notes[q["qid"]],
                     "overlap": overlap_ex(q["question"], d.paragraph(q))})
    for qid, r in res.items():
        q, v = by_item[r["item"]], verdict.get(qid)
        why = list(r["fails"])
        if not why:
            if v is None:
                why.append("not verified")
            elif r["kind"] == "false_premise":
                if v.get("premise") != "false":
                    why.append(f"verifier: premise {v.get('premise')} ({v.get('reason')})")
            else:
                if v.get("answerable") != "yes":
                    why.append(f"verifier: not answerable from the gold paragraph ({v.get('reason')})")
                # both versions must point to one story: one kept name is no anchor, because a name like
                # "Alex" occurs in dozens of stories, and a question that fits many of them has no single
                # right answer (it would measure the dataset, not retrieval)
                if v.get("specific") != "yes":
                    why.append(f"verifier: not specific ({v.get('reason')})")
        if why:
            rejected.append({"qid": qid, "kind": r["kind"], "question": r["question"], "why": why})
            continue
        rec = {"qid": qid, "question": r["question"], "question_type": r["kind"], "source": "claude",
               "story_id": q["story_id"], "title": q["title"], "genre": q["genre"], "story_type": q["story_type"],
               "pair_id": q["qid"], "pair_note": notes[q["qid"]], "name_used": r["name"],
               "title_words_used": r["title_words_used"], "names_story": False}
        if r["kind"] == "false_premise":
            fps.append({**rec, "gold_paragraph": None, "gold_chunk_ids": [],
                        "why_false": got[q["qid"]].get("why_false")})
        else:
            hard.append({**rec, "gold_paragraph": q["gold_paragraph"], "gold_chunk_ids": q["gold_chunk_ids"],
                         "answer_span": None, "overlap": r["overlap"]})
    for path, rows in ((out_hard, hard), (out_fp, fps), (d.dir / "rejected.jsonl", rejected)):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    kinds = ("original", "reworded", "no_name")
    by_kind = {k: [h for h in hard if h["question_type"] == k] for k in kinds}
    kept = {h["qid"] for h in hard} | {h["qid"] for h in fps}
    triples = sum(1 for q in d.qs if f"{q['qid']}_rw" in kept and f"{q['qid']}_nn" in kept)
    rej_kind = collections.Counter(r["kind"] for r in rejected)
    rej_rule = sum(1 for r in rejected if not r["why"][0].startswith(("verifier", "not verified")))
    L = ["# Harder retrieval question set — how it was built", "",
         f"- Source: questions {d.skip + 1}-{d.skip + len(d.qs)} of `questions_llm_clean.jsonl` "
         f"({len({q['story_id'] for q in d.qs})} stories, {len({q['genre'] for q in d.qs})} genres); each gold "
         "paragraph is asked three ways (original / reworded with one name / no name), plus false-premise questions.",
         f"- Written by {writer}; checked by {verifier}, which did not write them and did not see the writers' notes. "
         "Not the deployed model's output.",
         f"- Written: {summary['questions']} questions. Rejected {len(rejected)}: {rej_rule} by the rule check, "
         f"{len(rejected) - rej_rule} by the verifiers ({dict(rej_kind)}).",
         f"- Complete triples (original + reworded + no_name all kept): **{triples}** of {len(d.qs)}.", "",
         "| version | questions | median word overlap with the gold paragraph | share with overlap > 0.5 | "
         "contain a proper name | use a title word |", "|---|---|---|---|---|---|"]
    for k in kinds:
        rows = by_kind[k]
        ov = [h["overlap"] for h in rows]
        named = sum(bool(proper_spans(h["question"], d.name_tokens(h["story_id"]))) for h in rows)
        tw = sum(bool([w for w in title_words(h["title"])
                       if re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", h["question"].lower())]) for h in rows)
        L.append(f"| {k} | {len(rows)} | {statistics.median(ov):.2f} | {sum(o > 0.5 for o in ov) / len(ov):.0%} | "
                 f"{named / len(rows):.0%} | {tw / len(rows):.0%} |")
    L += ["", f"False-premise questions kept: **{len(fps)}** (one character name, an event that does not happen).", "",
          "Word overlap = share of the question's content words that also occur in the gold paragraph "
          "(the one allowed name is not counted for `reworded`).", "",
          *([f"Items flagged by a writer (the original question is not fully answered by its gold paragraph, "
             f"so the three versions are not the same fact; leave them out of paired comparisons): "
             f"{', '.join(sorted(k for k, v in notes.items() if v))}.", ""] if any(notes.values()) else []),
          "## Sample to read by hand (20 random questions, seed 42)", "",
          "| ok? | qid | version | question | gold paragraph (start) / why the premise is false |", "|---|---|---|---|---|"]
    pool = [h for h in hard if h["question_type"] != "original"] + fps
    for h in random.Random(SEED).sample(pool, min(20, len(pool))):
        ref = (h.get("why_false") or "") if h["question_type"] == "false_premise" else \
            d.paragraph(by_item[h["pair_id"]])[:220].replace("\n", " ") + "…"
        L.append(f"| | {h['qid']} | {h['question_type']} | {h['question']} | {ref} |".replace("|…", "…"))
    L += ["", "## Rejected", ""] + [f"- `{r['qid']}` ({r['kind']}): {'; '.join(r['why'])} — {r['question']}"
                                    for r in rejected]
    (d.dir / "set_report.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    (d.dir / "meta.json").write_text(json.dumps(
        {"writer": writer, "verifier": verifier, "items": len(d.qs), "written": summary["questions"],
         "rejected": len(rejected), "kept": {k: len(v) for k, v in by_kind.items()} | {"false_premise": len(fps)},
         "complete_triples": triples}, indent=1), encoding="utf-8")
    print(f"{out_hard}: {len(hard)} questions " + str({k: len(v) for k, v in by_kind.items()}))
    print(f"{out_fp}: {len(fps)} false-premise questions")
    print(f"rejected {len(rejected)} ({rej_rule} rules, {len(rejected) - rej_rule} verifiers); "
          f"complete triples {triples}/{len(d.qs)}; report {d.dir / 'set_report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["export", "check", "export-verify", "merge"])
    ap.add_argument("--questions", type=Path, default=Path("artifacts/eval/questions_llm_clean.jsonl"))
    ap.add_argument("--stories", type=Path, default=Path("artifacts/dataset/stories_clean.jsonl"))
    ap.add_argument("--entities", type=Path, default=Path("artifacts/chunks_shift_meta/story_entities.jsonl"))
    ap.add_argument("--n", type=int, default=100, help="N existing questions = N gold paragraphs")
    ap.add_argument("--skip", type=int, default=0,
                    help="leave out the first SKIP questions (the held-out set uses --skip 100 --n 70)")
    ap.add_argument("--false-premise-per-batch", type=int, default=4,
                    help="false-premise questions per batch of 10 items (0 = none)")
    ap.add_argument("--dir", type=Path, default=Path("artifacts/eval/hard_set"))
    ap.add_argument("--verify-files", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("artifacts/eval/questions_hard.jsonl"))
    ap.add_argument("--out-false-premise", type=Path, default=Path("artifacts/eval/questions_false_premise.jsonl"))
    ap.add_argument("--writer", default="Claude Sonnet (Claude Code subagents)")
    ap.add_argument("--verifier", default="Claude Opus (Claude Code subagents)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Data(args)
    if args.cmd == "export":
        cmd_export(d)
    elif args.cmd == "check":
        cmd_check(d)
    elif args.cmd == "export-verify":
        cmd_export_verify(d, args.verify_files)
    else:
        cmd_merge(d, args.out, args.out_false_premise, args.writer, args.verifier)


if __name__ == "__main__":
    main()
