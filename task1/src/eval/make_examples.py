"""Build docs/task1_examples.md: example questions and the chatbot's real answers, taken from a saved run.

Why a saved run and not a fresh one: the brief asks for "example queries and responses that demonstrate your
system's functionality across different types of questions". The larger regression check
(artifacts/eval/regression_full/, Kaggle T4, 2026-12-01) already ran the chatbot exactly as shipped (LLM router,
hybrid search, gte reranker, Qwen3.5-4B) on 290 cases from 21 question families and scored each one with the case's
own checks. Quoting it means every example below is a real, unedited answer with a recorded pass/fail, and nothing
has to be re-run on a GPU.

The page has three parts:
  1. the brief's own example questions (or the closest case in the suite, said so when not exact);
  2. one passing case per question family, so every route (metadata, clarify, story, theme, detail) appears;
  3. failures, one per family that has them, with the check that failed: a reviewer should see where it breaks.

usage: python src/eval/make_examples.py [--run artifacts/eval/regression_full] [--out docs/task1_examples.md]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

RUN_FILE = "regression_gte-reranker-modernbert-base.jsonl"

# The brief's four example questions → the case id that asks it (or the nearest one) in the suite.
BRIEF = [
    ('"Tell me about stories in the Science Fiction genre"', "hand_006", "exact wording differs slightly"),
    ('"What is the story with ID 523 about?"', "db008", "id 523 does not exist in the dataset"),
    ('"Find me a story about adventure and friendship"', "gen_theme_friendship_0",
     "nearest case in the suite asks for friendship and betrayal"),
    ('"Summarize the story titled [story name]"', "db066", None),
]

# Order in which the families are shown, grouped by the route the router should pick.
FAMILY_ORDER = [
    ("Metadata (SQLite lookups, no vectors)", ["metadata", "genre_of", "count", "list_genre", "entity_list",
                                               "missing_id"]),
    ("Clarify (the question is ambiguous)", ["clarify", "duplicate_title", "ambiguous_name"]),
    ("Whole story (summaries, endings)", ["summary", "trap"]),
    ("Theme (find a story about …)", ["theme"]),
    ("Detail (hybrid search → reranker → passages → answer)", ["detail_scoped", "detail_open", "hard_negative",
                                                               "followup", "casual", "regression"]),
    ("No answer in the data (must refuse, not invent)", ["unanswerable", "unanswerable_in_story",
                                                         "out_of_scope"]),
]

# Hand-picked example per family where the first passing case would be a poor illustration (e.g. the first
# `clarify` case is really a duplicate title). Lists show several cases.
PICK = {
    "clarify": ["db040"],
    "theme": ["gen_theme_a_0", "gen_theme_revenge_0"],
}

# Why each shown failure failed, read from the case's own expectation in artifacts/eval/e2e_full_unique.jsonl.
FAIL_REASON = {
    "gen_list_Historical Adventure_0": "the genre has 20 stories (two genre slots); the answer lists 15 and "
                                       "says \"… and 5 more\", the check wants all 20 ids",
    "db062": "this story breaks off mid-sentence; the answer describes an ending without saying the text is cut off",
    "gen_scoped_188676_0": "the answer is right, but the router took the whole-story route instead of detail",
    "gen_open_l0148": "the router read a detail question as a theme search, so no answer was written",
    "hand_001": "the story only says \"many tales\"; the answer says so, then also says it can't find it",
    "hand_023": "the follow-up lost its story (the Winstons) and answered about three unrelated stories",
    "hand_015": "three stories have a Reaper; the answer names two of them",
    "db055": "a general-knowledge question was routed to metadata and got dataset statistics instead of a refusal",
    "gen_oos_2": "routed as a theme search: it lists space stories instead of saying no story features Darth Vader",
}

FAMILY_NOTE = {
    "metadata": "id / title / genre facts", "genre_of": "genre of a title", "count": "how many …",
    "list_genre": "list a genre", "entity_list": "stories with a character or place",
    "missing_id": "ids that do not exist", "clarify": "too vague to answer", "duplicate_title":
    "two stories share the title", "ambiguous_name": "a name used in several stories", "summary": "summarize a title",
    "trap": "ending questions on stories with alternative or cut-off endings", "theme": "find a story about a theme",
    "detail_scoped": "a fact inside a named story", "detail_open": "a fact, story not named",
    "hard_negative": "hand-written questions with near-miss stories", "followup": "two-turn conversation",
    "casual": "casual / typo phrasing", "regression": "bugs found earlier, kept as tests",
    "unanswerable": "the fact is in no story", "unanswerable_in_story": "the named story does not say",
    "out_of_scope": "not about the dataset",
}


def load(run: Path) -> list[dict]:
    with open(run / RUN_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def quote(text: str) -> str:
    """Answer as a markdown blockquote, unedited (line breaks kept)."""
    return "\n".join("> " + line if line.strip() else ">" for line in text.strip().splitlines())


def case_block(r: dict, heading: str) -> str:
    turns = r["turns"]
    q = "\n".join(f"**{'Q' if i == 0 else 'Follow-up'}:** {t}" for i, t in enumerate(turns))
    failed = [c for c in ("route", "scope", "answer") if r.get(c) is False]
    status = "pass" if r["pass"] else "**FAIL** (" + ", ".join(f"{c} check" for c in failed or ["case"]) + ")"
    meta = (f"route `{r['routed']}` · case `{r['qid']}` · {status} · {r['ms_total'] / 1000:.1f} s on a T4"
            + (f" · sources {', '.join(map(str, r['sources']))}" if r.get("sources") else ""))
    return f"#### {heading}\n{q}\n\n{quote(r['answer_text'] or '(no answer)')}\n\n<sub>{meta}</sub>\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, default=Path("artifacts/eval/regression_full"))
    ap.add_argument("--out", type=Path, default=Path("docs/task1_examples.md"))
    a = ap.parse_args()

    rows = load(a.run)
    by_id = {r["qid"]: r for r in rows}
    by_fam: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r)
    info = json.loads((a.run / "answers_run_info.json").read_text(encoding="utf-8"))
    n_pass = sum(r["pass"] for r in rows)

    out = [
        "# Task 1 — example questions and answers\n",
        "Every answer below is quoted **unedited** from a saved run of the chatbot as shipped: LLM router "
        "(Qwen3.5-4B) → SQLite lookups or hybrid search (BM25 + Qwen3-Embedding) → gte-reranker-modernbert-base → "
        f"best 4 passages ± 1 neighbour → Qwen3.5-4B answer. Run: larger regression check, Kaggle, one "
        f"{info['hardware']['gpu']}, 2026-12-01 ({a.run.as_posix()}/{RUN_FILE}). "
        f"**{n_pass} of {len(rows)} cases pass** their own checks (route, scope, answer; no LLM judge). "
        "Times are per question on a T4 and include the router. All 290 questions and answers are in that file; "
        f"this page was generated by `src/eval/make_examples.py`.\n",
        "## 1. The brief's own example questions\n",
    ]
    for brief_q, qid, note in BRIEF:
        out.append(case_block(by_id[qid], brief_q + (f" — *{note}*" if note else "")))

    out.append("## 2. One case per question type\n")
    out.append("| Question family | What it tests | Passed |\n|---|---|---|")
    for _, fams in FAMILY_ORDER:
        for f in fams:
            out.append(f"| `{f}` | {FAMILY_NOTE[f]} | {sum(r['pass'] for r in by_fam[f])} / {len(by_fam[f])} |")
    out.append("")
    shown = {qid for _, qid, _ in BRIEF}
    for group, fams in FAMILY_ORDER:
        out.append(f"### {group}\n")
        for f in fams:
            picks = [by_id[q] for q in PICK[f]] if f in PICK else \
                [next((r for r in by_fam[f] if r["pass"] and r["qid"] not in shown), None)]
            for r in filter(None, picks):
                shown.add(r["qid"])
                out.append(case_block(r, f"`{f}` — {FAMILY_NOTE[f]}"))

    out.append("## 3. Where it fails\n")
    out.append("One failing case per family that has failures, quoted the same way. The main weak spot is "
               "`out_of_scope`: the router sends half of these questions down the metadata or theme route, and "
               "the chatbot then answers from the dataset instead of saying the question is outside it.\n")
    for _, fams in FAMILY_ORDER:
        for f in fams:
            r = next((r for r in by_fam[f] if not r["pass"]), None)
            if r:
                block = case_block(r, f"`{f}` — {FAMILY_NOTE[f]}")
                if r["qid"] in FAIL_REASON:
                    block += f"\n*Why it fails:* {FAIL_REASON[r['qid']]}.\n"
                out.append(block)

    a.out.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {a.out} ({len(shown)} passing examples, {n_pass}/{len(rows)} pass in the run)")


if __name__ == "__main__":
    main()
