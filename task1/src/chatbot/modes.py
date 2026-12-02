#!/usr/bin/env python3
"""
modes.py — explicit Lookup and Summarize modes next to the normal chat (Task 3)
==============================================================================

Why
---
On CPU every question first pays for the LLM router (~3.8 s, Task 3 step 4). For two
kinds of request the user can simply say what they want, so the app offers a mode
selector next to the chat box:

    Chat       (default) the Task 1 pipeline, unchanged — LLM router → metadata / clarify /
               story / theme / detail → hybrid → rerank → answer. Natural-language questions
               keep everything the router does (id / title scoping, ambiguity, follow-ups,
               refusals), so the Task 1 evaluation still describes this path.
    Lookup     SQLite only — no LLM, no embeddings, no vector search, no reranker.
               The input is a story id, a genre or a title.
    Summarize  SQLite → the story's full text → the same LLM call Task 1 uses for a story
               summary (Chatbot._story: same prompt, same notes about truncated stories /
               alternative endings) → cached in a small SQLite file, so a repeated request
               costs no LLM call. No vector search, no reranker.

Decided with the user 2026-11-30: the router stays in Chat mode (removing it would break
scoping, clarification, follow-ups and refusals, and the brief's own example questions are
natural language); the two modes are fast paths beside it. Summaries are generated on the
first request and cached (not precomputed).

Both modes return the chatbot's own `Answer`, so the UI shows them like any other answer.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

from chatbot import Answer, _row
from db_checks import Intent

SUMMARY_PROMPT_VERSION = "v1"  # bump when the summary question or Chatbot.SYSTEM changes
# Label under which the offline batch stores its summaries. A fixed label (not the LLM's name, which for
# llama.cpp contains the server URL) lets any deployment find them, whatever port or runtime it uses.
PRECOMPUTED_MODEL = "precomputed:Qwen3.5-4B"
PRECOMPUTED_CLAUDE = "precomputed:Claude"  # written by Claude (claude_summaries.py); preferred when present
ID_RE =re.compile(r"^\s*(?:story\s*)?(?:id\s*[:#]?\s*)?(\d{1,7})\s*$", re.I)


# ----------------------------------------------------------------------------- #
# resolving what the user typed
def _resolve(bot, query: str) -> tuple[str, list[dict] | int | str | None]:
    """→ (kind, value): ("id", story) · ("missing_id", n) · ("invalid_id", n) ·
    ("genre", name) · ("genres", [names]) · ("titles", [stories]) · ("none", None)."""
    ix, q = bot.ix, query.strip()
    m = ID_RE.match(q)
    if m:
        n = int(m.group(1))
        s = ix.story(n)
        if s is None:
            return "missing_id", n
        return ("id", s) if s["valid"] else ("invalid_id", n)
    genres = list(ix.genre_counts())
    low = q.lower().removesuffix(" stories").removesuffix(" story").strip()
    exact = [g for g in genres if g.lower() == low]
    if exact:
        return "genre", exact[0]
    titles = ix.stories_by_title(q, limit=8)
    exact_t = [s for s in titles if s["title_lower"] == q.lower()]
    if exact_t:
        return "titles", exact_t
    partial_g = [g for g in genres if low and low in g.lower()]
    if partial_g and not titles:
        return "genres", partial_g
    if titles:
        return "titles", titles
    return ("genres", partial_g) if partial_g else ("none", None)


def _card(s: dict) -> str:
    """One story as a short card: everything the database knows, no generated text."""
    notes = []
    if s["ending_truncated"]:
        notes.append("the text breaks off mid-sentence in the source")
    if s["has_alternative_endings"]:
        notes.append("the source lists alternative twist endings after the story")
    first = re.split(r"(?<=[.!?])\s", " ".join(s["text"].split()), maxsplit=1)[0]
    first = first if len(first) <= 220 else first[:217].rsplit(" ", 1)[0] + "…"
    kind = "flash fiction" if s["story_type"] == "flash_fiction" else "full story"
    out = (f"**{s['title']}** — id {s['story_id']} · {s['genre']} · {kind}, {s['n_words']:,} words\n"
           f"Opening: “{first}”")
    return out + (f"\nNote: {'; '.join(notes)}." if notes else "")


def _intent(kind: str, query: str, **kw) -> Intent:
    return Intent(route=kind, question=query, decided_by="ui-mode", **kw)


# ----------------------------------------------------------------------------- #
# Lookup: SQLite only
def lookup(bot, query: str) -> Answer:
    t0 = time.perf_counter()
    kind, val = _resolve(bot, query)
    it = _intent("metadata", query, wants=f"lookup:{kind}", reason="Lookup mode: database query, no model")
    if kind == "id":
        text, rows = _card(val), [_row(val)]
    elif kind == "missing_id":
        lo, hi = bot.router.id_range
        text, rows = (f"No story has id {val}. Ids are not row numbers — they run from {lo} to {hi}. "
                      "Try a title or a genre."), []
    elif kind == "invalid_id":
        text, rows = (f"Record {val} is not a story: it is the instruction text that was used to generate "
                      "the dataset, left in by mistake."), []
    elif kind == "genre":
        stories = [s for s in bot.ix.stories_by_genre(val) if s["valid"]]
        text = f"{len(stories)} {val} stories:\n" + "\n".join(
            f"  • {s['title']} ({s['story_id']})" for s in stories)
        rows = [_row(s) for s in stories]
    elif kind == "genres":
        counts = bot.ix.genre_counts()
        text = "No genre is called exactly that. Genres containing it:\n" + "\n".join(
            f"  • {g} ({counts[g]} stories)" for g in val) + "\nLook up one of them by its full name."
        rows = []
    elif kind == "titles":
        if len(val) == 1:
            text = _card(val[0])
        else:
            same = len({s["title_lower"] for s in val}) == 1
            head = (f"Two different stories share the title “{val[0]['title']}”:" if same
                    else f"{len(val)} titles match “{query.strip()}”:")
            text = head + "\n\n" + "\n\n".join(_card(s) for s in val)
        rows = [_row(s) for s in val]
    else:
        text, rows = (f"Nothing matches “{query.strip()}” — no story id, genre or title. Lookup needs an id "
                      "(e.g. 457580), a genre (e.g. Science Fiction) or a title. For questions about what "
                      "happens in a story, use Chat mode."), []
    return Answer(text, it, rows, timings={"lookup": (time.perf_counter() - t0) * 1000})


# ----------------------------------------------------------------------------- #
# Summarize: SQLite → LLM (cached)
class SummaryCache:
    """story_id + model + prompt version → summary, in its own small SQLite file. The index
    database stays read-only (it is a build artifact); this one is runtime state."""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS summaries (
            story_id INTEGER, model TEXT, prompt_version TEXT, summary TEXT, llm_ms REAL, created TEXT,
            PRIMARY KEY (story_id, model, prompt_version))""")
        self.db.commit()

    def get(self, story_id: int, model: str) -> str | None:
        r = self.db.execute("SELECT summary FROM summaries WHERE story_id=? AND model=? AND prompt_version=?",
                            (story_id, model, SUMMARY_PROMPT_VERSION)).fetchone()
        return r[0] if r else None

    def put(self, story_id: int, model: str, summary: str, llm_ms: float) -> None:
        self.db.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?,?,?,datetime('now'))",
                        (story_id, model, SUMMARY_PROMPT_VERSION, summary, llm_ms))
        self.db.commit()


def summarize(bot, query: str, cache: SummaryCache | None) -> Answer:
    t0 = time.perf_counter()
    kind, val = _resolve(bot, query)
    if kind == "titles" and len(val) == 1:
        kind, val = "id", val[0]
    if kind != "id":
        # not exactly one story: say why, using Lookup's wording, and let the user pick by id
        a = lookup(bot, query)
        if kind in ("titles", "genre"):
            a.text = "Summarize needs exactly one story. " + ("Pick one by its id:\n\n" + a.text)
        a.intent.reason = "Summarize mode: the input did not identify exactly one story"
        return a
    s = val
    model = getattr(bot.llm, "name", "llm")
    it = _intent("story", f"Summarize the story \"{s['title']}\".", wants="summary", story_ids=[s["story_id"]],
                 reason="Summarize mode: whole story from the database → LLM (no retrieval)")
    hit = None
    if cache:  # live-generated summary first, then the offline batch (precompute_summaries.py)
        hit = (cache.get(s["story_id"], PRECOMPUTED_CLAUDE) or cache.get(s["story_id"], PRECOMPUTED_MODEL)
               or cache.get(s["story_id"], model))
    if hit is not None:
        if bot.on_token:  # a streaming UI still receives the text
            bot.on_token(hit)
        return Answer(hit, it, [_row(s)], timings={"cache": (time.perf_counter() - t0) * 1000})
    a = bot._story(it)  # Task 1's whole-story LLM call, unchanged
    a.intent = it
    if cache and a.text.strip() and model != "none":  # never cache the no-model placeholder
        cache.put(s["story_id"], model, a.text, a.timings.get("llm", 0.0))
    return a
