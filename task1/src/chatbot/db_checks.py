#!/usr/bin/env python3
"""
db_checks.py — what the database knows, used to confirm what the LLM router extracts
===================================================================================

The chatbot's router is the LLM (llm_router.py): it reads a question and says
what it asks for and which ids / title / genre / names it mentions. A small
model can invent a plausible title or id, so none of those values is used until
the database confirms it. This module holds those confirmations. It never
decides a route.

    StoryDB.ids_in(q)          ids actually typed in the question: real, missing ("523"),
                               or the one invalid record (the leaked prompt)
    StoryDB.match_title(text)  a real title (exact after normalising, else a strict
                               fuzzy match); a shared title returns both stories
    StoryDB.titles_in(q)       a title quoted in, or contained in, the question
    StoryDB.genres             the 99 genres, by lower-cased name
    StoryDB.name_stories(ns)   the stories a character / place name occurs in
    name_scope(q, ents)        what those names do to the search: prefer their
                               stories, ask which story, or nothing

`Intent` is the router's decision, which the chatbot's handlers act on.

Lessons kept from the earlier rule router (measured, see docs/task1_chatbot.md):
- A bare 4–6 digit number is not an id ("the year 2250"): only "id/story/#
  <n>", or a bare number that is a real story id, counts.
- `'` is an apostrophe far more often than a quote mark ("Thorn's"): single
  quotes only count at word boundaries, and title matching never uses a loose
  fuzzy cutoff (0.5 matched three random stories).
- Two titles belong to two stories each: a title maps to a *list* of ids.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

# ids: explicit ("id 523", "story #457580", "story number 12") or bare-but-real
EXPLICIT_ID_RE = re.compile(r"(?:\b(?:id|story|number|no\.?)|#)\s*(?:id|number|no\.?)?\s*[:#]?\s*(\d{1,7})\b",
                            re.I)
BARE_NUM_RE = re.compile(r"(?<![\w.])(\d{4,6})(?![\w.])")
YEAR_CONTEXT_RE = re.compile(r"\b(year|in|since|by|until|circa|around|century)\s+$", re.I)
# double / curly quotes anywhere; straight single quotes only at word boundaries
QUOTED_RE = re.compile(r"[\"“”]([^\"“”]{3,90})[\"“”]|(?<!\w)['‘](.{3,90}?)['’](?!\w)")

CLARIFY_NAME_STORIES = 5   # a name in more stories than this pins nothing
CANDIDATE_NAME_STORIES = 3  # a name in this many stories or fewer narrows the search

_SCOPE_STOP = set("""what who whom why how when where which does did do is was are were the and for with from that this
there their they them his her him she its into about after before during have has had been being will would could
should can any some all story stories tell me please happen happens happened""".split())


def norm_title(s: str) -> str:
    """Lowercase, straight apostrophes, punctuation to spaces, single spaces —
    so 'The Shadows of St. Augustine' matches 'the shadows of st augustine'."""
    s = s.lower().replace("’", "'").replace("‘", "'")
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def name_scope(question: str, ents: list[tuple[str, int, list[int]]]):
    """Decide what character names do to the search.

    Returns ("prefer", story_ids), ("clarify", (name, n_stories)) or None (search all).
      - several names: the stories containing ALL of them (Amelia AND Thomas co-occur in
        few stories, although each alone is in dozens) → preferred, if 1–3 stories
      - a rare name (≤ 3 stories) → its stories preferred
      - only very common names (> 5 stories) AND the question is little more than the
        name ("Who is Sarah?", "What happens to Sarah?") → ask which story
      - otherwise search everything: a specific question ("What internal transformation
        occurs in Thomas as he engages with his studies?") carries enough content for
        search + rerank to find its story. Asking back there was wrong in 9 of 24 open
        detail questions of the end-to-end set (2026-11-27)."""
    if not ents:
        return None
    if len(ents) > 1:
        both = set(ents[0][2]).intersection(*[set(e[2]) for e in ents[1:]])
        if 1 <= len(both) <= CANDIDATE_NAME_STORIES:
            return ("prefer", sorted(both))
    rare = [e for e in ents if e[1] <= CANDIDATE_NAME_STORIES]
    if rare:
        return ("prefer", sorted({s for e in rare for s in e[2]}))
    if all(e[1] > CLARIFY_NAME_STORIES for e in ents):
        name_words = {w.lower() for e in ents for w in re.findall(r"[A-Za-z]+", e[0])}
        content = [w for w in re.findall(r"[a-z]{3,}", question.lower())
                   if w not in _SCOPE_STOP and w not in name_words]
        if len(content) <= 2:
            name, n, _ = max(ents, key=lambda e: e[1])
            return ("clarify", (name, n))
    return None


@dataclass
class Intent:
    route: str                                   # metadata | story | theme | detail | clarify
    question: str
    wants: str | None = None                     # count | list | stats | genre_of | summary | missing_id | invalid_id | compare
    story_ids: list[int] = field(default_factory=list)       # hard scope
    candidate_ids: list[int] = field(default_factory=list)   # soft scope (rare names)
    genre: str | None = None
    entities: list[str] = field(default_factory=list)
    ambiguous: tuple[str, int] | None = None     # (name or title, number of stories)
    missing_id: int | None = None
    from_session: bool = False
    reason: str = ""
    decided_by: str = "llm"                      # llm | llm-fallback | rules (the eval baseline only)

    def __str__(self) -> str:
        bits = [self.route.upper()]
        if self.wants:
            bits.append(self.wants)
        if self.story_ids:
            bits.append(f"stories={self.story_ids[:4]}")
        if self.candidate_ids:
            bits.append(f"prefer={self.candidate_ids[:4]}")
        if self.genre:
            bits.append(f"genre={self.genre!r}")
        if self.entities:
            bits.append(f"names={self.entities[:3]}")
        if self.from_session:
            bits.append("(from last turn)")
        return " ".join(bits) + (f" — {self.reason}" if self.reason else "")


class StoryDB:
    """Lookup tables built once from SQLite (999 stories: milliseconds, a few hundred KB)."""

    def __init__(self, index):
        self.ix = index
        db = index.db
        self.genres = {g.lower(): g for g in index.genre_counts()}
        self.titles: dict[str, list[int]] = {}
        for r in db.execute("SELECT title, story_id FROM stories WHERE valid = 1"):
            self.titles.setdefault(norm_title(r["title"]), []).append(r["story_id"])
        # also without a leading "the": "summarise Voyage of the Sea Serpent"
        for t, ids in list(self.titles.items()):
            if t.startswith("the ") and len(t) > 14:
                self.titles.setdefault(t[4:], ids)
        self.valid_ids = {r[0] for r in db.execute("SELECT story_id FROM stories WHERE valid = 1")}
        self.all_ids = {r[0]: bool(r[1]) for r in db.execute("SELECT story_id, valid FROM stories")}
        lo, hi = db.execute("SELECT MIN(story_id), MAX(story_id) FROM stories").fetchone()
        self.id_range = (lo, hi)

    def ids_in(self, q: str) -> tuple[list[int], int | None, list[int]]:
        """(valid ids, a missing id, invalid ids) typed in the question. Explicit mentions
        count whether or not the story exists; a bare number only when it is a real id and
        is not preceded by a year-like word."""
        found: list[int] = []
        missing = None
        invalid: list[int] = []
        spans = []
        for m in EXPLICIT_ID_RE.finditer(q):
            n = int(m.group(1))
            spans.append(m.span(1))
            if n in self.valid_ids:
                found.append(n)
            elif n in self.all_ids:
                invalid.append(n)
            else:
                missing = n
        for m in BARE_NUM_RE.finditer(q):
            if any(a <= m.start(1) < b for a, b in spans):
                continue
            n = int(m.group(1))
            if n < 3000 and YEAR_CONTEXT_RE.search(q[:m.start(1)]):
                continue  # "in 1200", "the year 2250"; a 5–6 digit number is never a year
            if n in self.valid_ids and n not in found:
                found.append(n)
            elif n in self.all_ids and not self.all_ids[n]:
                invalid.append(n)
        return found, missing, invalid

    def match_title(self, text: str) -> list[int]:
        t = norm_title(text)
        if t in self.titles:
            return list(self.titles[t])
        close = difflib.get_close_matches(t, list(self.titles), n=1, cutoff=0.85)
        return list(self.titles[close[0]]) if close else []

    def titles_in(self, q: str) -> list[int]:
        """Quoted text first; then the longest known title contained in the
        question; then a strict fuzzy match of the question minus its question
        words. A shared title returns both stories."""
        for m in QUOTED_RE.finditer(q):
            hits = self.match_title(m.group(1) or m.group(2))
            if hits:
                return hits
        low = f" {norm_title(q)} "
        contained = [t for t in self.titles if len(t) > 10 and f" {t} " in low]
        if contained:
            return list(self.titles[max(contained, key=len)])
        core = re.sub(r"^(?:(?:what|who|why|how|is|was|does|did|tell me|summari[sz]e|describe|"
                      r"give me|a|an|the|summary|of|about|story|plot)\s+)+", "", norm_title(q))
        core = re.sub(r"\s+(?:about|story|plot|summary)$", "", core)
        return self.match_title(core) if len(core) > 10 else []

    def name_stories(self, name: str) -> list[int]:
        """Valid stories whose entity table holds this name (case-insensitive)."""
        return [r[0] for r in self.ix.db.execute(
            "SELECT DISTINCT e.story_id FROM entities e JOIN stories s USING (story_id) "
            "WHERE e.name_lower = ? AND s.valid = 1", (name.lower(),))]


__all__ = ["Intent", "StoryDB", "name_scope", "norm_title", "CLARIFY_NAME_STORIES", "CANDIDATE_NAME_STORIES"]
