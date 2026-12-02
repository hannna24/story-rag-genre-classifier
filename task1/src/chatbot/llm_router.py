#!/usr/bin/env python3
"""
llm_router.py — the answer LLM decides what a question needs
============================================================

Why an LLM router
-----------------
The first router was rules (now src/eval/rule_router.py, an evaluation
baseline only). It kept failing on phrasings nobody wrote a rule for:
"how many children do the Winstons have?" read as a dataset count, "how many
stories did the grandfather tell Thorn?" likewise, "tell me about the Science
Fiction stories" sent to chunk search. Each fix was one more pattern, and users
phrase questions in ways no pattern list anticipates. Understanding what a
question *asks for* is a language task, so a language model does it.

Division of labour — the LLM understands, the database confirms
---------------------------------------------------------------
    1. LLM (Qwen3.5-4B, the model already loaded for answers: no extra memory,
       no external API) reads the question and returns one JSON object:
         {"route", "wants", "story_ids", "title", "genre", "names", "followup"}
    2. Every value is checked against the database (db_checks.py) before it is used:
         - a story id must appear in the question AND exist (else: "no such id")
         - a title must match a real title (strict fuzzy match, never loose)
         - a genre must be one of the 99 (else dropped; a partial name like
           "Romance" is handled by the count answer, which lists related genres)
         - a name is looked up in the entity table: in ≤ 3 stories it narrows the
           search softly, in > 5 stories with nothing else to go on → CLARIFY
       A small model can invent a plausible title or id; this step means it
       cannot invent a fact, only a route.
    3. The decision is an `Intent` (db_checks.py) that the chatbot's handlers
       (metadata / story / theme / detail / clarify) act on.

Things the LLM is never asked to decide, because the database knows them:
whether an id exists, whether a title is shared by two stories, whether a name
is ambiguous. Those are applied after the LLM answers.

Failure: invalid JSON, an exception, or an empty answer → DETAIL search scoped by
whatever the database could confirm in the question (`decided_by="llm-fallback"`).
DETAIL answers most questions reasonably, so a router failure degrades the
answer instead of breaking it. With no LLM loaded (`--llm none`, retrieval-only
debugging) every question takes this same path.

Cost: one extra LLM call per question (~350 prompt tokens, ≤ 80 generated,
greedy, thinking off). The system prompt is fixed, so on CPU it can be cached
(llama.cpp prompt cache) — measured in Task 3.

This is the chatbot's only router. The rule baseline is compared against it in
src/eval/eval_router.py and src/eval/eval_e2e.py (`--router(s) rules,llm`).
"""
from __future__ import annotations

import difflib
import json
import re

from db_checks import Intent, StoryDB, name_scope

SYSTEM = """You are the router of a chatbot that answers questions about a collection of 999 short stories.
Each story has an id (a number), a title, a genre (99 genres) and text. You do NOT answer the question.
You decide what kind of answer it needs and copy out what it mentions. Reply with ONE line of compact
JSON and nothing else. Keys: r=route, w=wants, id=story ids, t=title, g=genre, n=names, f=followup.
Leave out every key that is empty, null or false.

r and w:
- "metadata": answered from the catalogue (ids, titles, genres, counts), not from story text.
    w: "title_of" (the title of a story id) | "genre_of" (the genre or kind of a story) |
       "count" (how many stories / stories in a genre / stories mentioning a name) |
       "list" (which stories are in a genre / mention a name / where a name shows up) |
       "genre_overview" (tell me about / describe the stories of a whole genre) |
       "stats" (most common genre, longest or shortest story, how many stories or genres in total)
- "story": needs one whole story. w: "summary" (summarise / what is it about) | "compare" (two named stories)
- "theme": find stories by topic or premise ("is there a story about a haunted house?",
           "how many stories are about pirates?"). w: "theme"
- "detail": a fact from inside a story: who, what, why, how, how many of something IN the story, or
           "tell me about <a character>" (with or without a story named). No w.

id: numbers that refer to a story (not years like "2250"). t: a title as written. g: a genre named as a
genre ("Fantasy stories"), not a plot word like "adventure". n: character or place names. f: true when
the question only makes sense after the previous one ("why did he do that?", "and how does it end?").

Examples:
Q: How many Fantasy stories are there?
{"r":"metadata","w":"count","g":"Fantasy"}
Q: How many Space stories do you have?
{"r":"metadata","w":"count","g":"Space"}
Q: How many children do the Winstons have?
{"r":"detail","n":["Winstons"]}
Q: Tell me about the Science Fiction stories
{"r":"metadata","w":"genre_overview","g":"Science Fiction"}
Q: What kind of story is 734908?
{"r":"metadata","w":"genre_of","id":[734908]}
Q: Where does Captain Hawk show up?
{"r":"metadata","w":"list","n":["Captain Hawk"]}
Q: Tell me about Rufus.
{"r":"detail","n":["Rufus"]}
Q: Tell me about Rufus in story 828885.
{"r":"detail","id":[828885],"n":["Rufus"]}
Q: What is 457580 about?
{"r":"story","w":"summary","id":[457580]}
Q: What did Thorn's grandfather do in Eldoria's Enchanted Whispers?
{"r":"detail","t":"Eldoria's Enchanted Whispers","n":["Thorn"]}
Q: How many stories are about pirates?
{"r":"theme","w":"theme"}
Q: How many stories are in the collection?
{"r":"metadata","w":"stats"}
Q: Why did she leave?
{"r":"detail","f":true}"""

ROUTES = {"metadata", "story", "theme", "detail"}
WANTS = {"metadata": {"title_of", "genre_of", "count", "list", "genre_overview", "stats"},
         "story": {"summary", "compare"}, "theme": {"theme"}, "detail": {None}}


SHORT_KEYS = {"r": "route", "w": "wants", "id": "story_ids", "t": "title", "g": "genre", "n": "names", "f": "followup"}


def expand(d: dict | None) -> dict | None:
    """Compact output → full field names, with defaults for the keys the model left out.
    Compact JSON (only non-empty keys, one-letter names) cuts the generated tokens from
    ~45 to ~10-20; generation, not reading the prompt, was most of the ~6 s per routing
    call measured on a T4 (Kaggle, 2026-11-27)."""
    if not d:
        return d
    d = {SHORT_KEYS.get(k, k): v for k, v in d.items()}
    d.setdefault("wants", None)
    d.setdefault("story_ids", [])
    d.setdefault("names", [])
    d.setdefault("followup", False)
    if not isinstance(d["story_ids"], list):
        d["story_ids"] = [d["story_ids"]]
    if isinstance(d["names"], str):
        d["names"] = [d["names"]]
    return d


def parse_json(text: str) -> dict | None:
    """The first JSON object in the model output, or None."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    a = text.find("{")
    if a < 0:
        return None
    depth = 0
    for i in range(a, len(text)):  # first balanced {...}, not first-to-last brace
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            try:
                obj = json.loads(text[a:i + 1])
            except json.JSONDecodeError:
                return None
            return obj if isinstance(obj, dict) else None
    return None


class LLMRouter:
    """The chatbot's router: `route(question, session_story) -> Intent`."""

    def __init__(self, index, llm, clarify: bool = True, max_new_tokens: int = 48):
        self.ix = index
        self.llm = llm
        self.clarify = clarify
        self.max_new_tokens = max_new_tokens
        # lookup tables used only to VALIDATE what the LLM extracted (ids exist, titles
        # match, genres are real, how many stories a name is in) — never to route
        self.db = StoryDB(index)
        self.has_llm = llm is not None and getattr(llm, "name", "") != "none"
        self.id_range = self.db.id_range
        self.last_raw: str = ""  # the model's raw output for the last question (debugging, eval)

    # ---------------- validation against the database ---------------------- #
    def _valid_ids(self, q: str, llm_ids) -> tuple[list[int], int | None, list[int]]:
        """Ids the question really contains. The rule extractor reads the numbers
        (explicit "id/story/#" ones even if they do not exist, bare ones only if
        they are real ids, years skipped); the LLM's ids are kept only if they also
        appear in the question text — a model cannot add an id the user never typed."""
        found, missing, invalid = self.db.ids_in(q)
        for x in llm_ids or []:
            try:
                n = int(x)
            except (TypeError, ValueError):
                continue
            if str(n) in q and n not in found:
                if n in self.db.valid_ids:
                    found.append(n)
                elif n in self.db.all_ids:
                    invalid.append(n)
                elif missing is None:
                    missing = n
        return found, missing, invalid

    def _valid_title(self, title) -> list[int]:
        if not isinstance(title, str) or len(title.strip()) < 3:
            return []
        return self.db.match_title(title)

    def _valid_genre(self, genre) -> str | None:
        if not isinstance(genre, str) or not genre.strip():
            return None
        g = genre.strip().lower()
        if g in self.db.genres:
            return self.db.genres[g]
        close = difflib.get_close_matches(g, list(self.db.genres), n=1, cutoff=0.9)
        return self.db.genres[close[0]] if close else None

    def _name_stories(self, names) -> list[tuple[str, int, list[int]]]:
        out = []
        for nm in names or []:
            if not isinstance(nm, str) or len(nm.strip()) < 3:
                continue
            nm = re.sub(r"'s$", "", nm.strip())
            sids = self.db.name_stories(nm)
            if sids:
                out.append((nm, len(sids), sids))
        return out

    # ---------------- routing ---------------------------------------------- #
    def route(self, question: str, session_story: int | None = None) -> Intent:
        q = question.strip()
        if not self.has_llm:
            self.last_raw = ""
            return self._fallback(q, session_story, "no LLM loaded")
        try:
            self.last_raw = self.llm.generate(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Q: {q}"}],
                self.max_new_tokens)
            d = expand(parse_json(self.last_raw))
        except Exception as e:  # the router must never take the chatbot down
            self.last_raw, d = f"<error: {type(e).__name__}: {e}>", None
        if not d or d.get("route") not in ROUTES:
            return self._fallback(q, session_story, "router output unreadable")

        route = d["route"]
        wants = d.get("wants") if d.get("wants") in WANTS[route] else None
        if route == "metadata" and wants is None:
            return self._fallback(q, session_story, "metadata route without a valid intent")
        ids, missing, invalid = self._valid_ids(q, d.get("story_ids"))
        from_title = False
        if not ids:
            ids = self._valid_title(d.get("title")) or self.db.titles_in(q)
            from_title = bool(ids)
        genre = self._valid_genre(d.get("genre"))
        ents = self._name_stories(d.get("names"))
        names = [e[0] for e in ents]
        why = f"LLM: {route}" + (f"/{wants}" if wants else "")

        def intent(r, **kw):
            return Intent(r, q, decided_by="llm", **kw)

        # ---- facts the database decides, whatever the LLM said
        if invalid and not ids:
            return intent("metadata", wants="invalid_id", missing_id=invalid[0],
                          reason=f"record {invalid[0]} is the leaked generation prompt, not a story")
        if missing is not None and not ids:
            return intent("metadata", wants="missing_id", missing_id=missing,
                          reason=f"no story has id {missing}; ids run {self.id_range[0]}–{self.id_range[1]}")
        if from_title and len(ids) > 1 and self.clarify and wants != "compare":
            return intent("clarify", story_ids=ids, ambiguous=("title", len(ids)),
                          wants="summary" if route == "story" else None,
                          reason=f"{len(ids)} different stories share that title")

        # ---- follow-up: continues the last story when it names none of its own
        if d.get("followup") is True and not ids and session_story and not names:
            if route == "story" and wants == "summary":
                return intent("story", wants="summary", story_ids=[session_story], from_session=True,
                              reason=f"{why}, continuing the last story")
            return intent("detail", story_ids=[session_story], from_session=True,
                          reason=f"{why}, follow-up: continues the last story")

        # ---- metadata: only when its slots are confirmed
        if route == "metadata":
            if wants in ("title_of", "genre_of"):
                if ids:
                    return intent("metadata", wants=wants, story_ids=ids, reason=why)
                return self._fallback(q, session_story, f"{wants} without a confirmed story")
            if wants == "stats":
                return intent("metadata", wants="stats", genre=genre, reason=why)
            if wants == "count" and not genre and not names and isinstance(d.get("genre"), str) \
                    and d["genre"].strip():
                # a genre the user named that is not one of the 99 exactly ("Romance"): the
                # count answer lists the genres containing that word (Historical Romance,
                # Regency Romance) — measured: without this it answered with the total
                return intent("metadata", wants="count", reason=f"{why}, partial genre '{d['genre']}'")
            if wants == "count" and not genre and not names:
                # nothing confirmed to count by: either the collection total, or a TOPIC
                # ("how many stories are about dragons?") that no table field holds.
                # Measured on Kaggle: the LLM routed the topic question here, which would
                # have answered "999 stories". Topic → closest matches, said honestly.
                if re.search(r"\b(?:about|with|featuring|where|that|involving|set in)\b", q, re.I):
                    return intent("theme", wants="count_topic",
                                  reason=f"{why}, but a topic cannot be counted from the table")
                return intent("metadata", wants="stats", reason=f"{why}, collection total")
            if wants in ("count", "list") and (genre or names):
                return intent("metadata", wants=wants, genre=genre, entities=names, reason=why)
            if wants == "genre_overview" and genre:
                return intent("metadata", wants="genre_overview", genre=genre, reason=why)
            # a list / overview with nothing the catalogue can filter by → find by topic
            return intent("theme", wants="theme", genre=genre, reason=f"{why}, nothing to filter by: topic search")

        if route == "story":
            if wants == "compare" and len(ids) > 1:
                return intent("detail", wants="compare", story_ids=ids, reason=why)
            if ids:
                return intent("story", wants="summary", story_ids=ids[:1], reason=why)
            route = "detail"  # a summary of an unnamed story: search for it

        if route == "theme" and not ids:
            topic_count = bool(re.search(r"\b(how many|number of|count)\b", q, re.I))
            return intent("theme", wants="count_topic" if topic_count else "theme", genre=genre, reason=why)

        # ---- detail
        if ids:
            return intent("detail", story_ids=ids, genre=genre, entities=names, reason=f"{why}, scoped")
        ns = name_scope(q, ents)  # db_checks.py: prefer / ask which story / search all
        if ns and ns[0] == "prefer":
            return intent("detail", candidate_ids=ns[1], genre=genre, entities=names,
                          reason=f"{why}, {', '.join(names)}: {len(ns[1])} stor"
                                 f"{'y' if len(ns[1]) == 1 else 'ies'} preferred")
        if ns and ns[0] == "clarify" and not genre and self.clarify:
            name, n = ns[1]
            return intent("clarify", entities=names, ambiguous=(name, n), reason=f"{name} appears in {n} stories")
        return intent("detail", genre=genre, entities=names, reason=f"{why}, all stories")

    def _fallback(self, q: str, session_story: int | None, why: str) -> Intent:
        """DETAIL search, scoped by whatever the database can confirm in the question."""
        ids, missing, invalid = self.db.ids_in(q)
        if not ids:
            ids = self.db.titles_in(q)
        if missing is not None and not ids:
            return Intent("metadata", q, wants="missing_id", missing_id=missing, decided_by="llm-fallback",
                          reason=f"{why}; no story has id {missing}")
        # no session scope here: without the LLM's reading we cannot tell a follow-up
        # from a new question, and a stale story would hide the right answer
        return Intent("detail", q, story_ids=ids[:1], decided_by="llm-fallback",
                      reason=f"{why}: searched as a detail question")
