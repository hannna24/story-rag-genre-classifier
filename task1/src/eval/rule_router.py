#!/usr/bin/env python3
"""
rule_router.py — the rule-based router, kept ONLY as an evaluation baseline
==========================================================================

The chatbot routes with the LLM (src/chatbot/llm_router.py). This is the first
router the project built: regular expressions plus the database tables, no
model. It is not used by the chatbot at runtime. It stays here so that the
evaluation can keep comparing against it (`eval_router.py --router rules`,
`eval_e2e.py --routers rules,llm`), which is the evidence for routing with the
LLM: rules 86% vs LLM-routed 94% on the 81-case end-to-end set
(docs/task1_chatbot.md).

Why rules lost: each failure was a phrasing nobody had written a pattern for
("how many children do the Winstons have?" read as a dataset count), and each
fix was one more pattern. Its strength is speed: ~5 ms per question, no model.

The ids / titles / genres / names it reads come from the same database checks
the LLM router uses (src/chatbot/db_checks.py), so the two routers differ only
in how they decide the route.

Lessons from testing the first draft (17 questions, 8 misrouted)
----------------------------------------------------------------
- Genre names are ordinary words ("what adventure did Percy go on"): a genre
  becomes a filter only when used as one ("Fantasy stories", "the Horror genre").
- "How many children…" counts children, not stories: count/list go to SQLite
  only when they are about stories or genres.
- Two explicit ids are a comparison, not a duplicate title.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chatbot"))
from db_checks import Intent, StoryDB, name_scope, norm_title  # noqa: E402

STORY_WORDS = r"(?:stories|story|tales?|books?|genres?)"
# "How many stories…" is about the DATASET only when what follows describes the
# collection ("are there", "mention X", "does X appear in", end of question). "How many
# stories did the grandfather tell Thorn?" counts stories INSIDE a story → DETAIL.
COUNT_RE = re.compile(r"\b(how many|number of|count(?: of)?|total)\b(?:\W+\w+){0,3}?\W+(?:stories|tales|genres)\b"
                      r"(?=\W*$|\s+(?:are there|are in|exist|in (?:the|this) (?:dataset|collection)|"
                      r"(?:mention|feature|include|contain|have|has)\b|(?:does|do|is|are)\b.*\b(?:appear|in)\b|"
                      r"(?:are |)(?:about|with|where|that|featuring)\b|(?:of|in) (?:the |this )?(?:[\w-]+ ){0,3}genre))", re.I)
COUNT_TOPIC_RE = re.compile(r"\b(?:stories|tales)\s+(?:are\s+)?(?:about|with|where|that|featuring)\b", re.I)
LIST_RE = re.compile(rf"\b(list|show me|give me|name)\b(?:\W+\w+){{0,4}}?\W+{STORY_WORDS}\b|"
                     rf"\b(which|what) {STORY_WORDS}\b", re.I)
STATS_RE = re.compile(r"\b(most common|least common|most popular|longest|shortest|biggest|largest|"
                      r"smallest|average length|how many genres|how many stories are there|"
                      r"how many stories (?:are )?in (?:the|this) (?:dataset|collection))\b", re.I)
SUMMARY_RE = re.compile(r"\b(summar\w+|tell me about|what happens in|plot of|synopsis|overview|"
                        r"describe|recap)\b|\bwhat(?:'s| is| was| are| were)\b.*\babout\b", re.I)
GENRE_OF_RE = re.compile(r"\b(what|which) (genre|kind of story|type of story|category)\b|"
                         r"\bwhat kind of (?:a )?(?:story|tale)\b", re.I)
TITLE_OF_RE = re.compile(r"\b(title|name) of (?:the )?(?:story|tale)\b|\bwhat(?:'s| is) (?:story|#)\s*\d+\s+called\b|"
                         r"\bwhat is (?:story )?\d+ called\b", re.I)
THEME_RE = re.compile(r"\b(find|recommend|suggest|looking for|i want|i'd like|is there|are there|"
                      r"any)\b.{0,30}\b(story|stories|tale|tales)\b|"
                      r"\b(a|any) (story|stories|tale) (where|in which|about|with|that)\b", re.I)
PRONOUN_RE = re.compile(r"\b(he|she|they|him|her|his|hers|them|their|it|its|this story|that story|"
                        r"the story|the ending|the end)\b", re.I)
FOLLOWUP_START_RE = re.compile(r"^\s*(and|also|then|what about|how about|tell me more|more|why|"
                               r"what happened next|what next)\b", re.I)
QUESTION_WORDS = {"what", "who", "whom", "why", "how", "when", "where", "which", "is", "was",
                  "are", "were", "does", "did", "do", "can", "could", "tell", "the", "a", "an",
                  "in", "of", "story", "stories", "summarize", "summarise", "describe", "list"}


class RuleRouter:
    """Same interface as LLMRouter: `route(question, session_story) -> Intent`."""

    def __init__(self, index, clarify: bool = True):
        self.ix = index
        self.clarify = clarify
        self.db = StoryDB(index)
        self.id_range = self.db.id_range

    def _genre(self, q: str, loose: bool) -> str | None:
        """A genre counts as a filter only when used as a genre: next to a story
        word ("Fantasy stories", "the Horror genre"), or anywhere in a count / list
        question (`loose`). Otherwise "adventure" is just a word."""
        low = norm_title(q)
        hits = []
        for g in self.db.genres:
            if loose and re.search(rf"\b{re.escape(g)}\b", low):
                hits.append(g)
            elif re.search(rf"\b{re.escape(g)}\s+{STORY_WORDS}\b|\b{STORY_WORDS}\s+(?:of|in)\s+(?:the\s+)?"
                           rf"{re.escape(g)}\b|\bgenre\s+{re.escape(g)}\b", low):
                hits.append(g)
        return self.db.genres[max(hits, key=len)] if hits else None

    def _entities(self, q: str, title_words: set[str]) -> list[tuple[str, int, list[int]]]:
        """Capitalised words / runs the corpus knows as names, with the stories they
        occur in. Question words and the resolved title's own words are skipped."""
        # an honorific keeps its period ("Mr. Black", "Dr. Clarke"): without this, "Mr." ended
        # the run and only "Black" was looked up (found by the end-to-end run, 2026-11-27)
        runs = re.findall(r"\b(?:(?:Mr|Mrs|Ms|Dr|Prof|St)\.\s+)?[A-Z][\w'-]+(?:\s+(?:of\s+|the\s+)?[A-Z][\w'-]+)*", q)
        cands = set(runs) | {w for r in runs for w in r.split()}
        out: list[tuple[str, int, list[int]]] = []
        for c in sorted(cands, key=len, reverse=True):
            c = re.sub(r"'s$", "", c)
            low = c.lower()
            if len(c) < 3 or low in QUESTION_WORDS or low in self.db.genres or low in title_words:
                continue
            if any(low in k.lower() for k, _, _ in out):
                continue
            sids = self.db.name_stories(c)
            if sids:
                out.append((c, len(sids), sids))
        return out

    def route(self, question: str, session_story: int | None = None) -> Intent:
        q = question.strip()

        def intent(route, **kw):
            return Intent(route, q, decided_by="rules", **kw)

        ids, missing, invalid = self.db.ids_in(q)
        explicit_ids = bool(ids)
        if not ids:
            ids = self.db.titles_in(q)
        title_words = {w for sid in ids for w in norm_title(self.ix.story(sid)["title"]).split()}
        ents = self._entities(q, title_words)
        names = [e[0] for e in ents]

        count = bool(COUNT_RE.search(q))
        lst = bool(LIST_RE.search(q))
        genre = self._genre(q, loose=count or lst)

        # ---- ids that are not stories
        if invalid and not ids:
            return intent("metadata", wants="invalid_id", missing_id=invalid[0],
                          reason=f"record {invalid[0]} is the leaked generation prompt, not a story")
        if missing is not None and not ids:
            return intent("metadata", wants="missing_id", missing_id=missing,
                          reason=f"no story has id {missing}; ids run {self.id_range[0]}–{self.id_range[1]}")

        # ---- facts that live in the table
        if STATS_RE.search(q) and not ids:
            return intent("metadata", wants="stats", genre=genre, reason="a dataset statistic")
        if count and not ids and not genre and not names and COUNT_TOPIC_RE.search(q):
            return intent("theme", wants="count_topic",
                          reason="stories cannot be counted by topic exactly: closest matches instead")
        if count and not ids:
            return intent("metadata", wants="count", genre=genre, entities=names,
                          reason="counted exactly from the metadata")
        if GENRE_OF_RE.search(q) and ids:
            return intent("metadata", wants="genre_of", story_ids=ids, reason="a stored field")
        if TITLE_OF_RE.search(q) and ids and explicit_ids:
            return intent("metadata", wants="title_of", story_ids=ids, reason="a stored field")
        if genre and not ids and not names and SUMMARY_RE.search(q) and re.search(r"\b(stories|tales)\b", q, re.I):
            return intent("metadata", wants="genre_overview", genre=genre,
                          reason="a whole genre: every story listed from the metadata")
        if lst and not ids and (genre or names):
            return intent("metadata", wants="list", genre=genre, entities=names,
                          reason="listed from the metadata")

        # ---- more than one story named
        if len(ids) > 1:
            if explicit_ids:
                return intent("detail", wants="compare", story_ids=ids, genre=genre, entities=names,
                              reason=f"{len(ids)} stories named by id")
            if self.clarify:
                return intent("clarify", story_ids=ids, ambiguous=("title", len(ids)),
                              wants="summary" if SUMMARY_RE.search(q) else None,
                              reason=f"{len(ids)} different stories share that title")
            return intent("detail", story_ids=ids, entities=names, reason="shared title, both searched")

        # ---- one story, about the whole of it
        if ids and SUMMARY_RE.search(q):
            return intent("story", wants="summary", story_ids=ids,
                          reason="one story, and the question is about the whole of it")
        if ids:
            return intent("detail", story_ids=ids, genre=genre, entities=names,
                          reason="scoped to the named story")

        # ---- follow-up: no anchor of its own, refers back
        if session_story and not names and not genre and (PRONOUN_RE.search(q) or FOLLOWUP_START_RE.match(q)):
            return intent("story" if SUMMARY_RE.search(q) else "detail", story_ids=[session_story],
                          wants="summary" if SUMMARY_RE.search(q) else None, from_session=True,
                          reason="no anchor of its own, so it continues the last story")

        # ---- find a story
        if THEME_RE.search(q) or (lst and not names):
            return intent("theme", wants="theme", genre=genre, entities=names,
                          reason="a whole-story question: searched over story vectors")

        # ---- names (shared logic: name_scope)
        ns = name_scope(q, ents)
        if ns and ns[0] == "prefer":
            return intent("detail", candidate_ids=ns[1], genre=genre, entities=names,
                          reason=f"{', '.join(names)}: {len(ns[1])} stor{'y' if len(ns[1]) == 1 else 'ies'} "
                                 "preferred, not exclusive")
        if ns and ns[0] == "clarify" and not genre and self.clarify:
            name, n = ns[1]
            return intent("clarify", entities=names, ambiguous=(name, n),
                          reason=f"{name} appears in {n} stories")

        return intent("detail", genre=genre, entities=names, reason="searched across all stories")


__all__ = ["RuleRouter"]
