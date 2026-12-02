#!/usr/bin/env python3
"""
chatbot.py — Task 1: answer questions about the stories
=======================================================

    python src/chatbot/chatbot.py --index artifacts/index_shift                    # interactive
    python src/chatbot/chatbot.py --ask "who is the Reaper?"                       # one question
    python src/chatbot/chatbot.py --ask "..." --llm none --show-context            # retrieval only

How a question is answered
--------------------------
1. `LLMRouter` (llm_router.py): the answer LLM reads the question and returns a
   small JSON route plus the id / title / genre / names it mentions; every value
   is confirmed in SQLite (db_checks.py) before use.
2. METADATA: counts, lists, "what genre is X", dataset statistics and ids that do
   not exist are answered **straight from SQLite**. They are facts in a table;
   on CPU this is milliseconds instead of seconds of generation.
3. STORY ("summarise X"): the whole cleaned story goes to the LLM (≤ 3,630 tokens;
   story cards would replace it — paused, see CLAUDE.md step 5).
4. THEME ("is there a story about…"): story vectors; the answer is a short list
   of titles, no LLM — the user picks one and asks about it.
5. DETAIL: hybrid search (BM25 + Qwen3-Embedding, RRF) → gte-reranker-modernbert-base
   (the default since 2026-12-01: far better on the harder questions, docs/task1_reranker_test.md,
   better answers, docs/task1_reranker_e2e.md, and no loss on 290 regression cases,
   docs/task1_reranker_regression.md. Before: bge-reranker-base, recall@5 0.894 → 0.953 on
   the first 170 questions, docs/task1_retrieval_eval.md), scoped hard to the
   stories the question names and softly to the stories its rare names occur in.
   Each hit is expanded to chunk ± 1 neighbour (small-to-big), overlapping
   windows are merged, and the passages go to the LLM with orders to answer only
   from them.
6. CLARIFY: a shared title or a name in many stories — ask, don't guess.

What the model is told about
----------------------------
Every passage carries its story's title and id (so the answer can cite them) and
the two warnings the indexing steps recorded: the source text breaks off
mid-sentence (9 stories), or the passage is an alternative twist ending, not the
real one (2 stories). Without them the model reports a discarded variant as the
ending, or invents a conclusion for a story that has none.

Refusal
-------
The prompt permits "I can't find that in these stories." A score floor
(`--min-score`, on the reranker's scale) can stop weak retrievals before the
model sees them; it is off until the end-to-end eval sets it — small models
answer confidently from weak context, so the floor will matter, but the number
has to come from data.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "retrieval"))
from llm import load_llm  # noqa: E402
from db_checks import Intent  # noqa: E402
from llm_router import LLMRouter  # noqa: E402
from search import DEFAULT_RERANKER, SearchIndex  # noqa: E402

SYSTEM = (
    "You answer questions about a collection of short stories, using ONLY the passages given to you.\n"
    "Rules:\n"
    "- Answer from the passages alone. Never add anything you happen to know.\n"
    "- If the passages do not contain the answer, say exactly: I can't find that in these stories.\n"
    # No concrete example citation: with "(The Neural Dawn, 756882)" here, Qwen3.5-4B
    # appended exactly that story to every answer (Kaggle run, 2026-11-27).
    "- Cite each story you used with the title and id written in its passage header, in brackets.\n"
    "- If the passages come from different stories, say which story each part of your answer is from,\n"
    "  and if the question fits several stories, answer for each one that fits — do not drop any.\n"
    "- Do not copy the passage headers into your answer.\n"
    "- A passage marked ALTERNATIVE ENDING is a discarded variant: never present it as what happens.\n"
    "- A passage marked TEXT BREAKS OFF ends mid-sentence in the source; say so if it matters.\n"
    # "Two or three sentences" overall made the model drop the third Reaper story
    # (828885, Rufus "The Reaper" Blackwood) in one run: the budget is per story.
    "- Be brief: one or two sentences per story you use, unless the question asks for more."
)
HEADER_LINE_RE = re.compile(r'^\s*\[\d+\]\s*"[^"]+"\s*\(id \d+[^)]*\)\s*$', re.M)
REF_RE = re.compile(r"\[(\d+)\]")


def tidy_citations(text: str, refs: dict[int, str]) -> str:
    """Passages are numbered [1], [2]… in the prompt and small models cite them that
    way, or echo the headers. Turn [n] into "(Title, id)" and drop echoed headers,
    so the reader sees which story an answer came from."""
    text = HEADER_LINE_RE.sub("", text)
    text = REF_RE.sub(lambda m: f"({refs[int(m.group(1))]})" if int(m.group(1)) in refs else m.group(0), text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
REFUSAL = "I can't find that in these stories."
# Alternative-ending chunks (2 stories) are left out of retrieval unless asked for: in
# testing, one reached the model for "why did he do that?" and the answer drifted to it.
ALT_ENDING_RE = re.compile(r"\b(alternative|alternate|other|different|twist|possible)\s+"
                           r"(ending|endings|twist|twists|version)\b|\btwist\b", re.I)


@dataclass
class Answer:
    text: str
    intent: Intent
    sources: list[dict] = field(default_factory=list)
    context: str = ""
    timings: dict = field(default_factory=dict)
    hits: list[dict] = field(default_factory=list)  # ranked retrieval hits (top 10), for recall@k / MRR

    def pretty(self, show_context: bool = False) -> str:
        out = [self.text]
        if self.sources:
            out.append("\nSources: " + "; ".join(
                f"{s['title']} ({s['story_id']})" + (f" §{s['section']}" if s.get("section") else "")
                + (f" [{', '.join(s['chunk_ids'])}]" if s.get("chunk_ids") else "")
                for s in self.sources))
        out.append("\n[" + str(self.intent) + "]  " +
                   "  ".join(f"{k} {v:.0f}ms" for k, v in self.timings.items()))
        if show_context and self.context:
            out.append("\n--- passages given to the model ---\n" + self.context)
        return "\n".join(out)


def _row(s: dict) -> dict:
    return {"story_id": s["story_id"], "title": s["title"], "genre": s["genre"]}


class Chatbot:
    def __init__(self, index_dir: str, llm: str | None = "hf:Qwen/Qwen3.5-4B", dtype: str = "auto",
                 clarify: bool = True, rerank: str | None = DEFAULT_RERANKER, k: int = 4, window: int = 1,
                 min_score: float | None = None, max_context_chars: int = 9000, max_new_tokens: int = 200,
                 embedder: str | None = None, rerank_depth: int | None = None, prune_top: int | None = None):
        """Every question is routed by the LLM (llm_router.py), using the answer model
        already loaded: no extra memory. With no LLM loaded (`llm="none"`) the router
        cannot read questions, so every question becomes a DETAIL search scoped by what
        the database confirms (an id, a title); a missing id is still reported."""
        self.ix = SearchIndex(index_dir, embedder=embedder)  # embedder: Task 3 llamacpp:<url> override
        self.llm = load_llm(llm, dtype)
        self.router = LLMRouter(self.ix, self.llm, clarify=clarify)
        self.router_name = type(self.router).__name__
        if not self.router.has_llm:
            print("router: no LLM loaded — every question is searched as a detail question", file=sys.stderr)
        self.rerank, self.k, self.window = rerank, k, window
        self.rerank_depth = rerank_depth  # Task 3 CPU: rerank only the hybrid top N (None = all)
        self.pruner = None  # Task 3 T3-2: keep only the best N sentences (+ neighbours) per answer; None = off
        if prune_top:
            from prune import ContextPruner
            self.pruner = ContextPruner(self.ix, prune_top)
        self.on_token = None  # Task 3: callable(str) to stream the answer call (llamacpp backend)
        self.min_score, self.max_context_chars = min_score, max_context_chars
        self.max_new_tokens = max_new_tokens
        self.session_story: int | None = None
        self.last_turn: tuple[str, str] | None = None  # (question, answer) of the previous LLM answer

    def _generate(self, context: str, question: str, it: Intent | None = None) -> tuple[str, float]:
        """One LLM call. For a follow-up, the previous question and answer go in as a
        prior turn, so "why did he do that?" has a "he" and a "that"."""
        t = time.perf_counter()
        msgs = [{"role": "system", "content": SYSTEM}]
        if it is not None and it.from_session and self.last_turn:
            msgs += [{"role": "user", "content": self.last_turn[0]},
                     {"role": "assistant", "content": self.last_turn[1]}]
        msgs.append({"role": "user", "content": f"Passages:\n\n{context}\n\nQuestion: {question}"})
        # Task 3: if a UI set `self.on_token`, the answer is streamed piece by piece (llama.cpp
        # backend only); the returned text and the citation tidy-up below are unchanged.
        if self.on_token is not None and hasattr(self.llm, "_generate_stream"):
            text = self.llm.generate(msgs, self.max_new_tokens, on_token=self.on_token)
        else:
            text = self.llm.generate(msgs, self.max_new_tokens)
        refs = {int(n): f"{title}, {sid}" for n, title, sid in
                re.findall(r'^\[(\d+)\] "([^"]+)" \(id (\d+)', context, re.M)}
        text = tidy_citations(text, refs)
        self.last_turn = (question, text)
        return text, (time.perf_counter() - t) * 1000

    def _search_query(self, it: Intent) -> str:
        """What retrieval searches for. A follow-up alone ("why did he do that?") has
        nothing to match, so the previous question is added to it."""
        if it.from_session and self.last_turn:
            return f"{self.last_turn[0]} {it.question}"
        return it.question

    # ---------------- METADATA: facts from the table ------------------------- #
    def _metadata(self, it: Intent) -> Answer:
        ix = self.ix
        if it.wants == "missing_id":
            lo, hi = self.router.id_range
            return Answer(f"No story has id {it.missing_id}. Ids in this collection are not row numbers — "
                          f"they run from {lo} to {hi}. If you meant a title or a genre, tell me and I'll "
                          "look it up.", it)
        if it.wants == "invalid_id":
            return Answer(f"Record {it.missing_id} is not a story: it is the instruction text that was "
                          "used to generate the dataset, left in by mistake, so I don't answer from it.", it)
        if it.wants == "title_of":
            rows = [ix.story(i) for i in it.story_ids]
            return Answer(" ".join(f"Story {s['story_id']} is \"{s['title']}\" ({s['genre']})." for s in rows),
                          it, [_row(s) for s in rows])
        if it.wants == "genre_of":
            rows = [ix.story(i) for i in it.story_ids]
            return Answer(" ".join(f"\"{s['title']}\" ({s['story_id']}) is {s['genre']}." for s in rows),
                          it, [_row(s) for s in rows])
        if it.wants == "genre_overview":
            rows = [r for r in ix.stories_by_genre(it.genre) if r["valid"]]
            if not rows:
                return Answer(f"I have no {it.genre} stories.", it)

            def opening(text: str) -> str:
                """The story's first sentence, verbatim: a preview that cannot be invented.
                (Story cards would give a one-line summary instead; paused, see CLAUDE.md.)"""
                # a sentence end, but not a title abbreviation ("led by the brilliant Dr. Hart")
                first = re.split(r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bSt\.)(?<!\bMrs\.)(?<!\bProf\.)"
                                 r"(?<=[.!?])\s", " ".join(text.split()), maxsplit=1)[0]
                return first if len(first) <= 170 else first[:167].rsplit(" ", 1)[0] + "…"

            body = "\n".join(f"  • {r['title']} ({r['story_id']}) — “{opening(r['text'])}”" for r in rows)
            return Answer(f"There are {len(rows)} {it.genre} stories. Each with its opening line:\n{body}\n"
                          "Ask about any of them by title or id and I'll go into detail.",
                          it, [_row(r) for r in rows])
        if it.wants == "stats":
            return self._stats(it)
        if it.wants == "count":
            if it.genre:
                rows = ix.stories_by_genre(it.genre)
                valid = [r for r in rows if r["valid"]]
                note = (f" (the dataset has {len(rows)} {it.genre} records, but one is the leaked "
                        "generation prompt, not a story)" if len(valid) < len(rows) else "")
                return Answer(f"There are {len(valid)} {it.genre} stories{note}.", it)
            if it.entities:
                rows = ix.stories_with_entity(it.entities[0], limit=1000)
                return Answer(f"{it.entities[0]} appears in {len(rows)} stories.", it,
                              [_row(r) for r in rows[:10]])
            counts = ix.genre_counts()
            # a partial genre name ("the Romance genre"): no genre is called exactly that,
            # so list the genres containing the word rather than the collection total
            words = {w for w in re.findall(r"[a-z]{4,}", it.question.lower())} - {
                "many", "stories", "story", "genre", "genres", "number", "there", "what", "which", "tales",
                "count", "total", "dataset", "collection", "does", "have"}
            related = {g: n for g, n in counts.items() if words & set(re.findall(r"[a-z]{4,}", g.lower()))}
            if related:
                listing = ", ".join(f"{g} ({n})" for g, n in sorted(related.items()))
                return Answer(f"No genre is called exactly that. Related genres: {listing} — "
                              f"{sum(related.values())} stories in total.", it)
            return Answer(f"The collection has {sum(counts.values())} stories across {len(counts)} genres.", it)
        if it.wants == "list":
            if it.genre:
                rows = [r for r in ix.stories_by_genre(it.genre) if r["valid"]]
                head = f"The {len(rows)} {it.genre} stories:"
            else:
                rows = ix.stories_with_entity(it.entities[0], limit=1000)
                head = (f"{it.entities[0]} appears in {len(rows)} stories"
                        + (" (most mentions first):" if len(rows) > 1 else ":"))
            if not rows:
                return Answer("I can't find any stories matching that.", it)
            body = "\n".join(f"  {r['title']} ({r['story_id']}, {r['genre']})" for r in rows[:15])
            more = f"\n  … and {len(rows) - 15} more" if len(rows) > 15 else ""
            return Answer(f"{head}\n{body}{more}", it, [_row(r) for r in rows[:15]])
        return self._detail(it)

    def _stats(self, it: Intent) -> Answer:
        ix, q = self.ix, it.question.lower()
        counts = ix.genre_counts()
        if re.search(r"longest|biggest|largest", q) or re.search(r"shortest|smallest", q):
            order = "DESC" if re.search(r"longest|biggest|largest", q) else "ASC"
            s = dict(ix.db.execute(f"SELECT story_id, title, genre, n_words FROM stories WHERE valid = 1 "
                                   f"ORDER BY tokens_qwen3 {order} LIMIT 1").fetchone())
            word = "longest" if order == "DESC" else "shortest"
            note = (" It is a stub: the source text breaks off after two paragraphs."
                    if s["story_id"] == 173546 else "")
            return Answer(f"The {word} story is \"{s['title']}\" ({s['story_id']}, {s['genre']}), "
                          f"{s['n_words']:,} words.{note}", it, [_row(s)])
        # counts are valid stories only: Fantasy has 9, because its tenth record is the
        # leaked generation prompt; Historical Adventure has 20 (two genre slots)
        by_n: dict[int, list[str]] = {}
        for g, n in counts.items():
            by_n.setdefault(n, []).append(g)
        spread = "; ".join(f"{len(gs)} genre{'s' if len(gs) > 1 else ''} with {n}"
                           + (f" ({', '.join(gs)})" if len(gs) <= 3 else "")
                           for n, gs in sorted(by_n.items(), reverse=True))
        if re.search(r"most common|most popular", q):
            top = max(by_n)
            return Answer(f"{', '.join(by_n[top])} is the most common genre, with {top} stories. "
                          f"Overall: {spread}.", it)
        if re.search(r"least common", q):
            low = min(by_n)
            extra = (" (Fantasy has 9 because its tenth record is the leaked generation prompt, not a story)"
                     if by_n[low] == ["Fantasy"] else "")
            return Answer(f"{', '.join(by_n[low])} has the fewest, {low} stories{extra}. Overall: {spread}.",
                          it)
        return Answer(f"The collection has {sum(counts.values())} stories across {len(counts)} genres "
                      f"(the dataset's name says 100: two of its genre slots are both Historical Adventure).",
                      it)

    # ---------------- CLARIFY ------------------------------------------------ #
    def _clarify(self, it: Intent) -> Answer:
        if it.ambiguous and it.ambiguous[0] != "title" and len(it.entities) > 1:
            # several names: the stories that contain ALL of them are the real candidates
            sets = [{r["story_id"]: r for r in self.ix.stories_with_entity(n, limit=1000)} for n in it.entities]
            both = set(sets[0]).intersection(*sets[1:])
            if both:
                rows = [sets[0][s] for s in sorted(both)][:8]
                body = "\n".join(f"  {r['title']} ({r['story_id']}, {r['genre']})" for r in rows)
                more = f"\n  … and {len(both) - 8} more" if len(both) > 8 else ""
                return Answer(f"{' and '.join(it.entities)} appear together in {len(both)} different stories, so "
                              f"I'd be guessing:\n{body}{more}\nGive me a title or an id and I'll answer.",
                              it, [_row(r) for r in rows])
        if it.ambiguous and it.ambiguous[0] != "title":
            name, n = it.ambiguous
            rows = self.ix.stories_with_entity(name, limit=4)
            body = "\n".join(f"  {r['title']} ({r['story_id']}, {r['genre']}) — {r['mentions']} mentions"
                             for r in rows)
            return Answer(f"{name} appears in {n} different stories, so I'd be guessing. The ones that "
                          f"mention {name} most:\n{body}\nGive me a title or an id and I'll answer.",
                          it, [_row(r) for r in rows])
        rows = [self.ix.story(i) for i in it.story_ids]
        body = "\n".join(f"  {r['title']} ({r['story_id']}, {r['genre']})" for r in rows)
        return Answer(f"{len(rows)} different stories share that title:\n{body}\nWhich one do you mean? "
                      "An id is enough.", it, [_row(r) for r in rows])

    # ---------------- STORY: the whole text ------------------------------------ #
    def _story(self, it: Intent) -> Answer:
        """Whole stories: one for a summary, two or more for a comparison (whole-story
        questions — a chunk search for "compare 457580 and 513427" has no words to match)."""
        blocks, rows = [], []
        for n, sid in enumerate(it.story_ids, 1):
            s = self.ix.story(sid)
            notes = []
            if s["ending_truncated"]:
                notes.append("TEXT BREAKS OFF mid-sentence at the end")
            if s["has_alternative_endings"]:
                notes.append("the source also lists alternative twist endings after the story; they are "
                             "not included here and are not what happens")
            head = f"[{n}] \"{s['title']}\" (id {s['story_id']}, {s['genre']})"
            if notes:
                head += "\n    NOTE: " + "; ".join(notes)
            blocks.append(f"{head}\n{s['text']}")
            rows.append(_row(s))
        if len(it.story_ids) == 1:
            self.session_story = it.story_ids[0]
        ctx = "\n\n".join(blocks)
        text, ms = self._generate(ctx, it.question, it)
        return Answer(text, it, rows, ctx, {"llm": ms})

    # ---------------- THEME: story vectors ------------------------------------ #
    def _theme(self, it: Intent) -> Answer:
        t = time.perf_counter()
        hits = self.ix.story_search(it.question, 5, genre=it.genre)
        rows = [self.ix.story(h["story_id"]) for h in hits]
        ms = (time.perf_counter() - t) * 1000
        if not rows:
            return Answer("I can't find a story like that.", it, timings={"retrieval": ms})
        body = "\n".join(f"  {r['title']} ({r['story_id']}, {r['genre']})" for r in rows)
        head = ("I can't count stories by topic exactly — the metadata has genres and names, not topics. "
                "The closest matches are:" if it.wants == "count_topic" else "The closest stories I have:")
        return Answer(f"{head}\n{body}\nAsk about any of them and I'll go into detail.",
                      it, [_row(r) for r in rows], timings={"retrieval": ms})

    # ---------------- DETAIL: retrieve → rerank → small-to-big → LLM ---------- #
    def _retrieve(self, question: str, k: int, **scope) -> list[dict]:
        if self.rerank:
            return self.ix.rerank(question, k, reranker=self.rerank, depth=self.rerank_depth, **scope)
        return self.ix.hybrid(question, k, **scope)

    def _detail(self, it: Intent) -> Answer:
        if it.wants == "compare" and len(it.story_ids) > 1:
            return self._story(it)
        t0 = time.perf_counter()
        # retrieve 10 and give the model the top k: the reranker scores the same candidate
        # pool either way, and the ranked list lets the evaluation compute recall@5 and MRR@10
        hits = self._retrieve(self._search_query(it), max(self.k, 10), story_ids=it.story_ids or None,
                              genre=it.genre, prefer_ids=it.candidate_ids or None,
                              exclude_appendix=not ALT_ENDING_RE.search(it.question))
        t_ret = (time.perf_counter() - t0) * 1000
        if not hits or (self.min_score is not None and hits[0]["score"] < self.min_score):
            return Answer(REFUSAL, it, timings={"retrieval": t_ret})

        # small-to-big: each hit with its neighbours, best hits first, within the budget;
        # then merged so a chunk shared by two windows reaches the model once
        picked, used = [], 0
        score_of = {h["chunk_id"]: h["score"] for h in hits}
        ranked, hits = hits, hits[:self.k]
        for h in hits:
            window = self.ix.context(h["chunk_id"], self.window)
            new = [c for c in window["chunk_ids"] if c not in picked]
            if not new:
                continue
            if picked and used + len(window["text"]) > self.max_context_chars:
                break
            picked += new
            used += len(window["text"])
        blocks, sources = [], []
        ctxs = self.ix.passages(picked)
        if self.pruner:  # T3-2, off unless prune_top is set
            for c, t in zip(ctxs, self.pruner.prune([c["text"] for c in ctxs], it.question)):
                c["text"] = t
        for ctx in ctxs:
            st = ctx["story"]
            head = f"[{len(blocks) + 1}] \"{st['title']}\" (id {ctx['story_id']}, {st['genre']})"
            if ctx["section"]:
                head += f" — {ctx['section']}"
            notes = []
            if ctx["is_appendix"]:
                notes.append("ALTERNATIVE ENDING — a discarded variant, not what happens")
            if st["ending_truncated"]:
                notes.append("TEXT BREAKS OFF mid-sentence in the source")
            if notes:
                head += "\n    NOTE: " + "; ".join(notes)
            blocks.append(f"{head}\n{ctx['text']}")
            best = max((score_of[c] for c in ctx["chunk_ids"] if c in score_of), default=None)
            sources.append({"story_id": ctx["story_id"], "title": st["title"], "section": ctx["section"],
                            "chunk_ids": ctx["chunk_ids"], "score": None if best is None else round(best, 3)})
        # remember the story only when the answer is clearly about one
        story_set = {s["story_id"] for s in sources[:2]}
        if len(it.story_ids) == 1:
            self.session_story = it.story_ids[0]
        elif len(story_set) == 1:
            self.session_story = story_set.pop()
        context = "\n\n".join(blocks)
        text, ms = self._generate(context, it.question, it)
        return Answer(text, it, sources, context, {"retrieval": t_ret, "llm": ms},
                      hits=[{"chunk_id": h["chunk_id"], "score": h["score"]} for h in ranked])

    # ---------------- entry point ---------------------------------------------- #
    def ask(self, question: str) -> Answer:
        t = time.perf_counter()
        it = self.router.route(question, self.session_story)
        routing_ms = (time.perf_counter() - t) * 1000
        handler = {"metadata": self._metadata, "clarify": self._clarify, "story": self._story,
                   "theme": self._theme, "detail": self._detail}[it.route]
        a = handler(it)
        a.timings = {"routing": routing_ms, **a.timings}
        return a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--ask", default=None, help="answer one question and exit")
    ap.add_argument("--llm", default="hf:Qwen/Qwen3.5-4B", help="hf:<hub id>, or 'none' for retrieval only")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16"])
    ap.add_argument("--rerank", default=DEFAULT_RERANKER, help="reranker spec, or 'none' for plain hybrid")
    ap.add_argument("-k", type=int, default=4, help="passages given to the model")
    ap.add_argument("--window", type=int, default=1, help="neighbouring chunks around each hit")
    ap.add_argument("--min-score", type=float, default=None, help="refuse below this reranker score")
    ap.add_argument("--no-clarify", action="store_true", help="always answer, never ask back")
    ap.add_argument("--show-context", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    bot = Chatbot(args.index, args.llm, args.dtype, clarify=not args.no_clarify,
                  rerank=None if args.rerank == "none" else args.rerank, k=args.k, window=args.window,
                  min_score=args.min_score)
    if args.ask:
        print(bot.ask(args.ask).pretty(args.show_context))
        return
    print("Ask about the stories. Ctrl-C or an empty line to stop.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        print("\n" + bot.ask(q).pretty(args.show_context) + "\n")


if __name__ == "__main__":
    main()
