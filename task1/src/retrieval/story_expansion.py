#!/usr/bin/env python3
"""
story_expansion.py — read all the passages of the stories the reranker likes (Task 1 experiment)
=================================================================================================

Why this file exists
--------------------
With the gte reranker the right STORY is among today's candidates for 97-98% of the hard questions, but the right PASSAGE only for
85% (reworded) / 75% (no name); the reranker then loses only 3-4% more (docs/task1_story_expansion.md). The misses happen before
the reranker: the story is found, the paragraph of it is not in the candidate list.

The idea, "story expansion": after the reranker has scored the candidates, take the best M stories (each placed by its best chunk's
score), add ALL their chunks that are not candidates yet, score only the new ones, and rank everything together. A cross-encoder
scores each (question, passage) pair on its own, so the old scores stay valid and no second pass over them is needed.

These are pure functions with no model, shared by the scoring script, the analysis and (if the idea is ever adopted) the chatbot.
Nothing in the chatbot calls them today.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

Spans = Mapping[str, tuple[int, int, int]]  # chunk_id -> (story_id, para_start, para_end); appendix chunks are absent


def chunks_by_story(spans: Spans) -> dict[int, list[str]]:
    """story id -> its chunk ids in reading order. `spans` holds no appendix chunks (the "alternative endings" of two stories),
    so they never join a story; they cannot be the gold passage either."""
    out: dict[int, list[str]] = {}
    for cid, (sid, _start, _end) in spans.items():
        out.setdefault(sid, []).append(cid)
    for cids in out.values():
        cids.sort(key=lambda c: (spans[c][1], c))
    return out


def story_order(scores: Mapping[str, float], spans: Spans) -> list[int]:
    """Stories best first, each placed by the score of its best chunk. Ties keep the story whose chunk came first in `scores`
    (the candidate order), so the result is deterministic. Chunks not in `spans` (appendix) are ignored."""
    best: dict[int, float] = {}
    for cid, s in scores.items():
        sp = spans.get(cid)
        if sp is None:
            continue
        if sp[0] not in best or s > best[sp[0]]:
            best[sp[0]] = s
    return sorted(best, key=lambda sid: -best[sid])  # sorted() is stable: first-seen story wins a tie


def new_chunks(have: Iterable[str], stories: Iterable[int], by_story: Mapping[int, list[str]]) -> list[str]:
    """Every chunk of `stories` (story by story, in reading order inside a story) that is not in `have`; each chunk once."""
    seen = set(have)
    out: list[str] = []
    for sid in stories:
        for cid in by_story.get(sid, ()):
            if cid not in seen:
                seen.add(cid)
                out.append(cid)
    return out


def ranked(candidates: Iterable[str], scores: Mapping[str, float]) -> list[str]:
    """Candidates by score, best first; equal scores keep the candidate order (sorted() is stable)."""
    return sorted(candidates, key=lambda c: -scores[c])


def expand(pool: list[str], pool_scores: Mapping[str, float], spans: Spans, by_story: Mapping[int, list[str]], m: int) -> list[str]:
    """The candidate list of story expansion: the pool, then every not-yet-seen chunk of the pool's best `m` stories."""
    return list(pool) + new_chunks(pool, story_order(pool_scores, spans)[:m], by_story)
