#!/usr/bin/env python3
"""
adaptive_fusion.py — the retrieval approach of the notebook "task1_organized", extracted
========================================================================================

Why this file exists: a separate Task 1 notebook (task1_organized, written by someone else) searches differently from this
project. We want to know, on OUR questions, whether its approach is better. It is copied here as faithfully as it can be,
and nothing in it is tuned or improved. docs/task1_adaptive_fusion.md says how it is tested and what would count as better.

What the notebook does ("find the relevant stories, then answer from them"; this is only the "find" part)
1. BM25 (Okapi, k1 1.5, b 0.75) over the CHUNKS: lower-cased words and numbers, NLTK English stopwords removed, Porter stems.
2. Dense search: cosine between the question's Qwen3-Embedding vector and the chunk vectors.
3. Each ranking of chunks becomes a ranking of STORIES: a story is placed where its best chunk is (the top 50 stories; the dense
   list is made from its top 300 chunks, which is enough for 50 stories).
4. The two story lists are joined by weighted reciprocal-rank fusion (k = 60): BM25 counts 1, the dense list counts w, and w is
   ADAPTIVE. BM25 confidence = best story score / second-best story score (story score = its best chunk). If the confidence is at
   least T (1.4), the question probably contains rare matching words (a name), so BM25 is trusted and w = 0.5; otherwise the
   embedder is trusted and w = 5. (T = 1.4, 0.5 and 5 are the values the notebook tuned on half of its stories.)
There is no reranker, and the story cards (summaries) are not used for searching: the notebook measured them and left them out.

Here it runs on OUR chunks and OUR vectors; nothing is re-chunked and nothing is re-embedded. The chunk text BM25 reads is our
`embed_text` (title / genre / section header + body, like the notebook's "Title | Genre | ID + body"), and the dense side is the
index's own Qwen3-Embedding vectors with the index's own query encoder.
"""
from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

import numpy as np

POOL = 50            # stories kept in every list
DENSE_CHUNKS = 300   # dense chunks looked at to fill those 50 stories
RRF_K = 60
SETTINGS = {"T": 1.4, "w_low": 0.5, "w_high": 5.0}   # the notebook's tuned values


class Tokenizer:
    """The notebook's `bm25_tokens`: words and numbers, lower-case, NLTK English stopwords out, Porter stems."""

    def __init__(self) -> None:
        import nltk
        from nltk.stem import PorterStemmer

        try:
            from nltk.corpus import stopwords
            self.stop = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            self.stop = set(stopwords.words("english"))
        self.stem = lru_cache(maxsize=None)(PorterStemmer().stem)  # the same words repeat thousands of times

    def __call__(self, text: str) -> list[str]:
        return [self.stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in self.stop]


def rrf_fuse_weighted(lists: list[list], weights: list[float], k: int = RRF_K, top: int = POOL) -> list:
    """Weighted reciprocal-rank fusion: a story gets weight / (k + rank) from every list that has it (rank starts at 1)."""
    score: dict = defaultdict(float)
    for w, lst in zip(weights, lists):
        for rank, sid in enumerate(lst, 1):
            score[sid] += w / (k + rank)
    return sorted(score, key=score.get, reverse=True)[:top]


class AdaptiveFusion:
    """BM25 and dense search over chunks, fused story by story with the adaptive weight."""

    def __init__(self, chunk_texts: list[str], chunk_story: list[int], chunk_vectors: np.ndarray):
        from rank_bm25 import BM25Okapi

        self.tok = Tokenizer()
        self.bm25 = BM25Okapi([self.tok(t) for t in chunk_texts])
        self.story = np.asarray(chunk_story)
        self.vectors = np.asarray(chunk_vectors, dtype=np.float32)
        self.story_ids, self.story_row = np.unique(self.story, return_inverse=True)  # story id -> row, for the per-story maximum

    def stories_from_chunks(self, chunk_order, k: int = POOL) -> list[int]:
        """Ranked chunks -> ranked stories, each story placed by its best chunk."""
        seen: set = set()
        out: list[int] = []
        for i in chunk_order:
            s = int(self.story[i])
            if s not in seen:
                seen.add(s)
                out.append(s)
                if len(out) == k:
                    break
        return out

    def confidence(self, chunk_scores: np.ndarray) -> float:
        """BM25 confidence = best story score / second-best story score (a story's score is its best chunk's)."""
        story_best = np.full(len(self.story_ids), -np.inf)
        np.maximum.at(story_best, self.story_row, chunk_scores)
        second, best = np.partition(story_best, -2)[-2:]
        return float(best / max(second, 1e-6))

    def bm25_run(self, query: str) -> tuple[list[int], float]:
        """The BM25 story list over all chunks, and the confidence in it."""
        scores = np.asarray(self.bm25.get_scores(self.tok(query)))
        return self.stories_from_chunks(np.argsort(-scores)), self.confidence(scores)

    def dense_run(self, qvec: np.ndarray) -> list[int]:
        """The dense story list: the top 300 chunks by cosine, each story placed by its best chunk."""
        scores = self.vectors @ np.asarray(qvec, dtype=np.float32)
        n = min(DENSE_CHUNKS, len(scores))  # a corpus smaller than 300 chunks is simply ranked whole
        top = np.argpartition(-scores, n - 1)[:n]
        return self.stories_from_chunks(top[np.argsort(-scores[top])])

    @staticmethod
    def fuse(bm25_stories: list[int], dense_stories: list[int], confidence: float,
             T: float = SETTINGS["T"], w_low: float = SETTINGS["w_low"], w_high: float = SETTINGS["w_high"]) -> tuple[list[int], float]:
        """Adaptive weighted RRF: the dense list counts w_low when BM25 is confident (>= T), w_high otherwise."""
        w = w_low if confidence >= T else w_high
        return rrf_fuse_weighted([bm25_stories, dense_stories], [1, w]), w

    def retrieve(self, query: str, qvec: np.ndarray, **settings) -> dict:
        """The whole approach for one question: the top stories, the BM25 confidence and the weight that was used."""
        bm25_stories, conf = self.bm25_run(query)
        stories, w = self.fuse(bm25_stories, self.dense_run(qvec), conf, **settings)
        return {"stories": stories, "confidence": conf, "weight": w}
