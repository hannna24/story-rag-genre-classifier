#!/usr/bin/env python3
"""
search.py — retrieval over the indexes built by src/indexing/6_build_indexes.py
================================================================

One class, `SearchIndex`, holding the three ways to find something, plus the
context assembly the chatbot needs. Everything is local files: a SQLite
connection, a bm25s index and two NumPy matrices searched exactly.

    from search import SearchIndex
    ix = SearchIndex("artifacts/index")

    ix.story(457580)                      # exact lookup, or None
    ix.stories_by_title("cosmic rift")    # exact, substring, then fuzzy
    ix.stories_by_genre("Science Fiction")
    ix.genre_counts()                     # "how many Fantasy stories?"
    ix.stories_with_entity("Thorn")

    ix.keyword("who is the Reaper", k=10)         # BM25 over chunks
    ix.dense("a story about friendship", k=10)    # needs the embedding model
    ix.hybrid("who is the Reaper", k=10)          # both, merged by RRF
    ix.story_search("adventure and friendship")   # whole-story vectors

    ix.context("513427_02", window=1)     # chunk + neighbours, overlap removed
    ix.story_text(513427)                 # the whole cleaned story

Why exact search and not a vector database: 8,036 vectors of 1,024 dimensions
are 33 MB and one matrix multiply, measured at 1.5 ms per question on 2 CPU
cores. Swapping in Qdrant or LanceDB later means changing `dense()` and
`story_search()` here and nothing else.

Dense search needs the same model the index was built with; the model name is
read back from index_meta.json, so a mismatch is impossible to miss.

CLI
---
    python src/retrieval/search.py "who is the Reaper" --mode hybrid --k 5
    python src/retrieval/search.py --story-id 457580
    python src/retrieval/search.py --title "cosmic rift"
"""
from __future__ import annotations

import os

# bm25s imports JAX at import time when JAX is installed (Kaggle and Colab images ship
# it), and JAX then reserves ~75% of GPU 0 for itself. Measured: "14.5 GB in use, 7.2 GB
# by PyTorch" and out-of-memory for the LLM (Kaggle, 2× T4, 2026-11-27); the same cause
# explains the earlier Colab out-of-memory errors while embedding stories and
# reranking. BM25 needs no GPU, so JAX is pinned to the CPU before bm25s is imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import argparse
import difflib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

RRF_K = 60  # reciprocal-rank-fusion constant; 60 is the usual default
# bge-reranker-base, the chatbot's reranker, chosen in docs/task1_retrieval_eval.md: recall@5 0.953 vs
# Qwen3-Reranker-0.6B 0.947, 6x faster (306 vs 1,913 ms on a T4) and half the size. It keeps its own name so
# that scripts that must reproduce numbers recorded with it (the hard-set scoring runs, the Task 2 QA check)
# still ask for exactly this model, and so that the "before" side of a comparison is explicit. The Task 3 CPU
# chatbot names its own reranker (a Q8_0 GGUF of this model).
BASELINE_RERANKER = "cross-encoder:BAAI/bge-reranker-base"
# gte-reranker-modernbert-base (149M parameters): chosen on the harder questions by a rule fixed before the run
# (docs/task1_reranker_test.md) and confirmed on 45 unseen paired items (recall@5 original 0.96 -> 0.98, reworded
# 0.56 -> 0.89, no name 0.29 -> 0.67); it costs about twice as much as bge on a T4 (~440 vs ~210 ms per 60-passage
# pool). The answers check (docs/task1_reranker_e2e.md) gave correct answers on the hard questions 50% -> 77% but
# missed its small regression safeguard by one case (36 vs 38 of 40); the larger check of
# docs/task1_reranker_regression.md (290 cases, rule fixed before the run) found no difference (267 vs 267).
GTE_RERANKER = "cross-encoder:Alibaba-NLP/gte-reranker-modernbert-base"
# The chatbot's default since 2026-12-01 (final): gte, after both rules were met. bge-reranker-base stays available
# as BASELINE_RERANKER for the scripts that must reproduce numbers recorded with it, and the Task 3 CPU chatbot
# keeps its own bge Q8_0 reranker (the gte conversion for llama.cpp is untested).
DEFAULT_RERANKER = GTE_RERANKER


class SearchIndex:
    def __init__(self, index_dir: str | Path = "artifacts/index", load_vectors: bool = True,
                 embedder: str | None = None):
        """`embedder` overrides the query-side encoder named in index_meta.json — e.g.
        "llamacpp:http://127.0.0.1:8094" (Task 3: the same Qwen3-Embedding-0.6B as a Q8_0
        GGUF in llama-server, so the CPU app needs no torch). It must be the SAME model as
        the one that built the vectors, only differently quantized — checked by
        task3/src/5_check_retrieval_backends.py (cosine to the fp32 query vectors, recall@5)."""
        self.dir = Path(index_dir)
        self.meta = json.loads((self.dir / "index_meta.json").read_text(encoding="utf-8"))
        self.embedder_override = embedder
        self.db = sqlite3.connect(f"file:{self.dir / 'stories.db'}?mode=ro", uri=True,
                                  check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self._bm25 = None
        self._bm25_ids: list[str] = []
        self._encode = None
        self._filters: dict[str, np.ndarray] | None = None
        self._cards: dict[int, dict] | None = None
        self.chunk_vectors = self.story_vectors = None
        self.chunk_ids: list[str] = []
        self.story_ids: list[int] = []
        if load_vectors and (self.dir / "chunk_vectors.npy").exists():
            self.chunk_vectors = np.load(self.dir / "chunk_vectors.npy")
            self.story_vectors = np.load(self.dir / "story_vectors.npy")
            self.chunk_ids = json.loads((self.dir / "chunk_ids.json").read_text(encoding="utf-8"))
            self.story_ids = json.loads((self.dir / "story_ids.json").read_text(encoding="utf-8"))

    # ---------------- exact lookup (no model, no vectors) ------------------ #
    def story(self, story_id: int) -> dict | None:
        """A story by its id. Ids are random 4–6 digit numbers, not row numbers,
        so most numbers a person guesses do not exist — the caller says so."""
        r = self.db.execute("SELECT * FROM stories WHERE story_id = ?", (story_id,)).fetchone()
        return dict(r) if r else None

    def stories_by_title(self, title: str, limit: int = 5) -> list[dict]:
        """Exact match first, then substring, then fuzzy. Two titles are shared by
        two different stories each, so this always returns a list."""
        q = title.strip().lower()
        rows = self.db.execute("SELECT * FROM stories WHERE title_lower = ?", (q,)).fetchall()
        if not rows:
            rows = self.db.execute(
                "SELECT * FROM stories WHERE title_lower LIKE ? LIMIT ?", (f"%{q}%", limit)).fetchall()
        if not rows:
            all_titles = [r[0] for r in self.db.execute("SELECT DISTINCT title_lower FROM stories")]
            close = difflib.get_close_matches(q, all_titles, n=limit, cutoff=0.5)
            rows = [r for t in close for r in
                    self.db.execute("SELECT * FROM stories WHERE title_lower = ?", (t,)).fetchall()]
        return [dict(r) for r in rows[:limit]]

    def stories_by_genre(self, genre: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM stories WHERE lower(genre) = ? ORDER BY story_id", (genre.strip().lower(),)
        ).fetchall()
        return [dict(r) for r in rows]

    def genre_counts(self) -> dict[str, int]:
        """99 genres, not 100: Historical Adventure has 20 stories, the rest 10."""
        return {r["genre"]: r["n"] for r in self.db.execute(
            "SELECT genre, COUNT(*) n FROM stories WHERE valid = 1 GROUP BY genre ORDER BY n DESC, genre")}

    def stories_with_entity(self, name: str, limit: int = 20) -> list[dict]:
        """Characters and places are shared across stories (Sarah appears in 138),
        so this is a filter, not an answer: order by how often each story says it."""
        rows = self.db.execute(
            "SELECT s.*, e.mentions FROM entities e JOIN stories s USING (story_id) "
            "WHERE e.name_lower = ? ORDER BY e.mentions DESC LIMIT ?",
            (name.strip().lower(), limit)).fetchall()
        return [dict(r) for r in rows]

    def chunk(self, chunk_id: str) -> dict | None:
        """The chunk with its story's title, genre and warnings joined in, so a
        caller never has to look the story up to label or cite a hit."""
        r = self.db.execute(
            "SELECT c.*, s.title, s.genre, s.story_type, s.ending_truncated, s.has_alternative_endings "
            "FROM chunks c JOIN stories s USING (story_id) WHERE c.chunk_id = ?", (chunk_id,)).fetchone()
        return dict(r) if r else None

    def card(self, story_id: int) -> dict | None:
        """The story card from step 5 (summary, characters, setting, themes, ending),
        or None if the index was built without cards. "Summarise X" answers from this:
        ~250 tokens to the LLM instead of a whole story."""
        if self._cards is None:
            p = self.dir / "cards.jsonl"
            self._cards = ({c["story_id"]: c for c in map(json.loads, open(p, encoding="utf-8"))}
                           if p.exists() else {})
        return self._cards.get(story_id)

    def story_text(self, story_id: int) -> str | None:
        r = self.db.execute("SELECT text FROM stories WHERE story_id = ?", (story_id,)).fetchone()
        return r["text"] if r else None

    # ---------------- keyword ---------------------------------------------- #
    def _load_bm25(self):
        if self._bm25 is None:
            import bm25s
            import Stemmer

            self._bm25 = bm25s.BM25.load(str(self.dir / "bm25"), load_corpus=False)
            self._bm25_ids = json.loads((self.dir / "bm25" / "chunk_ids.json").read_text(encoding="utf-8"))
            self._stemmer = Stemmer.Stemmer("english")
        return self._bm25

    def keyword(self, query: str, k: int = 10, story_ids: list[int] | None = None,
                genre: str | None = None, exclude_appendix: bool = False) -> list[dict]:
        """BM25 over chunks. With filters it scores every chunk (`get_scores`, the
        same numbers `retrieve` returns — checked on "who is the Reaper") and masks,
        which at 7,037 chunks costs about a millisecond. The appendix is kept by
        default, as in the retrieval eval; the chatbot labels it as an alternative ending."""
        import bm25s

        bm25 = self._load_bm25()
        if not story_ids and not genre and not exclude_appendix:
            tokens = bm25s.tokenize(query, stopwords="en", stemmer=self._stemmer, show_progress=False)
            idx, scores = bm25.retrieve(tokens, k=min(k, len(self._bm25_ids)), show_progress=False,
                                          backend_selection="numpy")
            return [{"chunk_id": self._bm25_ids[int(i)], "score": float(s), "how": "keyword"}
                    for i, s in zip(idx[0], scores[0]) if s > 0]
        terms = bm25s.tokenize([query], stopwords="en", stemmer=self._stemmer, return_ids=False,
                               show_progress=False)[0]
        scores = np.asarray(bm25.get_scores(terms), dtype=np.float32)
        keep = self._mask(self._bm25_ids, story_ids, genre, exclude_appendix) & (scores > 0)
        return self._top_scores(scores, keep, self._bm25_ids, k, "keyword", "chunk_id")

    # ---------------- filters ---------------------------------------------- #
    def _mask(self, chunk_ids: list[str], story_ids: list[int] | None, genre: str | None,
              exclude_appendix: bool) -> np.ndarray:
        """Boolean mask over `chunk_ids` (BM25 order or vector order — both are
        checked by id, not assumed equal) for a list of stories and/or a genre."""
        f = self._chunk_table()
        keep = np.ones(len(chunk_ids), dtype=bool)
        if story_ids:
            wanted = set(story_ids)
            keep &= np.array([f[c][0] in wanted for c in chunk_ids])
        if genre:
            g = genre.strip().lower()
            keep &= np.array([f[c][1] == g for c in chunk_ids])
        if exclude_appendix:
            keep &= ~np.array([f[c][2] for c in chunk_ids])
        return keep

    def _chunk_table(self) -> dict[str, tuple[int, str, bool]]:
        if getattr(self, "_chunk_meta", None) is None:
            self._chunk_meta = {r["chunk_id"]: (r["story_id"], r["genre"], bool(r["is_appendix"]))
                                for r in self.db.execute(
                                    "SELECT chunk_id, story_id, is_appendix, lower(genre) genre "
                                    "FROM chunks JOIN stories USING (story_id)")}
        return self._chunk_meta

    @staticmethod
    def _top_scores(scores: np.ndarray, keep: np.ndarray, ids: list, k: int, how: str,
                    key: str) -> list[dict]:
        scores = np.where(keep, scores, -np.inf)
        k = min(k, int(np.isfinite(scores).sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [{key: ids[int(i)], "score": float(scores[i]), "how": how} for i in top]

    # ---------------- dense ------------------------------------------------ #
    def _load_encoder(self):
        """Load the model the index was built with — named in index_meta.json."""
        if self._encode is None:
            spec = self.embedder_override or self.meta.get("embedder")
            if not spec:
                raise RuntimeError(f"{self.dir}/index_meta.json has no embedder: "
                                   "build the vectors first (6_build_indexes.py --only-embeddings)")
            kind, _, ref = spec.partition(":")
            if kind == "static":
                import importlib.util  # 2_chunk_stories.py starts with a digit: load it by path
                _spec = importlib.util.spec_from_file_location(
                    "chunk_stories", Path(__file__).resolve().parents[1] / "indexing" / "2_chunk_stories.py")
                _mod = sys.modules["chunk_stories"] = importlib.util.module_from_spec(_spec)
                _spec.loader.exec_module(_mod)
                load_static_embedder = _mod.load_static_embedder

                embed = load_static_embedder(ref)
                self._encode = lambda texts: embed(texts).astype(np.float32)
            elif kind == "llamacpp":
                # llama-server --embedding --pooling last (Qwen3-Embedding: last token, EOS
                # appended by the GGUF tokenizer). OpenAI-style /v1/embeddings, order by index.
                import urllib.request
                url = ref.rstrip("/") + "/v1/embeddings"

                def _remote(texts: list[str]) -> np.ndarray:
                    req = urllib.request.Request(url, data=json.dumps({"input": texts}).encode(),
                                                 headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        data = sorted(json.loads(r.read())["data"], key=lambda d: d["index"])
                    m = np.asarray([d["embedding"] for d in data], dtype=np.float32)
                    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)
                self._encode = _remote
            else:
                import torch
                from sentence_transformers import SentenceTransformer

                # Device and dtype stated explicitly: a current sentence-transformers
                # loaded Qwen3-Embedding in bf16 on the CPU next to a GPU (seen on Colab,
                # 2026-11-27). GPU: fp16, as the index was built. CPU: float32, which is
                # faster than emulated bf16 on most CPUs.
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = SentenceTransformer(ref, device=device, model_kwargs={
                    "dtype": torch.float16 if device == "cuda" else torch.float32})
                self._encode = lambda texts: model.encode(
                    texts, normalize_embeddings=True, convert_to_numpy=True,
                    show_progress_bar=False).astype(np.float32)
        return self._encode

    def embed_query(self, query: str) -> np.ndarray:
        """Documents went in bare; a query carries the instruction prefix the
        index recorded (Qwen3-Embedding is trained that way)."""
        v = self._load_encoder()([self.meta.get("query_instruction", "") + query])[0]
        d = self.meta.get("dim")
        if d and v.shape[0] > d:  # Matryoshka truncation, as used when building
            v = v[:d]
        return v / (np.linalg.norm(v) + 1e-9)

    def _top(self, matrix, ids, q: np.ndarray, k: int, how: str, keep=None) -> list[dict]:
        if matrix is None:
            raise RuntimeError(f"no vectors in {self.dir} — run 6_build_indexes.py --only-embeddings")
        scores = matrix @ q
        if keep is not None:
            scores = np.where(keep, scores, -np.inf)
        k = min(k, int(np.isfinite(scores).sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        key = "chunk_id" if how == "dense" else "story_id"
        return [{key: ids[int(i)], "score": float(scores[i]), "how": how} for i in top]

    def dense(self, query: str, k: int = 10, genre: str | None = None,
              story_id: int | None = None, exclude_appendix: bool = True,
              story_ids: list[int] | None = None) -> list[dict]:
        """Exact cosine search over chunk vectors, with optional metadata filters
        (a mask over the matrix — no index to rebuild). `story_ids` takes a list
        (a comparison, or the stories a rare name occurs in); `story_id` is kept
        for older callers."""
        if self.chunk_vectors is None:
            raise RuntimeError(f"no vectors in {self.dir} — run 6_build_indexes.py --only-embeddings")
        if story_id is not None:
            story_ids = list(story_ids or []) + [story_id]
        keep = None
        if genre or story_ids or exclude_appendix:
            keep = self._mask(self.chunk_ids, story_ids, genre, exclude_appendix)
        return self._top(self.chunk_vectors, self.chunk_ids, self.embed_query(query), k, "dense", keep)

    def _filter_columns(self) -> dict[str, np.ndarray]:
        """Genre / story / appendix as arrays in chunk-vector row order, read once.
        A filter is then a boolean mask over the matrix — no index to rebuild."""
        if self._filters is None:
            rows = {r["chunk_id"]: r for r in self.db.execute(
                "SELECT chunk_id, story_id, is_appendix, lower(genre) genre "
                "FROM chunks JOIN stories USING (story_id)")}
            self._filters = {
                "story_id": np.array([rows[c]["story_id"] for c in self.chunk_ids]),
                "genre": np.array([rows[c]["genre"] for c in self.chunk_ids]),
                "is_appendix": np.array([bool(rows[c]["is_appendix"]) for c in self.chunk_ids]),
            }
        return self._filters

    def story_search(self, query: str, k: int = 5, genre: str | None = None) -> list[dict]:
        """Story vectors (whole-story text until the story cards exist): for 'find me
        a story about…' and theme questions, optionally within one genre."""
        keep = None
        if genre:
            g = genre.strip().lower()
            genre_of = {r[0]: r[1] for r in self.db.execute("SELECT story_id, lower(genre) FROM stories")}
            keep = np.array([genre_of.get(s) == g for s in self.story_ids])
        return self._top(self.story_vectors, self.story_ids, self.embed_query(query), k, "story", keep)

    # ---------------- hybrid ----------------------------------------------- #
    def hybrid(self, query: str, k: int = 10, candidates: int = 30, story_ids: list[int] | None = None,
               genre: str | None = None, prefer_ids: list[int] | None = None,
               story_id: int | None = None, exclude_appendix: bool | None = None) -> list[dict]:
        """Reciprocal rank fusion of keyword and dense hits: score = sum 1/(60 + rank).
        Ranks, not scores, so BM25 and cosine never need to be put on one scale.

        `story_ids` / `genre` are hard filters on both methods. `prefer_ids` is a
        soft one (the router's rare-name stories): both methods are run a second
        time inside those stories and the extra runs are fused in, so their chunks
        gain rank score without anything else being excluded.

        `exclude_appendix`: None keeps each method's default (keyword keeps the
        alternative-ending chunks, dense drops them — what the retrieval eval
        measured); True drops them from both, as the chatbot does unless the
        question asks about alternative endings."""
        if story_id is not None:
            story_ids = list(story_ids or []) + [story_id]
        scope = {"story_ids": story_ids, "genre": genre}
        kw_app = {} if exclude_appendix is None else {"exclude_appendix": exclude_appendix}
        runs = [self.keyword(query, candidates, **scope, **kw_app)]
        fallback = None
        try:
            runs.append(self.dense(query, candidates, **scope, **kw_app))
        except (RuntimeError, ImportError) as e:  # no vectors / no model installed
            fallback = str(e)
        if prefer_ids and not story_ids:
            pref = {"story_ids": prefer_ids, "genre": genre}
            runs.append(self.keyword(query, candidates, **pref, **kw_app))
            if fallback is None:
                runs.append(self.dense(query, candidates, **pref, **kw_app))
        fused: dict[str, dict] = {}
        for run in runs:
            for rank, hit in enumerate(run):
                e = fused.setdefault(hit["chunk_id"], {"chunk_id": hit["chunk_id"], "score": 0.0, "how": []})
                e["score"] += 1.0 / (RRF_K + rank + 1)
                e["how"].append(hit["how"])
        out = sorted(fused.values(), key=lambda h: -h["score"])[:k]
        for h in out:
            h["how"] = "+".join(h["how"])
            if fallback:
                h["note"] = "keyword only: " + fallback
        return out

    # ---------------- rerank ----------------------------------------------- #
    def rerank(self, query: str, k: int = 10, candidates: int = 30,
               reranker: str = DEFAULT_RERANKER, depth: int | None = None, **scope) -> list[dict]:
        """Hybrid's union of the top `candidates` from keyword and from dense (up to
        2 × candidates chunks), re-scored by a cross-encoder that reads the question
        and each passage together. The passage is `embed_text` (title / genre /
        section header + body), so the reranker knows which story it is reading.
        The reranker is loaded once per SearchIndex and reused.

        `depth` (Task 3, CPU): re-score only the top `depth` of the fused hybrid list
        instead of the whole union. On a laptop CPU each passage costs ~0.3 s, and
        task3/docs/step5b_rerank_depth.md measured recall@5 0.894 / 0.929 / 0.953 /
        0.976 for depth 0 / 10 / 20 / 30 → the CPU deployment uses 20. None = all."""
        if getattr(self, "_reranker", None) is None or self._reranker.spec != reranker:
            if getattr(self, "_reranker", None) is not None:  # free the old one first
                self._reranker = None
                import gc
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except ImportError:
                    pass
            if str(Path(__file__).resolve().parent) not in sys.path:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
            from rerank import Reranker

            self._reranker = Reranker(reranker)
        pool = self.hybrid(query, k=depth or 2 * candidates, candidates=candidates, **scope)  # same filters
        texts = [self.chunk(h["chunk_id"])["embed_text"] for h in pool]
        for h, s in zip(pool, self._reranker.score(query, texts)):
            h["fused_score"], h["score"] = h["score"], s
            h["how"] += "+rerank"
        return sorted(pool, key=lambda h: -h["score"])[:k]

    # ---------------- context for the answer ------------------------------- #
    @staticmethod
    def _join(chunks: list[dict]) -> str:
        """Consecutive chunks as one text: each later chunk starts with the 1–2
        sentences the previous one ended with (`overlap_chars`), so those are cut."""
        parts = [chunks[0]["text"]] + [x["text"][x["overlap_chars"]:] for x in chunks[1:]]
        return "\n\n".join(p.strip() for p in parts if p.strip())

    def passages(self, chunk_ids: list[str]) -> list[dict]:
        """Any set of chunk ids (e.g. several hits' windows) as non-overlapping
        passages: grouped by story, in story order, merged where they are
        consecutive. Stories keep the order in which they first appear in
        `chunk_ids`, so the best hit's story comes first."""
        recs = {}
        for cid in dict.fromkeys(chunk_ids):
            c = self.chunk(cid)
            if c:
                recs[cid] = c
        story_order = list(dict.fromkeys(c["story_id"] for c in recs.values()))
        out = []
        for sid in story_order:
            cs = sorted((c for c in recs.values() if c["story_id"] == sid), key=lambda c: c["chunk_index"])
            run = [cs[0]]
            for c in cs[1:] + [None]:
                if c is not None and c["chunk_index"] == run[-1]["chunk_index"] + 1 \
                        and bool(c["is_appendix"]) == bool(run[-1]["is_appendix"]):
                    run.append(c)
                    continue
                out.append({"story_id": sid, "chunk_ids": [x["chunk_id"] for x in run],
                            "section": run[0]["section"], "is_appendix": bool(run[0]["is_appendix"]),
                            "text": self._join(run),
                            "story": {k: run[0][k] for k in ("title", "genre", "story_type",
                                                             "ending_truncated", "has_alternative_endings")}})
                if c is not None:
                    run = [c]
        return out

    def context(self, chunk_id: str, window: int = 1) -> dict:
        """The hit chunk plus `window` neighbours each side, joined with the
        repeated overlap sentences removed (overlap_chars says how many)."""
        c = self.chunk(chunk_id)
        if c is None:
            raise KeyError(chunk_id)
        got = [c]
        cur = c
        for _ in range(window):
            if not cur["prev_chunk_id"]:
                break
            cur = self.chunk(cur["prev_chunk_id"])
            got.insert(0, cur)
        cur = c
        for _ in range(window):
            if not cur["next_chunk_id"]:
                break
            cur = self.chunk(cur["next_chunk_id"])
            got.append(cur)
        return {"story_id": c["story_id"], "chunk_ids": [x["chunk_id"] for x in got],
                "section": c["section"], "is_appendix": bool(c["is_appendix"]),
                "text": self._join(got),
                "story": dict(self.db.execute(
                    "SELECT title, genre, story_type, ending_truncated, has_alternative_endings "
                    "FROM stories WHERE story_id = ?", (c["story_id"],)).fetchone())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?")
    ap.add_argument("--index", default="artifacts/index")
    ap.add_argument("--mode", choices=["hybrid", "keyword", "dense", "story"], default="hybrid")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--genre", default=None)
    ap.add_argument("--story-id", type=int, default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--entity", default=None)
    ap.add_argument("--genre-counts", action="store_true")
    ap.add_argument("--context", type=int, default=0, help="also print the hit with N neighbours")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ix = SearchIndex(args.index)

    if args.genre_counts:
        counts = ix.genre_counts()
        print(f"{len(counts)} genres, {sum(counts.values())} stories")
        for g, n in list(counts.items())[:5]:
            print(f"  {n:>3}  {g}")
        return
    if args.story_id is not None and not args.query:
        s = ix.story(args.story_id)
        print(json.dumps({k: v for k, v in s.items() if k != "text"}, indent=1) if s
              else f"no story has id {args.story_id} (ids are random, 1328-998783)")
        return
    if args.title:
        for s in ix.stories_by_title(args.title):
            print(f"{s['story_id']}  {s['title']}  ({s['genre']}, {s['n_chunks']} chunks)")
        return
    if args.entity:
        for s in ix.stories_with_entity(args.entity):
            print(f"{s['story_id']}  {s['title']}  ({s['genre']}) — {s['mentions']} mentions")
        return
    if not args.query:
        ap.error("give a query, or one of --story-id / --title / --entity / --genre-counts")

    kw = {"genre": args.genre, "story_id": args.story_id}
    if args.mode == "keyword":
        hits = ix.keyword(args.query, args.k)
    elif args.mode == "dense":
        hits = ix.dense(args.query, args.k, **kw)
    elif args.mode == "story":
        hits = ix.story_search(args.query, args.k)
    else:
        hits = ix.hybrid(args.query, args.k, **kw)

    for h in hits:
        if "story_id" in h:
            s = ix.story(h["story_id"])
            print(f"{h['score']:.4f}  {s['title']} ({s['genre']})")
            continue
        c = ix.chunk(h["chunk_id"])
        flag = " [alternative ending]" if c["is_appendix"] else ""
        print(f"{h['score']:.4f}  {h['chunk_id']}  {c['title']} ({c['genre']}, {c['position']}){flag}"
              + (f"  via {h['how']}" if "how" in h else ""))
        print("    " + " ".join(c["text"].split())[:220] + "…")
    if args.context and hits and "chunk_id" in hits[0]:
        ctx = ix.context(hits[0]["chunk_id"], args.context)
        print(f"\n--- context for {hits[0]['chunk_id']}: {ctx['chunk_ids']} "
              f"({len(ctx['text'].split())} words) ---\n{ctx['text']}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:  # piping into head / less closes stdout early
        sys.stderr.close()
