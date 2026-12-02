#!/usr/bin/env python3
"""
score_story_expansion.py — Task 1 experiment: give gte every passage of the stories it likes best, and add the adaptive search
================================================================================================================================

The design, the rule and the prediction are in docs/task1_story_expansion.md and were fixed before this ran.

For each of the 318 questions (the 106 paired items of the harder set, each asked three ways) it
  1. takes today's candidate pool (saved by the earlier retrieval experiments: BM25 30 + dense 30, RRF, at most 60 chunks) and scores
     it with gte-reranker-modernbert-base: the control "T", re-scored on this machine so that every arm shares one setup;
  2. takes the best 5 stories by those scores (E: story expansion) and the best 10 stories of the adaptive search (A: the approach of the
     notebook "task1_organized", src/retrieval/adaptive_fusion.py, nothing tuned), and scores every chunk of those stories that is not
     in the pool yet;
  3. saves every score. analyze_story_expansion.py then builds each arm (E with M = 1..5 stories, A with K = 1..10, both together)
     from these scores alone, so it needs no GPU and the settings can be compared without another run.

Nothing here changes the chatbot.

Usage
-----
    python src/eval/score_story_expansion.py                    # all 318 questions (a Kaggle T4: about 10 minutes)
    python src/eval/score_story_expansion.py --limit 6          # a smoke test: 2 complete pairs -> expansion/smoke/
    python src/eval/score_story_expansion.py --stub --limit 6   # no models at all (fake scores, fake vectors): checks the logic only
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
import time
import zlib
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "retrieval"), str(SRC / "eval")]
import analyze_rerankers as ar  # noqa: E402
import eval_retrieval as er  # noqa: E402
import score_adaptive_fusion as saf  # noqa: E402
import score_answers as sa  # noqa: E402
import score_retrieval as sr  # noqa: E402
from adaptive_fusion import SETTINGS, AdaptiveFusion  # noqa: E402
from search import SearchIndex  # noqa: E402
from story_expansion import chunks_by_story, new_chunks, story_order  # noqa: E402

# Pinned on purpose: this experiment is about gte by name (it was run before the gte-or-bge decision was closed; the default is gte since
# 2026-12-01, see docs/task1_reranker_regression.md).
GTE_RERANKER = "cross-encoder:Alibaba-NLP/gte-reranker-modernbert-base"
E_MAX, A_MAX = 5, 10  # the deepest settings of the exploratory table; every smaller setting is a subset of what is scored here
SAVED = saf.SAVED  # the earlier runs that hold today's pools: {"selection": ..., "held-out": ...}


# --------------------------------------------------------------------------- #
class StubReranker:
    """No model: word overlap + a small hash-based jitter. Only for checking the logic on a laptop; never for a result."""
    dtype = "stub"

    def score(self, query: str, docs: list[str]) -> list[float]:
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        out = []
        for d in docs:
            overlap = len(q & set(re.findall(r"[a-z0-9]+", d.lower()))) / max(len(q), 1)
            jitter = (zlib.crc32((query + "|" + d[:200]).encode()) % 1000) / 1e5
            out.append(min(0.999, overlap + jitter))
        return out


def stub_embed(dim: int, text: str) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(text.encode()))
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--out-dir", default="artifacts/eval/expansion")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reranker", default=GTE_RERANKER)
    ap.add_argument("--stub", action="store_true", help="fake reranker and fake query vectors (no model, no download)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_start = time.perf_counter()
    out_dir = Path(args.out_dir) / ("smoke_stub" if args.stub else "smoke" if args.limit else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- the questions (the paired items only), in pair order so that a smoke test sees whole triples -----------------
    questions = [q for q in sa.build_questions(args.seed) if q["question_type"] in saf.TYPES]
    questions.sort(key=lambda q: (q["split"] != "selection", q.get("pair_id") or q["qid"], sr.ORDER[q["question_type"]]))
    if args.limit:
        questions = questions[:args.limit]
    saved: dict[str, dict] = {}
    for d in SAVED.values():
        for r in sr.read_jsonl(Path(d) / "retrieval_scores.jsonl"):
            saved[r["qid"]] = r  # today's pool of each question, as the earlier runs saved it
    missing = [q["qid"] for q in questions if q["qid"] not in saved]
    if missing:
        raise SystemExit(f"no saved pool for {len(missing)} questions (e.g. {missing[:3]}): artifacts/eval/hard_set*/retrieval_scores.jsonl is needed")
    kinds = dict(sorted(collections.Counter(q["question_type"] for q in questions).items()))
    print(f"{len(questions)} questions ({kinds}); {'STUB models' if args.stub else args.reranker}", flush=True)

    # ---- the index, the adaptive search, the query vectors ---------------------------------------------------------------
    ix = SearchIndex(args.index)
    spans = er.chunk_spans(ix)  # chunk -> (story, para_start, para_end), appendix chunks excluded
    by_story = chunks_by_story(spans)
    rows_db = {r["chunk_id"]: (r["story_id"], r["embed_text"]) for r in ix.db.execute("SELECT chunk_id, story_id, embed_text FROM chunks")}
    t = time.perf_counter()
    approach = AdaptiveFusion([rows_db[c][1] for c in ix.chunk_ids], [rows_db[c][0] for c in ix.chunk_ids], ix.chunk_vectors)
    print(f"BM25 of the adaptive search over {len(ix.chunk_ids)} chunks built in {time.perf_counter() - t:.1f} s", flush=True)
    if args.stub:
        dim = int(ix.chunk_vectors.shape[1])
        ix.embed_query = lambda text: stub_embed(dim, text)  # type: ignore[method-assign]
    t = time.perf_counter()
    vecs = saf.query_vectors(ix, questions, out_dir / "query_vectors.npz")
    embed_s = time.perf_counter() - t

    # ---- the reranker ------------------------------------------------------------------------------------------------------
    try:
        import torch
    except ImportError:
        torch = None
    cuda = torch is not None and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    if args.stub:
        rr = StubReranker()
    else:
        from rerank import Reranker

        rr = Reranker(args.reranker)
    load_s = time.perf_counter() - t
    print(f"reranker ready in {load_s:.1f} s (dtype {rr.dtype})", flush=True)

    text: dict[str, str] = {}

    def doc(cid: str) -> str:
        if cid not in text:
            text[cid] = ix.chunk(cid)["embed_text"]  # the reranker reads title + genre + body, as the pipeline does
        return text[cid]

    # ---- the run (resumable: a finished question is never scored twice) ----------------------------------------------------
    out = out_dir / "expansion_scores.jsonl"
    sa.sanitize_jsonl(out)
    done = {r["qid"] for r in sr.read_jsonl(out)} if out.exists() else set()
    todo = [q for q in questions if q["qid"] not in done]
    print(f"{len(done)} already scored, {len(todo)} to run", flush=True)
    n_extra, ms_all = [], []
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for n, q in enumerate(todo, 1):
            rec = saved[q["qid"]]
            pool = ar.pool_ids(rec)
            t = time.perf_counter()
            pool_scores = [round(float(s), 5) for s in rr.score(q["question"], [doc(c) for c in pool])]
            ms_pool = (time.perf_counter() - t) * 1000
            # E: the best stories by gte on the pool; A: the best stories of the adaptive search (its own, untouched)
            e_stories = story_order(dict(zip(pool, pool_scores)), spans)[:E_MAX]
            found = approach.retrieve(q["question"], vecs[q["qid"]])
            a_stories = [int(s) for s in found["stories"][:A_MAX]]
            extra = new_chunks(pool, e_stories + a_stories, by_story)
            t = time.perf_counter()
            extra_scores = [round(float(s), 5) for s in rr.score(q["question"], [doc(c) for c in extra])] if extra else []
            ms_extra = (time.perf_counter() - t) * 1000
            f.write(json.dumps({
                "qid": q["qid"], "split": q["split"], "set": q["question_type"], "pair_id": q.get("pair_id") or q["qid"],
                "story_id": int(q["story_id"]), "gold_paragraph": int(q["gold_paragraph"]),
                "pool": pool, "pool_scores": pool_scores, "extra": extra, "extra_scores": extra_scores,
                "e_stories": [int(s) for s in e_stories], "a_stories": a_stories,
                "a_conf": round(float(found["confidence"]), 4), "a_weight": float(found["weight"]),
                "ms_pool": round(ms_pool, 1), "ms_extra": round(ms_extra, 1), "warm": n > 2}) + "\n")
            f.flush()
            n_extra.append(len(extra))
            ms_all.append(ms_pool + ms_extra)
            if n in (1, 5) or n % 25 == 0 or n == len(todo):  # the first lines show early that the real models work
                print(f"  [{n}/{len(todo)}] {q['qid']}: pool {len(pool)} + {len(extra)} new chunks, {ms_pool + ms_extra:.0f} ms", flush=True)

    info = {"args": vars(args), "reranker": "stub" if args.stub else args.reranker, "dtype": rr.dtype, "n_questions": len(questions),
            "n_scored_this_run": len(todo), "settings": {"E_MAX": E_MAX, "A_MAX": A_MAX, "adaptive": SETTINGS},
            "load_s": round(load_s, 1), "query_embed_s": round(embed_s, 1),
            "extra_chunks_median": statistics.median(n_extra) if n_extra else None,
            "ms_per_question_median": round(statistics.median(ms_all), 1) if ms_all else None,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
            "wall_s_this_run": round(time.perf_counter() - t_start, 1), "hardware": sr.hardware()}
    (out_dir / "expansion_run_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(f"\nscored {len(todo)} questions in {info['wall_s_this_run']} s; median {info['extra_chunks_median']} new chunks per question; "
          f"scores: {out}\nnext: python src/eval/analyze_story_expansion.py --scores {out}", flush=True)


if __name__ == "__main__":
    main()
