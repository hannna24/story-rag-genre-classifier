#!/usr/bin/env python3
"""
score_story_level.py — Task 1 experiment: find the story first (from its summary), then the passage inside it
==============================================================================================================

The design and the adoption rule are in docs/task1_story_level_search.md and were fixed before this ran.

What it does, per question
--------------------------
  0. Today's pipeline, unchanged (score_retrieval.retrieve): keyword + dense + hybrid pool + reranker. It is
     recomputed here so the baseline and the new pipeline come from the same run, and it is compared with the
     earlier run as an integrity check.
  1. Story ranking. Each of the 999 stories is a short document: the chunks' `Title / Genre` header + its summary
     (the Claude-written summaries Summarize mode already uses; the trailing "[Title, id]" tag removed).
     Four story rankers are saved:
        chunk           today's evidence: a story's best reranked chunk in the pool
        summary_dense   cosine between the question vector and the summary vector (the SAME question vector as
                        the chunk search: no extra model call)
        summary_bm25    BM25 over the summaries
        fused           reciprocal rank fusion (k = 60) of the three   <- the primary
  2. Passages. All non-appendix chunks of the top MAX_K = 5 fused stories are scored by the reranker once; the
     analysis reads K = 1, 2, 3, 5 off that single scoring (primary K = 3).

Usage
-----
    python src/eval/score_story_level.py --export-summaries artifacts/cache/summaries.db   # once, on the laptop
    python src/eval/score_story_level.py                                                   # the run (GPU)
    python src/eval/score_story_level.py --limit 3 --out artifacts/eval/hard_set/smoke_story_level.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
sys.path.insert(0, str(HERE))
from search import BASELINE_RERANKER, SearchIndex  # noqa: E402
import analyze_hard_set as ah  # noqa: E402
import analyze_story_level as asl  # noqa: E402
import eval_retrieval as er  # noqa: E402
import score_retrieval as sr  # noqa: E402

RRF_K = 60  # as in search.py
MAX_K = 5  # stage 2 scores the chunks of this many top stories; K = 1, 2, 3, 5 are read off
CITATION = re.compile(r"\s*\[[^\[\]]*,\s*\d+\]\s*$")  # "[Kingdom's Forgotten Tales, 1328]" at the end of a summary
SUMMARY_LABEL = "precomputed:Claude"


def export_summaries(cache: Path, out: Path) -> None:
    """summaries.db -> a small JSON {story_id: summary} that the GPU run can carry (no citation tag)."""
    db = sqlite3.connect(f"file:{cache}?mode=ro", uri=True)
    rows = db.execute("SELECT story_id, summary FROM summaries WHERE model = ?", (SUMMARY_LABEL,)).fetchall()
    data = {str(sid): CITATION.sub("", text).strip() for sid, text in rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"{len(data)} summaries -> {out} (median {int(np.median([len(v.split()) for v in data.values()]))} words)")


class StoryIndex:
    """The 999 stories as short documents, searchable by vector and by BM25."""

    def __init__(self, ix: SearchIndex, summaries: dict[int, str]):
        import bm25s
        import Stemmer

        rows = ix.db.execute("SELECT story_id, title, genre FROM stories WHERE valid = 1 ORDER BY story_id").fetchall()
        self.ids = [r["story_id"] for r in rows]
        missing = [i for i in self.ids if i not in summaries]
        if missing:
            raise SystemExit(f"{len(missing)} stories have no summary, e.g. {missing[:5]}")
        self.texts = [f"Title: {r['title']}\nGenre: {r['genre']}\n\n{summaries[r['story_id']]}" for r in rows]
        t = time.perf_counter()
        encode = ix._load_encoder()  # the model the chunk vectors were made with; documents go in bare
        vecs = np.vstack([encode(self.texts[i:i + 32]) for i in range(0, len(self.texts), 32)]).astype(np.float32)
        d = ix.meta.get("dim")
        if d and vecs.shape[1] > d:
            vecs = vecs[:, :d]
        self.vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
        self.embed_s = round(time.perf_counter() - t, 1)
        self._bm25s, self._stemmer = bm25s, Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(self.texts, stopwords="en", stemmer=self._stemmer, show_progress=False)
        self._bm25 = bm25s.BM25()
        self._bm25.index(tokens, show_progress=False)

    def dense(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        s = self.vecs @ q
        return [(self.ids[i], float(s[i])) for i in np.argsort(-s)[:k]]

    def keyword(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = self._bm25s.tokenize([query], stopwords="en", stemmer=self._stemmer, return_ids=False,
                                     show_progress=False)[0]
        s = np.asarray(self._bm25.get_scores(terms), dtype=np.float32)
        return [(self.ids[i], float(s[i])) for i in np.argsort(-s)[:k] if s[i] > 0]


def rrf(lists: list[list[int]]) -> list[tuple[int, float]]:
    score: dict[int, float] = collections.defaultdict(float)
    for lst in lists:
        for rank, sid in enumerate(lst):
            score[sid] += 1.0 / (RRF_K + rank + 1)
    return sorted(score.items(), key=lambda kv: -kv[1])


def chunk_story_ranking(rec: dict, spans: dict) -> list[tuple[int, float]]:
    """Today's evidence about stories: each story's best reranker probability among the pooled chunks."""
    best: dict[int, float] = {}
    for cid, _rrf, prob, _how in rec["pool"]:
        if cid in spans:
            sid = spans[cid][0]
            best[sid] = max(best.get(sid, 0.0), prob)
    return sorted(best.items(), key=lambda kv: -kv[1])


def run_one(ix: SearchIndex, reranker, sidx: StoryIndex, spans: dict, chunks_of: dict, q: dict, candidates: int) -> dict:
    rec = sr.retrieve(ix, reranker, q, candidates)  # today's pipeline, unchanged
    query = q["question"]
    t = time.perf_counter()
    qvec = ix.embed_query(query)  # the vector the chunk search used too: shared at deployment
    t_embed = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    dense, kw = sidx.dense(qvec, 20), sidx.keyword(query, 20)
    chunk = chunk_story_ranking(rec, spans)
    fused = rrf([[s for s, _ in chunk], [s for s, _ in dense], [s for s, _ in kw]])
    t_stage1 = (time.perf_counter() - t) * 1000
    cand = [(cid, rank) for rank, (sid, _) in enumerate(fused[:MAX_K]) for cid in chunks_of[sid]]
    t = time.perf_counter()
    scores = reranker.score(query, [ix.chunk(cid)["embed_text"] for cid, _ in cand])
    t_stage2 = (time.perf_counter() - t) * 1000
    rec["stories"] = {"chunk": [[s, round(v, 5)] for s, v in chunk[:10]], "summary_dense": [[s, round(v, 5)] for s, v in dense[:10]],
                      "summary_bm25": [[s, round(v, 4)] for s, v in kw[:10]], "fused": [[s, round(v, 6)] for s, v in fused[:10]]}
    rec["stage2"] = [[cid, round(float(s), 5), rank] for (cid, rank), s in zip(cand, scores)]
    rec["ms2"] = {"embed": round(t_embed, 1), "stage1": round(t_stage1, 1), "stage2": round(t_stage2, 1), "passages": len(cand)}
    return rec


def smoke_summary(records: list[dict], ix: ah.Index) -> str:
    """For a tiny run: where does the gold story rank in each story ranker, and is the gold passage in the K = 3 list?"""
    L = ["", "smoke test (too few questions for the paired analysis):", "| qid | set | gold story rank: today / summary dense / BM25 / fused | gold passage in top 5, K = 3 |", "|---|---|---|---|"]
    for r in records:
        if r["gold_paragraph"] is None:
            continue
        ranks = []
        for rk in asl.RANKERS:
            lst = asl.story_list(r, rk)
            ranks.append(str(lst.index(r["story_id"]) + 1) if r["story_id"] in lst else "-")
        L.append(f"| {r['qid']} | {r['set']} | {' / '.join(ranks)} | {asl.hit(ix, r, asl.new_passages(r, 3), 5)} |")
    return "\n".join(L)


def reproduction(records: list[dict], previous: Path) -> str | None:
    """Is today's pipeline, recomputed here, the one of the earlier run? (top 5 and reranker scores)"""
    if not previous.exists():
        return None
    old = {r["qid"]: r for r in sr.read_jsonl(previous)}
    same = total = 0
    worst = 0.0
    for r in records:
        o = old.get(r["qid"])
        if not o:
            continue
        total += 1
        same += sr.ranked_ids(r, "rerank")[:5] == sr.ranked_ids(o, "rerank")[:5]
        po = {p[0]: p[2] for p in o["pool"]}
        worst = max([worst] + [abs(p[2] - po[p[0]]) for p in r["pool"] if p[0] in po])
    return f"identical reranked top 5 for {same}/{total} questions; largest reranker-probability difference {worst:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", nargs="+", default=sr.DEFAULT_QUESTIONS)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--summaries", default="artifacts/eval/hard_set/story_summaries.json")
    ap.add_argument("--out", default="artifacts/eval/hard_set/story_level_scores.jsonl")
    ap.add_argument("--previous", default="artifacts/eval/hard_set/retrieval_scores.jsonl",
                    help="the earlier run's scores, for the baseline reproduction check")
    ap.add_argument("--reranker", default=BASELINE_RERANKER,
                    help="default: bge-reranker-base, the one the recorded story-level numbers were made with")
    ap.add_argument("--candidates", type=int, default=30, help="per method, today's setting")
    ap.add_argument("--limit", type=int, default=0, help="first N questions of each file (smoke test)")
    ap.add_argument("--export-summaries", default=None, metavar="SUMMARIES_DB",
                    help="write --summaries from the summary cache and exit")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.export_summaries:
        export_summaries(Path(args.export_summaries), Path(args.summaries))
        return
    t_start = time.perf_counter()

    from rerank import Reranker

    qs = sr.load_questions(args.questions, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["qid"] for r in sr.read_jsonl(out)} if out.exists() else set()
    todo = [q for q in qs if q["qid"] not in done]
    print(f"{len(qs)} questions: {len(done & {q['qid'] for q in qs})} already scored, {len(todo)} to run", flush=True)

    ix = SearchIndex(args.index)
    reranker = Reranker(args.reranker)
    summaries = {int(k): v for k, v in json.loads(Path(args.summaries).read_text(encoding="utf-8")).items()}
    sidx = StoryIndex(ix, summaries)
    print(f"{len(sidx.ids)} summaries embedded in {sidx.embed_s} s; BM25 over the summaries built", flush=True)
    spans = er.chunk_spans(ix)  # non-appendix chunks: chunk -> (story, para_start, para_end)
    chunks_of: dict[int, list[str]] = collections.defaultdict(list)
    for cid, (sid, a, _b) in sorted(spans.items(), key=lambda kv: (kv[1][0], kv[1][1])):
        chunks_of[sid].append(cid)

    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for n, q in enumerate(todo, 1):
            rec = run_one(ix, reranker, sidx, spans, chunks_of, q, args.candidates)
            rec["warm"] = n > 2
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  [{n}/{len(todo)}] {q['qid']}  stage 1 {rec['ms2']['stage1']:.0f} ms, stage 2 {rec['ms2']['stage2']:.0f} ms "
                      f"({rec['ms2']['passages']} passages)", flush=True)

    wanted = {q["qid"] for q in qs}
    records = [r for r in sr.read_jsonl(out) if r["qid"] in wanted]
    index = ah.Index(args.index)
    repro = reproduction(records, Path(args.previous))
    info = {"args": vars(args), "n_questions": len(records), "wall_s_this_run": round(time.perf_counter() - t_start, 1),
            "hardware": sr.hardware(), "summary_embed_s": sidx.embed_s, "baseline_reproduction": repro}
    if sr.paired_ids(records):
        res = asl.analyse(records, index)
        info["headline"] = asl.headline(res)
        print(info["headline"])
    else:
        info["headline"] = smoke_summary(records, index)
        print(info["headline"])
    out.with_name(out.stem + "_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(f"\nbaseline reproduction vs the earlier run: {repro}")
    print(f"hardware: {json.dumps(info['hardware'])}\nscores: {out}")


if __name__ == "__main__":
    main()
