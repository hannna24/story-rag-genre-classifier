#!/usr/bin/env python3
"""
score_retrieval.py — Task 1: run the harder question set through the real retrieval pipeline
and keep every score
===========================================================================================

Why this exists
---------------
`eval_retrieval.py` prints one number per mode. The harder question set (claude_questions.py)
needs more: which of the three phrasings of one paragraph the system loses; whether a miss is a
chunk that never entered the reranker's pool or one the reranker buried; whether the reranker's
score gap can tell a sure answer from a doubtful one (a confidence gate); how false-premise
questions score. All of that can be computed offline, on a laptop, *if the raw scores are kept*.
So this script keeps them, and the analysis is a separate CPU-only step.

What it runs — the Task 1 (GPU) setting, unscoped (no router, no story filter)
-----------------------------------------------------------------------------
    keyword   BM25 over chunks, top 30
    dense     Qwen3-Embedding-0.6B, top 30
    hybrid    reciprocal rank fusion of the two lists: a pool of up to 60 chunks
    rerank    bge-reranker-base scores EVERY chunk of the pool (no depth cut-off, as on the GPU)

The calls and defaults are those of eval_retrieval.py and SearchIndex.rerank() (keyword keeps the
alternative-ending chunks, dense drops them; the pool is built exactly as rerank() builds it), so
the numbers are comparable with docs/task1_retrieval_eval.md.

Output (resumable: finished questions are skipped, so a dropped Colab session can be rerun)
------------------------------------------------------------------------------------------
    <out>                 one JSON line per question:
                            qid, set, story_id, gold_paragraph, pair_id, pair_note,
                            keyword  [[chunk_id, bm25 score], ...30]
                            dense    [[chunk_id, cosine], ...30]
                            pool     [[chunk_id, rrf score, rerank score, how], ...≤60] in RRF order
                            ms       time per stage;  warm  false for the first 2 questions
    <out stem>_info.json  hardware, library versions, latencies, peak VRAM, the summary tables and
                          the integrity checks below

At the end it prints recall@1/5/10, MRR@10, story recall@5 and "gold chunk in the pool" per phrasing
and mode, twice: over every question ("all") and over the items that have all three versions and no
writer flag ("paired", the subset the paired comparisons are made on).

Integrity checks (printed and saved)
------------------------------------
  * every non-false-premise question's gold paragraph is covered by some chunk of the index;
  * keyword ranks of the original questions equal the earlier run's, question by question
    (BM25 is deterministic, so this proves the index, the tokenisation and this code path are the
    ones the earlier numbers came from).

Usage
-----
    python src/eval/score_retrieval.py                        # everything (Colab T4: a few minutes)
    python src/eval/score_retrieval.py --limit 3 --out artifacts/eval/hard_set/smoke.jsonl
    python src/eval/score_retrieval.py --keyword-only         # no models: a check anyone can run
"""
from __future__ import annotations

import argparse
import collections
import json
import platform
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
sys.path.insert(0, str(HERE))
from search import BASELINE_RERANKER, SearchIndex  # noqa: E402
import eval_retrieval as er  # noqa: E402

STAGES = ("keyword", "dense", "hybrid", "rerank")
SETS = ("original", "reworded", "no_name")  # phrasings of the same gold paragraph
ORDER = {"original": 0, "reworded": 1, "no_name": 2, "false_premise": 3}
DEFAULT_QUESTIONS = ["artifacts/eval/questions_hard.jsonl", "artifacts/eval/questions_false_premise.jsonl"]


def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_questions(paths: list[str], limit: int) -> list[dict]:
    """Questions sorted so that the versions of one paragraph run together; `limit` = the first N
    of each file (a smoke test then sees a whole triple and some false-premise questions)."""
    out: list[dict] = []
    for p in paths:
        rows = sorted(read_jsonl(p), key=lambda q: (q.get("pair_id") or q["qid"], ORDER[q["question_type"]]))
        out += rows[:limit] if limit else rows
    return out


# --------------------------------------------------------------------------- #
def retrieve(ix: SearchIndex, reranker, q: dict, candidates: int) -> dict:
    """All four stages for one question, with the calls SearchIndex.rerank() makes."""
    query, ms = q["question"], {}

    def timed(stage: str, fn):
        t = time.perf_counter()
        out = fn()
        ms[stage] = round((time.perf_counter() - t) * 1000, 1)
        return out

    kw = timed("keyword", lambda: ix.keyword(query, candidates))
    rec = {"qid": q["qid"], "set": q["question_type"], "story_id": q["story_id"],
           "gold_paragraph": q.get("gold_paragraph"), "pair_id": q.get("pair_id") or q["qid"],
           "pair_note": q.get("pair_note"),
           "keyword": [[h["chunk_id"], round(h["score"], 5)] for h in kw], "dense": [], "pool": []}
    if reranker is not None:
        dn = timed("dense", lambda: ix.dense(query, candidates))
        pool = timed("hybrid", lambda: ix.hybrid(query, k=2 * candidates, candidates=candidates))
        texts = [ix.chunk(h["chunk_id"])["embed_text"] for h in pool]  # the reranker reads title + genre + body
        scores = timed("rerank", lambda: reranker.score(query, texts))
        rec["dense"] = [[h["chunk_id"], round(h["score"], 5)] for h in dn]
        rec["pool"] = [[h["chunk_id"], round(h["score"], 6), round(float(s), 5), h["how"]]
                       for h, s in zip(pool, scores)]
    rec["ms"] = ms
    return rec


def ranked_ids(rec: dict, mode: str) -> list[str]:
    """The chunk ids of one mode, best first."""
    if mode == "keyword":
        return [c for c, _ in rec["keyword"]]
    if mode == "dense":
        return [c for c, _ in rec["dense"]]
    if mode == "hybrid":
        return [p[0] for p in rec["pool"]]  # the pool is stored in RRF order
    return [p[0] for p in sorted(rec["pool"], key=lambda p: -p[2])]


def paired_ids(records: list[dict]) -> set[str]:
    """Items that have all three versions and no writer flag: the subset paired tests are made on."""
    versions: dict[str, set] = collections.defaultdict(set)
    for r in records:
        versions[r["pair_id"]].add(r["set"])
    flagged = {r["pair_id"] for r in records if r.get("pair_note")}
    return {p for p, v in versions.items() if set(SETS) <= v and p not in flagged}


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return round(sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)), 3)


# --------------------------------------------------------------------------- #
def summarize(records: list[dict], spans: dict) -> dict:
    """Recall tables per view (all / paired), phrasing and mode, from the saved ranked lists."""
    paired = paired_ids(records)
    out: dict = {"paired_items": len(paired), "tables": {}}
    for view, keep in (("all", lambda r: True), ("paired", lambda r: r["pair_id"] in paired)):
        for s in SETS:
            rows = [r for r in records if r["set"] == s and keep(r)]
            for mode in STAGES:
                per_q, in_pool = [], []
                for r in rows:
                    ids = ranked_ids(r, mode)
                    if not ids:
                        continue  # this stage was not run
                    cr, sr = er.first_correct_rank([{"chunk_id": c} for c in ids[:10]], spans,
                                                   r["story_id"], r["gold_paragraph"])
                    per_q.append({"chunk_rank": cr, "story_rank": sr})
                    if mode == "rerank":  # could the reranker have found it at all?
                        in_pool.append(er.first_correct_rank([{"chunk_id": c} for c in ids], spans,
                                                             r["story_id"], r["gold_paragraph"])[0] is not None)
                if per_q:
                    m = er.metrics(per_q)
                    if in_pool:
                        m["gold_in_pool"] = round(sum(in_pool) / len(in_pool), 3)
                    out["tables"][f"{view}/{s}/{mode}"] = m
    return out


def false_premise_summary(records: list[dict], spans: dict) -> dict | None:
    """False-premise questions have no gold paragraph, so no recall. What is checked instead: does the
    reranker score them lower than answerable questions (could a score floor refuse them), and does
    retrieval still land in the story the question names (the premise is about one of its characters)."""
    fp = [r for r in records if r["set"] == "false_premise" and r["pool"]]
    ans = [r for r in records if r["set"] in SETS and r["pool"]]
    if not fp or not ans:
        return None
    top = lambda r: max(p[2] for p in r["pool"])  # noqa: E731
    in_top5 = sum(r["story_id"] in {spans[c][0] for c in ranked_ids(r, "rerank")[:5] if c in spans} for r in fp)
    return {"n": len(fp), "named_story_in_top5": in_top5,
            "median_top_rerank_score_false_premise": round(statistics.median(map(top, fp)), 3),
            "median_top_rerank_score_answerable": round(statistics.median(map(top, ans)), 3),
            "auroc_answerable_vs_false_premise": auroc([top(r) for r in ans], [top(r) for r in fp])}


def latencies(records: list[dict]) -> dict:
    """Median and p95 per stage over the warm questions (the first two include model loading)."""
    warm = [r for r in records if r.get("warm", True)]
    out = {}
    for stage in STAGES:
        vals = sorted(r["ms"][stage] for r in warm if stage in r["ms"])
        if vals:
            out[stage] = {"median_ms": round(statistics.median(vals), 1),
                          "p95_ms": vals[max(0, int(len(vals) * 0.95) - 1)], "n": len(vals)}
    return out


def integrity(records: list[dict], spans: dict, reference: Path | None) -> dict:
    by_story = collections.defaultdict(list)
    for sid, a, b in spans.values():
        by_story[sid].append((a, b))
    asked = [r for r in records if r["gold_paragraph"] is not None]
    uncovered = [r["qid"] for r in asked
                 if not any(a <= r["gold_paragraph"] <= b for a, b in by_story.get(r["story_id"], []))]
    res = {"gold_paragraph_covered": f"{len(asked) - len(uncovered)}/{len(asked)}", "uncovered": uncovered}
    if reference and reference.exists():
        old = {x["qid"]: x["chunk_rank"] for x in json.loads(reference.read_text(encoding="utf-8"))
               ["shift/keyword"]["per_question"]}
        same = diff = 0
        mismatches = []
        for r in records:
            if r["set"] != "original" or r["qid"] not in old:
                continue
            cr, _ = er.first_correct_rank([{"chunk_id": c} for c in ranked_ids(r, "keyword")[:10]], spans,
                                          r["story_id"], r["gold_paragraph"])
            if cr == old[r["qid"]]:
                same += 1
            else:
                diff += 1
                mismatches.append({"qid": r["qid"], "now": cr, "earlier": old[r["qid"]]})
        res["keyword_rank_same_as_earlier_run"] = f"{same}/{same + diff}"
        res["keyword_rank_mismatches"] = mismatches
    return res


def markdown_tables(summary: dict) -> str:
    L = []
    for view in ("all", "paired"):
        rows = [(k, v) for k, v in summary["tables"].items() if k.startswith(view + "/")]
        if not rows:
            continue
        L += [f"\n**{view}**" + (f" ({summary['paired_items']} items with all three versions, writer-flagged items "
                                 "left out)" if view == "paired" else " (every question that was run)"), "",
              "| phrasing | mode | n | recall@1 | recall@5 | recall@10 | MRR@10 | story@5 | gold in pool |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, m in rows:
            _, s, mode = k.split("/")
            L.append(f"| {s} | {mode} | {m['n']} | {m['recall@1']} | {m['recall@5']} | {m['recall@10']} | "
                     f"{m['mrr@10']} | {m['story_recall@5']} | {m.get('gold_in_pool', '')} |")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
def hardware() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["peak_vram_gb"] = (round(torch.cuda.max_memory_allocated() / 1e9, 2)
                                if torch.cuda.is_available() else None)
        import sentence_transformers
        import transformers
        info["transformers"], info["sentence_transformers"] = transformers.__version__, sentence_transformers.__version__
    except ImportError:
        pass
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", nargs="+", default=DEFAULT_QUESTIONS)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--out", default="artifacts/eval/hard_set/retrieval_scores.jsonl")
    ap.add_argument("--reranker", default=BASELINE_RERANKER,
                    help="default: bge-reranker-base, the one every recorded hard-set number was made with "
                         "(NOT the chatbot's current default since 2026-12-01)")
    ap.add_argument("--embedder", default=None, help="override the query encoder, e.g. llamacpp:<url> (CPU check)")
    ap.add_argument("--candidates", type=int, default=30, help="per method; 30 is the deployed setting")
    ap.add_argument("--limit", type=int, default=0, help="first N questions of each file (smoke test)")
    ap.add_argument("--keyword-only", action="store_true", help="no models: BM25 only")
    ap.add_argument("--keyword-reference", default="artifacts/eval/questions_llm_clean_report.json",
                    help="the earlier run's per-question keyword ranks, for the integrity check")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_start = time.perf_counter()

    qs = load_questions(args.questions, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["qid"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [q for q in qs if q["qid"] not in done]
    print(f"{len(qs)} questions: {len(done & {q['qid'] for q in qs})} already scored, {len(todo)} to run", flush=True)

    ix = SearchIndex(args.index, embedder=args.embedder)
    reranker = None
    if not args.keyword_only:
        from rerank import Reranker
        reranker = Reranker(args.reranker)
    print(f"index {args.index}: embedder {args.embedder or ix.meta.get('embedder')}, reranker "
          f"{'none' if reranker is None else args.reranker}", flush=True)

    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for n, q in enumerate(todo, 1):
            rec = retrieve(ix, reranker, q, args.candidates)
            rec["warm"] = n > 2  # the first questions pay for loading the models
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  [{n}/{len(todo)}] {q['qid']}  " + "  ".join(f"{k} {v:.0f} ms" for k, v in rec["ms"].items()),
                      flush=True)

    wanted = {q["qid"] for q in qs}
    records = [r for r in read_jsonl(out) if r["qid"] in wanted]
    spans = er.chunk_spans(ix)
    summary = summarize(records, spans)
    fp = false_premise_summary(records, spans)
    check = integrity(records, spans, Path(args.keyword_reference))
    info = {"args": vars(args), "n_questions": len(records), "wall_s_this_run": round(time.perf_counter() - t_start, 1),
            "embedder": args.embedder or ix.meta.get("embedder"), "reranker": None if reranker is None else args.reranker,
            "hardware": hardware(), "latency": latencies(records), "summary": summary,
            "false_premise": fp, "integrity": check}
    info_path = out.with_name(out.stem + "_info.json")
    info_path.write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")

    print("\n" + markdown_tables(summary))
    if fp:
        print("\nfalse-premise questions:", json.dumps(fp))
    print("\nintegrity:", json.dumps({k: v for k, v in check.items() if k != "keyword_rank_mismatches"}))
    if check.get("keyword_rank_mismatches"):
        print("  keyword rank differs from the earlier run:", check["keyword_rank_mismatches"][:10])
    print("latency (warm questions):", json.dumps(info["latency"]))
    print(f"hardware: {json.dumps(info['hardware'])}")
    print(f"\nscores: {out}\ninfo:   {info_path}")


if __name__ == "__main__":
    main()
