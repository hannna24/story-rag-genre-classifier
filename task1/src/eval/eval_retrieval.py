#!/usr/bin/env python3
"""
eval_retrieval.py — Task 1 / step 6b: measure retrieval, don't argue about it
=============================================================================

Scores one question set against any number of indexes and retrieval modes, and
writes a markdown report. This is what decides the open questions: shift chunks
vs greedy, which embedding model, and whether combining keyword and vector search
actually beats either alone.

What counts as a hit
--------------------
A retrieved chunk is correct when it is from the right story **and its paragraph
range covers the question's gold paragraph**. Chunk ids are not comparable across
chunk sets — the same story is cut in different places — but paragraph numbers
are, so one question set scores every configuration fairly.

Reported per configuration: recall@1 / @5 / @10, MRR@10, story-level recall@5
(did the right story come back at all, even if the wrong part of it), median
latency, and a breakdown by question type and story type.

Usage
-----
    python src/eval/eval_retrieval.py --questions artifacts/eval/questions_rules.jsonl \
        --index shift=artifacts/index --modes keyword,dense,hybrid

    # the comparison that decides the chunk set:
    python src/eval/eval_retrieval.py --questions artifacts/eval/questions_llm.jsonl \
        --index shift=artifacts/index_shift --index greedy=artifacts/index_greedy
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "retrieval"))
from search import SearchIndex  # noqa: E402

CUTOFFS = (1, 5, 10)


def chunk_spans(ix: SearchIndex) -> dict[str, tuple[int, int, int]]:
    """chunk_id -> (story_id, para_start, para_end), read once."""
    return {r["chunk_id"]: (r["story_id"], r["para_start"], r["para_end"])
            for r in ix.db.execute(
                "SELECT chunk_id, story_id, para_start, para_end FROM chunks WHERE is_appendix = 0")}


def first_correct_rank(hits: list[dict], spans: dict, story_id: int, para: int) -> tuple[int | None, int | None]:
    """(rank of the first chunk covering the gold paragraph, rank of the first chunk
    from the right story) — both 1-based, None if not in the list."""
    chunk_rank = story_rank = None
    for i, h in enumerate(hits, 1):
        sp = spans.get(h["chunk_id"])
        if sp is None:
            continue
        sid, a, b = sp
        if sid != story_id:
            continue
        if story_rank is None:
            story_rank = i
        if a <= para <= b and chunk_rank is None:
            chunk_rank = i
        if chunk_rank:
            break
    return chunk_rank, story_rank


RERANKERS = {  # mode name -> reranker spec (see src/retrieval/rerank.py)
    "rerank": "qwen3:Qwen/Qwen3-Reranker-0.6B",
    "rerank-bge": "cross-encoder:BAAI/bge-reranker-base",
}


def run(ix: SearchIndex, questions: list[dict], mode: str, k: int) -> dict:
    spans = chunk_spans(ix)
    if mode in RERANKERS:
        # hybrid's union of top-30 keyword + top-30 dense, re-scored by a cross-encoder.
        # Loading the model happens on the first question; the median latency ignores it.
        spec = RERANKERS[mode]
        search = lambda query, k: ix.rerank(query, k, reranker=spec)  # noqa: E731
    elif mode.startswith("hybrid") and mode[6:].isdigit():
        # "hybrid50": fuse the top 50 of each method instead of the default 30. Dense finds
        # the gold chunk in its top 50 for ~95% of questions but ranks it low, so a wider
        # pool lets RRF see more of it — this mode measures whether that alone helps.
        n = int(mode[6:])
        search = lambda query, k: ix.hybrid(query, k, candidates=n)  # noqa: E731
    else:
        search = {"keyword": ix.keyword, "dense": ix.dense, "hybrid": ix.hybrid}[mode]
    per_q, latency = [], []
    for q in questions:
        t = time.perf_counter()
        hits = search(q["question"], k)
        latency.append((time.perf_counter() - t) * 1000)
        cr, sr = first_correct_rank(hits, spans, q["story_id"], q["gold_paragraph"])
        per_q.append({"qid": q["qid"], "question_type": q["question_type"],
                      "story_type": q["story_type"], "chunk_rank": cr, "story_rank": sr,
                      "top_hit": hits[0]["chunk_id"] if hits else None})
    return {"per_question": per_q, "latency_ms_median": round(statistics.median(latency), 2),
            "latency_ms_p95": round(sorted(latency)[int(len(latency) * 0.95) - 1], 2), **metrics(per_q)}


def metrics(per_q: list[dict]) -> dict:
    n = len(per_q)
    if not n:
        return {}
    out = {f"recall@{c}": round(sum(1 for r in per_q if r["chunk_rank"] and r["chunk_rank"] <= c) / n, 3)
           for c in CUTOFFS}
    out["story_recall@5"] = round(sum(1 for r in per_q if r["story_rank"] and r["story_rank"] <= 5) / n, 3)
    out["mrr@10"] = round(sum(1 / r["chunk_rank"] for r in per_q
                              if r["chunk_rank"] and r["chunk_rank"] <= 10) / n, 3)
    out["n"] = n
    return out


def breakdown(per_q: list[dict], field: str) -> dict:
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in per_q:
        groups[r[field]].append(r)
    return {g: metrics(v) for g, v in sorted(groups.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default="artifacts/eval/questions_rules.jsonl")
    ap.add_argument("--index", action="append", default=[], help="LABEL=path (repeatable)")
    ap.add_argument("--modes", default="keyword,dense,hybrid",
                    help="comma list of keyword, dense, hybrid, hybridN (N = candidates per method; "
                         "hybrid = 30), rerank (Qwen3-Reranker-0.6B), rerank-bge (bge-reranker-base)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default=None, help="default: artifacts/eval/<questions stem>_report.md")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not args.index:
        args.index = ["index=artifacts/index"]
    qs = [json.loads(l) for l in open(args.questions, encoding="utf-8")]
    modes = args.modes.split(",")
    out_path = Path(args.out or f"artifacts/eval/{Path(args.questions).stem}_report.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    source = collections.Counter(q["source"] for q in qs).most_common(1)[0][0]
    for spec in args.index:
        label, _, path = spec.partition("=")
        if not (Path(path) / "index_meta.json").exists():
            sys.exit(f"no index at {path!r} — run src/indexing/6_build_indexes.py with --out {path} first "
                     "(or check the LABEL=path spelling)")
        ix = SearchIndex(path)
        for mode in modes:
            name = f"{label}/{mode}"
            try:
                results[name] = run(ix, qs, mode, args.k) | {
                    "index": path, "embedder": ix.meta.get("embedder"), "dim": ix.meta.get("dim")}
                print(f"{name:<24} recall@5 {results[name]['recall@5']:.3f}  "
                      f"mrr {results[name]['mrr@10']:.3f}  {results[name]['latency_ms_median']} ms")
            except (RuntimeError, ImportError) as e:
                print(f"{name:<24} skipped: {e}")

    rows = [{"configuration": k, "embedder": (v["embedder"] or "—").split(":")[-1],
             **{f"recall@{c}": v[f"recall@{c}"] for c in CUTOFFS},
             "MRR@10": v["mrr@10"], "story recall@5": v["story_recall@5"],
             "median ms": v["latency_ms_median"]} for k, v in results.items()]
    rows.sort(key=lambda r: -r["recall@5"])
    cols = list(rows[0]) if rows else []
    md = [f"# Retrieval evaluation — `{Path(args.questions).name}`\n",
          f"{len(qs)} questions, source `{source}`, k={args.k}. A hit counts when the chunk is from the "
          "right story and its paragraph range covers the question's gold paragraph, so chunk sets that "
          "cut the stories differently are scored on equal terms.\n"]
    if source == "rules":
        md.append("> **These questions are built from the paragraph's own words, so they reward lexical "
                  "overlap and flatter keyword search. Treat this as a smoke test; the LLM-written set "
                  "is the headline number.**\n")
    md.append("| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|")
    for r in rows:
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    best = rows[0]["configuration"] if rows else None
    if best:
        md.append(f"\n## Breakdown — best configuration (`{best}`)\n")
        for field, title in (("question_type", "By question type"), ("story_type", "By story type")):
            b = breakdown(results[best]["per_question"], field)
            md.append(f"\n**{title}**\n")
            md.append("| group | n | recall@1 | recall@5 | MRR@10 |\n|---|---|---|---|---|")
            for g, m in b.items():
                md.append(f"| {g} | {m['n']} | {m['recall@1']} | {m['recall@5']} | {m['mrr@10']} |")
        misses = [r for r in results[best]["per_question"] if not r["chunk_rank"]]
        md.append(f"\n**Missed entirely at k={args.k}: {len(misses)} of {len(qs)}**\n")
        by_q = {q["qid"]: q for q in qs}
        for r in misses[:8]:
            q = by_q[r["qid"]]
            md.append(f"- `{q['qid']}` [{q['question_type']}] {q['question'][:100]} "
                      f"→ story {q['story_id']} para {q['gold_paragraph']}"
                      + (f"; right story at rank {r['story_rank']}" if r["story_rank"] else "; story not found"))
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    out_path.with_suffix(".json").write_text(json.dumps(results, indent=2), encoding="utf-8", newline="\n")
    print(f"\nreport: {out_path}")


if __name__ == "__main__":
    main()
