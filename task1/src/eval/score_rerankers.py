#!/usr/bin/env python3
"""
score_rerankers.py — Task 1 experiment: do stronger rerankers order the saved candidates better?
================================================================================================

The design and the adoption rule are in docs/task1_reranker_test.md and were fixed before this ran.

For every question it takes the candidate passages bge-reranker-base reads today (the pool of up to 60 chunks, saved in
`story_level_scores.jsonl`) plus the chunks of the top-3 stories that run found (an exploratory, higher ceiling), and scores
them with each reranker in turn, using the repository's own `Reranker` class and its instruction, with no tuning. Every score is
saved, one file per reranker, so the analysis (analyze_rerankers.py) needs no GPU. bge-reranker-base's own scores for the same
candidates are already in the pools file.

Usage
-----
    python src/eval/score_rerankers.py                       # all three rerankers, all 302 questions
    python src/eval/score_rerankers.py --limit 3 --tag _smoke
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
sys.path.insert(0, str(HERE))
from search import SearchIndex  # noqa: E402
import analyze_hard_set as ah  # noqa: E402
import analyze_rerankers as ar  # noqa: E402
import score_retrieval as sr  # noqa: E402

DEFAULT_RERANKERS = ["qwen3:Qwen/Qwen3-Reranker-0.6B", "cross-encoder:BAAI/bge-reranker-v2-m3",
                     "cross-encoder:Alibaba-NLP/gte-reranker-modernbert-base"]


def short_name(spec: str) -> str:
    return spec.split("/")[-1]  # "Qwen3-Reranker-0.6B"


def load_reranker(spec: str, probe_query: str, probe_docs: list[str]):
    """Load a reranker in fp16 on a GPU; if its scores come out NaN (an fp16 overflow), reload it in fp32."""
    from rerank import Reranker

    rr = Reranker(spec)
    scores = rr.score(probe_query, probe_docs[:4])
    if any(math.isnan(s) for s in scores):
        print(f"  {spec}: NaN scores in fp16, reloading in fp32", flush=True)
        del rr
        gc.collect()
        rr = Reranker(spec, fp16=False)
    return rr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", default="artifacts/eval/hard_set/story_level_scores.jsonl")
    ap.add_argument("--questions", nargs="+", default=sr.DEFAULT_QUESTIONS)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--rerankers", nargs="+", default=DEFAULT_RERANKERS)
    ap.add_argument("--out-dir", default="artifacts/eval/hard_set")
    ap.add_argument("--limit", type=int, default=0, help="first N questions of each file (smoke test)")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _smoke")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pools = {r["qid"]: r for r in sr.read_jsonl(args.pools)}
    questions = [q for q in sr.load_questions(args.questions, args.limit) if q["qid"] in pools]
    ix = SearchIndex(args.index, load_vectors=False)
    text: dict[str, str] = {}

    def doc(cid: str) -> str:
        if cid not in text:
            text[cid] = ix.chunk(cid)["embed_text"]  # the reranker reads title + genre + body, as today
        return text[cid]

    try:
        import torch
    except ImportError:
        torch = None
    info: dict = {"args": vars(args), "rerankers": {}}
    names = []
    for spec in args.rerankers:
        name = short_name(spec)
        names.append(name)
        out = out_dir / f"reranker_scores_{name}{args.tag}.jsonl"
        done = {r["qid"] for r in sr.read_jsonl(out)} if out.exists() else set()
        todo = [q for q in questions if q["qid"] not in done]
        print(f"{name}: {len(questions) - len(todo)} already scored, {len(todo)} to run", flush=True)
        if not todo:
            continue
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        first = todo[0]
        rr = load_reranker(spec, first["question"], [doc(c) for c in ar.candidates(pools[first["qid"]])[0]])
        info["rerankers"][name] = {"spec": spec, "load_s": round(time.perf_counter() - t, 1)}
        with open(out, "a", encoding="utf-8", newline="\n") as f:
            for n, q in enumerate(todo, 1):
                cands, n_pool = ar.candidates(pools[q["qid"]])
                docs = [doc(c) for c in cands]
                t = time.perf_counter()
                scores = rr.score(q["question"], docs)
                ms = (time.perf_counter() - t) * 1000
                f.write(json.dumps({"qid": q["qid"], "cands": cands, "n_pool": n_pool, "scores": [round(float(s), 5) for s in scores],
                                    "ms": round(ms, 1), "warm": n > 2}) + "\n")
                f.flush()
                if n % 25 == 0 or n == len(todo):
                    print(f"  [{n}/{len(todo)}] {q['qid']}  {len(cands)} passages in {ms:.0f} ms", flush=True)
        if torch is not None and torch.cuda.is_available():
            info["rerankers"][name]["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        del rr
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    info["wall_s_this_run"] = round(time.perf_counter() - t_start, 1)
    info["hardware"] = sr.hardware()
    (out_dir / f"reranker_run_info{args.tag}.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")

    records = [pools[q["qid"]] for q in questions]
    index = ah.Index(args.index)
    scored = ar.load_scores(out_dir, names, args.tag)
    scored = {n: {q: v for q, v in d.items() if q in {r["qid"] for r in records}} for n, d in scored.items()}
    if sr.paired_ids(records):
        res = ar.analyse(records, index, scored, info)
        print(ar.headline(res))
    else:
        print(ar.smoke_summary(records, index, scored))
    print(f"\nhardware: {json.dumps(info['hardware'])}\nscores: {out_dir}/reranker_scores_*{args.tag}.jsonl")


if __name__ == "__main__":
    main()
