"""Task 3, step 5b — how many candidates must the reranker read? (latency vs recall)

Measured in step 5a: on this CPU bge-reranker-base costs ~1 s per ~300-token passage, with
torch fp32 or llama.cpp Q8_0, and server batching does not change it (60 / 20 / 10 passages:
61–77 / 23 / 10–14 s). The deployed setting reranks the union of hybrid's top 30 keyword and
top 30 dense chunks (up to 60 passages) → ~60–80 s per detail question. The only real lever
is the number of passages read.

Knob tested — rerank depth N: hybrid search (BM25 + dense, RRF over 30 + 30, unchanged)
produces its ranked list; the reranker re-scores only its top N, which are re-ordered by the
reranker score; positions after N keep the hybrid order. N = 0 is hybrid alone (no reranker).

Method: the top 30 of the hybrid list are scored ONCE per question (llama.cpp Q8_0 reranker;
step 5a: Spearman 0.999 vs torch) and saved; every N ≤ 30 is then evaluated offline from the
saved scores, so the sweep costs one scoring pass. Latency per N is measured from the same
requests (seconds per passage × N; the per-request times are saved).
Quality: recall@1/5/10 and MRR@10 on the 170 retrieval questions, gold = the chunk covering
the gold paragraph (eval_retrieval.first_correct_rank, unchanged). Reference: the GPU eval's
hybrid → rerank over up to 60 passages, recall@5 0.953 (docs/task1_retrieval_eval.md).

Usage: python task3/src/5b_rerank_depth.py            (resumable: scores.jsonl is appended)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("task1/src/retrieval", "task1/src/eval"):
    sys.path.insert(0, str(ROOT / p))

_spec = importlib.util.spec_from_file_location("smoke", HERE / "1_cpu_smoke_test.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)

DEPTHS = [0, 5, 10, 15, 20, 30]


def start(bin_dir: Path, args: list[str], log: Path) -> subprocess.Popen:
    cmd = [str(bin_dir / f"llama-server{smoke.EXE}"), *args]
    print("$", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)


def rerank_order(hits: list[dict], scores: list[float], n: int) -> list[dict]:
    """Top n of the hybrid list re-ordered by reranker score; the rest keep hybrid order."""
    if n <= 0:
        return hits
    head = sorted(range(min(n, len(hits))), key=lambda i: -scores[i])
    return [hits[i] for i in head] + hits[n:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, default=Path("task3/runtime/llama-b12845"))
    ap.add_argument("--embed-gguf", type=Path, default=Path("task3/models/qwen3-embedding-0.6b/Qwen3-Embedding-0.6B-Q8_0.gguf"))
    ap.add_argument("--rerank-gguf", type=Path, default=Path("task3/models/bge-reranker-base/bge-reranker-base-Q8_0.gguf"))
    ap.add_argument("--rerank-threads", type=int, default=8, help="the LLM is idle while reranking")
    ap.add_argument("--index", default="task1/artifacts/index_shift")
    ap.add_argument("--questions", type=Path, default=Path("task1/artifacts/eval/questions_llm_clean.jsonl"))
    ap.add_argument("--max-depth", type=int, default=30)
    ap.add_argument("--n", type=int, default=0, help="first N questions only (0 = all 170); user chose 85 "
                    "to halve the run — N settings are compared on the same questions (paired)")
    ap.add_argument("--out", type=Path, default=Path("task3/artifacts/rerank_depth"))
    ap.add_argument("--report", type=Path, default=Path("task3/docs/step5b_rerank_depth.md"))
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.out.mkdir(parents=True, exist_ok=True)

    import eval_retrieval as er
    from rerank import Reranker
    from search import SearchIndex

    qs = [json.loads(l) for l in args.questions.open(encoding="utf-8")]
    if args.n:
        qs = qs[:args.n]
    score_file = args.out / "scores.jsonl"
    done = {json.loads(l)["qid"]: json.loads(l) for l in score_file.open(encoding="utf-8")} \
        if score_file.exists() else {}
    print(f"{len(qs)} questions, {len(done)} already scored", flush=True)

    t0 = time.perf_counter()
    if len(done) < len(qs):
        e_url, r_url = "http://127.0.0.1:8094", "http://127.0.0.1:8095"
        emb = start(args.bin, ["-m", str(args.embed_gguf), "--embedding", "--pooling", "last", "-t", "4",
                               "-c", "2048", "-b", "2048", "-ub", "2048", "--port", "8094"], args.out / "embed_server.log")
        rr = start(args.bin, ["-m", str(args.rerank_gguf), "--reranking", "-t", str(args.rerank_threads),
                              "-c", "8192", "-np", "16", "-b", "512", "-ub", "512", "--port", "8095"],
                   args.out / "rerank_server.log")
        try:
            smoke.wait_ready(e_url, emb, timeout=600)
            smoke.wait_ready(r_url, rr, timeout=600)
            ix = SearchIndex(args.index, embedder=f"llamacpp:{e_url}")
            reranker = Reranker(f"llamacpp:{r_url}")
            with score_file.open("a", encoding="utf-8") as f:
                for i, q in enumerate(qs, 1):
                    if q["qid"] in done:
                        continue
                    t = time.perf_counter()
                    hits = ix.hybrid(q["question"], k=args.max_depth, candidates=30)
                    t_h = time.perf_counter() - t
                    texts = [ix.chunk(h["chunk_id"])["embed_text"] for h in hits]
                    t = time.perf_counter()
                    scores = reranker.score(q["question"], texts)
                    t_r = time.perf_counter() - t
                    row = {"qid": q["qid"], "chunk_ids": [h["chunk_id"] for h in hits], "scores": scores,
                           "hybrid_s": round(t_h, 3), "rerank_s": round(t_r, 2), "n_docs": len(texts)}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    done[q["qid"]] = row
                    print(f"[{i}/{len(qs)}] {q['qid']} hybrid {t_h:.1f} s, rerank {len(texts)} docs {t_r:.1f} s",
                          flush=True)
        finally:
            for p in (emb, rr):
                p.terminate()
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()

    # ---------------- offline sweep over N ----------------
    ix = SearchIndex(args.index, load_vectors=False)
    spans = er.chunk_spans(ix)
    rows = [done[q["qid"]] for q in qs if q["qid"] in done]
    per_doc = statistics.median(r["rerank_s"] / r["n_docs"] for r in rows if r["n_docs"])
    hybrid_s = statistics.median(r["hybrid_s"] for r in rows)
    res = {"n_questions": len(rows), "per_doc_s_median": round(per_doc, 3), "hybrid_s_median": round(hybrid_s, 2),
           "wall_s": round(time.perf_counter() - t0, 1), "depths": {}}
    for n in DEPTHS:
        per_q = []
        for q in qs:
            r = done.get(q["qid"])
            if not r:
                continue
            hits = rerank_order([{"chunk_id": c} for c in r["chunk_ids"]], r["scores"], n)[:10]
            cr, sr = er.first_correct_rank(hits, spans, q["story_id"], q["gold_paragraph"])
            per_q.append({"chunk_rank": cr, "story_rank": sr})
        res["depths"][n] = {**er.metrics(per_q), "est_rerank_s": round(per_doc * n, 1)}
    (args.out / "sweep.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    L = ["# Task 3 · step 5b — rerank depth: latency vs recall", "",
         f"- {res['n_questions']} retrieval questions; hybrid = BM25 + dense (Qwen3-Embedding Q8_0, llama.cpp), "
         "RRF over 30 + 30; reranker = bge-reranker-base Q8_0 (llama.cpp, "
         f"{args.rerank_threads} threads) on the top N of the hybrid list",
         f"- Measured: reranking costs **{per_doc:.2f} s per passage** (median); hybrid search itself "
         f"{hybrid_s:.2f} s (median, incl. query embedding)",
         "- GPU reference (docs/task1_retrieval_eval.md): hybrid → rerank over up to 60 passages, recall@5 0.953", "",
         "| rerank depth N | recall@1 | recall@5 | recall@10 | MRR@10 | est. rerank s / question |",
         "|---|---|---|---|---|---|"]
    for n, m in res["depths"].items():
        L.append(f"| {n if n else '0 (hybrid only)'} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | "
                 f"{m['recall@10']:.3f} | {m['mrr@10']:.3f} | {m['est_rerank_s']} |")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
