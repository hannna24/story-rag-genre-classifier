"""Task 3, step 5a — move the embedder and the reranker out of torch, into llama.cpp (memory fix).

Why: the step-4 baseline did not fit on the 16 GB laptop. The chatbot process held 4.9 GB
private memory, mostly Qwen3-Embedding-0.6B and bge-reranker-base in fp32 torch, next to the
LLM server; Windows evicted the LLM's weights and prefill fell from ~40 to ~10 tok/s
(task3/artifacts/chatbot/results_baseline_memstarved_7.jsonl). The fix is to serve both small
models the same way as the LLM — 8-bit GGUF in llama-server — so the app process needs no torch:
  * embedder: the official Qwen/Qwen3-Embedding-0.6B-GGUF, Q8_0 (639 MB), --embedding --pooling last
  * reranker: BAAI/bge-reranker-base converted with llama.cpp convert_hf_to_gguf.py to Q8_0
    (297 MB), --reranking (classification head kept; raw logit as score)

They are the SAME models at 8 bits, but the stored document vectors were made by the fp16/fp32
embedder, so the swap has to be shown harmless before it is used:
  1. query vectors: cosine(llama.cpp Q8_0, torch fp32) for the 170 retrieval questions
  2. reranker: Spearman correlation of the two backends' scores on the same candidate pools
  3. retrieval quality: recall@1/5/10, MRR@10 on the 170 questions (eval_retrieval.run, unchanged)
     for dense-only and for the deployed hybrid → rerank, both backends
  4. cost: latency per query (embedding; whole rerank call), RAM of each server and of the app
     process before vs after loading the torch models

Order: the llama.cpp path runs first in a torch-free process (so its app RAM is real), then the
torch models are loaded into the same process for the comparison.

Usage: python task3/src/5_check_retrieval_backends.py [--n 170]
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

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("task1/src/retrieval", "task1/src/eval"):
    sys.path.insert(0, str(ROOT / p))

_spec = importlib.util.spec_from_file_location("smoke", HERE / "1_cpu_smoke_test.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)


def mem_gb(pid: int | None = None) -> dict:
    mi = psutil.Process(pid).memory_info() if pid else psutil.Process().memory_info()
    return {"rss_gb": round(mi.rss / 2**30, 2), "private_gb": round(getattr(mi, "private", mi.vms) / 2**30, 2),
            "peak_gb": round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)}


def start(bin_dir: Path, args: list[str], log: Path) -> subprocess.Popen:
    cmd = [str(bin_dir / f"llama-server{smoke.EXE}"), *args]
    print("$", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)


def stop(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, default=Path("task3/runtime/llama-b12845"))
    ap.add_argument("--embed-gguf", type=Path, default=Path("task3/models/qwen3-embedding-0.6b/Qwen3-Embedding-0.6B-Q8_0.gguf"))
    ap.add_argument("--rerank-gguf", type=Path, default=Path("task3/models/bge-reranker-base/bge-reranker-base-Q8_0.gguf"))
    ap.add_argument("--threads", type=int, default=4, help="per small server (4 physical cores)")
    ap.add_argument("--index", default="task1/artifacts/index_shift")
    ap.add_argument("--questions", type=Path, default=Path("task1/artifacts/eval/questions_llm_clean.jsonl"))
    ap.add_argument("--n", type=int, default=0, help="first N questions only (0 = all 170)")
    ap.add_argument("--n-score-check", type=int, default=30, help="questions for the score-correlation check")
    ap.add_argument("--out", type=Path, default=Path("task3/artifacts/retrieval_backends"))
    ap.add_argument("--report", type=Path, default=Path("task3/docs/step5a_retrieval_backends.md"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import eval_retrieval as er
    from search import SearchIndex
    from scipy.stats import spearmanr

    qs = [json.loads(l) for l in args.questions.open(encoding="utf-8")]
    if args.n:
        qs = qs[:args.n]
    t0 = time.perf_counter()
    res: dict = {"hardware": smoke.hardware_info(), "n_questions": len(qs), "threads": args.threads,
                 "torch_imported_before_llama_path": "torch" in sys.modules}
    res["app_mem_start"] = mem_gb()

    e_url, r_url = "http://127.0.0.1:8094", "http://127.0.0.1:8095"
    emb = start(args.bin, ["-m", str(args.embed_gguf), "--embedding", "--pooling", "last", "-t", str(args.threads),
                           "-c", "2048", "-b", "2048", "-ub", "2048", "--port", "8094"], args.out / "embed_server.log")
    rr = start(args.bin, ["-m", str(args.rerank_gguf), "--reranking", "-t", str(args.threads),
                          "-c", "8192", "-np", "16", "-b", "8192", "-ub", "512", "--port", "8095"],
               args.out / "rerank_server.log")
    try:
        res["embed_server_load_s"] = round(smoke.wait_ready(e_url, emb, timeout=600), 1)
        res["rerank_server_load_s"] = round(smoke.wait_ready(r_url, rr, timeout=600), 1)

        # ---------------- llama.cpp path (torch-free process) ----------------
        er.RERANKERS["rerank-llamacpp"] = f"llamacpp:{r_url}"
        ix_l = SearchIndex(args.index, embedder=f"llamacpp:{e_url}")
        ix_l.embed_query("warm-up")
        ix_l.rerank("warm-up question", 5, reranker=f"llamacpp:{r_url}")
        t = time.perf_counter()
        v_l = np.stack([ix_l.embed_query(q["question"]) for q in qs])
        res["llama_embed_ms_per_query"] = round((time.perf_counter() - t) * 1000 / len(qs), 1)
        res["llama_dense"] = {k: v for k, v in er.run(ix_l, qs, "dense", 10).items() if k != "per_question"}
        r = er.run(ix_l, qs, "rerank-llamacpp", 10)
        res["llama_rerank"] = {k: v for k, v in r.items() if k != "per_question"}
        per_l = r["per_question"]
        res["app_mem_llama_path"] = mem_gb()
        res["torch_imported_after_llama_path"] = "torch" in sys.modules
        res["embed_server_mem"] = mem_gb(emb.pid)
        res["rerank_server_mem"] = mem_gb(rr.pid)
        print(json.dumps({k: res[k] for k in ("llama_dense", "llama_rerank", "app_mem_llama_path",
                                              "embed_server_mem", "rerank_server_mem")}, indent=1), flush=True)

        # ---------------- torch fp32 path (the step-4 baseline) ----------------
        ix_t = SearchIndex(args.index)
        before = mem_gb()
        ix_t.embed_query("warm-up")
        ix_t.rerank("warm-up question", 5, reranker=er.RERANKERS["rerank-bge"])
        t = time.perf_counter()
        v_t = np.stack([ix_t.embed_query(q["question"]) for q in qs])
        res["torch_embed_ms_per_query"] = round((time.perf_counter() - t) * 1000 / len(qs), 1)
        res["torch_dense"] = {k: v for k, v in er.run(ix_t, qs, "dense", 10).items() if k != "per_question"}
        r = er.run(ix_t, qs, "rerank-bge", 10)
        res["torch_rerank"] = {k: v for k, v in r.items() if k != "per_question"}
        per_t = r["per_question"]
        after = mem_gb()
        res["app_mem_torch_models_added_gb"] = round(after["private_gb"] - before["private_gb"], 2)
        res["app_mem_after_torch"] = after

        # ---------------- agreement ----------------
        cos = (v_l * v_t).sum(1)
        res["query_cosine"] = {"min": round(float(cos.min()), 4), "median": round(float(np.median(cos)), 4),
                               "mean": round(float(cos.mean()), 4)}
        rhos, top1 = [], 0
        for q in qs[:args.n_score_check]:
            pool = ix_t.hybrid(q["question"], k=60, candidates=30)
            texts = [ix_t.chunk(h["chunk_id"])["embed_text"] for h in pool]
            s_t = ix_t._reranker.score(q["question"], texts)
            s_l = ix_l._reranker.score(q["question"], texts)
            rhos.append(spearmanr(s_t, s_l).statistic)
            top1 += int(np.argmax(s_t) == np.argmax(s_l))
        res["rerank_score_spearman"] = {"n_queries": len(rhos), "min": round(float(min(rhos)), 4),
                                        "median": round(float(statistics.median(rhos)), 4)}
        res["rerank_same_top1"] = f"{top1}/{len(rhos)}"
        same_rank = sum(a["chunk_rank"] == b["chunk_rank"] for a, b in zip(per_l, per_t))
        res["rerank_same_gold_rank"] = f"{same_rank}/{len(qs)}"
    finally:
        stop(emb)
        stop(rr)
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    (args.out / "check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_report(args.report, res)
    print(f"wrote {args.out / 'check.json'} and {args.report}")


def write_report(path: Path, r: dict) -> None:
    def row(name, m):
        return (f"| {name} | {m['recall@1']:.3f} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr@10']:.3f} | "
                f"{m['latency_ms_median']:.0f} | {m['latency_ms_p95']:.0f} |")
    L = ["# Task 3 · step 5a — embedder and reranker moved to llama.cpp (memory fix)", "",
         f"- {r['hardware']['cpu']}, {r['hardware']['ram_gb']} GB RAM; small servers {r['threads']} threads each; "
         f"{r['n_questions']} retrieval questions (questions_llm_clean); wall time {r['wall_s']:.0f} s",
         "- torch path = sentence-transformers fp32 on CPU (the step-4 baseline); llama.cpp path = Q8_0 GGUF "
         "in llama-server", "",
         "## Same answers?", "",
         f"- Query vectors, cosine(llama.cpp Q8_0, torch fp32): median **{r['query_cosine']['median']}**, "
         f"min {r['query_cosine']['min']} ({r['n_questions']} questions)",
         f"- Reranker scores on identical candidate pools: Spearman median **{r['rerank_score_spearman']['median']}**, "
         f"min {r['rerank_score_spearman']['min']}; same top passage {r['rerank_same_top1']} queries",
         f"- Gold chunk at the same rank after hybrid → rerank: {r['rerank_same_gold_rank']} questions", "",
         "## Retrieval quality and latency (ms per question)", "",
         "| backend · mode | recall@1 | recall@5 | recall@10 | MRR@10 | median ms | p95 ms |",
         "|---|---|---|---|---|---|---|",
         row("torch fp32 · dense", r["torch_dense"]), row("llama.cpp Q8_0 · dense", r["llama_dense"]),
         row("torch fp32 · hybrid → rerank (deployed)", r["torch_rerank"]),
         row("llama.cpp Q8_0 · hybrid → rerank (deployed)", r["llama_rerank"]), "",
         f"Query embedding alone: torch {r['torch_embed_ms_per_query']} ms, llama.cpp {r['llama_embed_ms_per_query']} ms "
         "per query.", "",
         "## Memory", "",
         f"- App process with the llama.cpp path (no torch imported: {not r['torch_imported_after_llama_path']}): "
         f"private {r['app_mem_llama_path']['private_gb']} GB, working set {r['app_mem_llama_path']['rss_gb']} GB",
         f"- Embedder server: private {r['embed_server_mem']['private_gb']} GB, peak working set "
         f"{r['embed_server_mem']['peak_gb']} GB; reranker server: private {r['rerank_server_mem']['private_gb']} GB, "
         f"peak working set {r['rerank_server_mem']['peak_gb']} GB",
         f"- Loading the torch fp32 embedder + reranker into the app process adds "
         f"**{r['app_mem_torch_models_added_gb']} GB** private memory (process then "
         f"{r['app_mem_after_torch']['private_gb']} GB private)", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
