"""Task 3, T3-7 — can the reranker be skipped when the hybrid search is already confident?

The reranker costs ~0.29 s per passage, so ~5.8 s per question at depth 20 (step 5b). Idea: when the
hybrid (BM25 + dense, RRF) result is clearly settled, keep its order and skip the reranker.

The signal must exist BEFORE reranking, so it comes from the hybrid stage only:
  * agree  — the top-1 chunk was found by BOTH keyword and dense search (how == "keyword+dense")
  * margin — RRF score of rank 1 minus rank 2
Offline, no timing involved (so it is valid on a busy laptop): the reranker scores for the top 30 were
saved in step 5b (scores.jsonl); here the hybrid scores are recomputed (a small embedding server, ~85
short queries) and every skip rule is evaluated against the same saved scores.

Quality: recall@5 / MRR@10 against the same gold paragraphs as step 5b. Cost: skip rate × 20 passages
× per-passage seconds from step 5b.

Usage: python task3/src/7_rerank_skip.py
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("task1/src/retrieval", "task1/src/eval"):
    sys.path.insert(0, str(ROOT / p))
_spec = importlib.util.spec_from_file_location("rd", HERE / "5b_rerank_depth.py")
rd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rd)
smoke = rd.smoke

OUT = ROOT / "task3/artifacts/rerank_skip"
DEPTH = 20


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import eval_retrieval as er
    from search import SearchIndex
    OUT.mkdir(parents=True, exist_ok=True)
    scored = {json.loads(l)["qid"]: json.loads(l)
              for l in (ROOT / "task3/artifacts/rerank_depth/scores.jsonl").open(encoding="utf-8")}
    sweep = json.loads((ROOT / "task3/artifacts/rerank_depth/sweep.json").read_text(encoding="utf-8"))
    per_doc = sweep["per_doc_s_median"]
    qs = [q for q in map(json.loads, (ROOT / "task1/artifacts/eval/questions_llm_clean.jsonl").open(encoding="utf-8"))
          if q["qid"] in scored]

    feat_file = OUT / "hybrid_features.jsonl"
    feats = {json.loads(l)["qid"]: json.loads(l) for l in feat_file.open(encoding="utf-8")} \
        if feat_file.exists() else {}
    if len(feats) < len(qs):
        url = "http://127.0.0.1:8094"
        emb = rd.start(ROOT / "task3/runtime/llama-b12845",
                       ["-m", str(ROOT / "task3/models/qwen3-embedding-0.6b/Qwen3-Embedding-0.6B-Q8_0.gguf"),
                        "--embedding", "--pooling", "last", "-t", "2", "-c", "2048", "-b", "2048", "-ub", "2048",
                        "--port", "8094"], OUT / "embed_server.log")
        try:
            smoke.wait_ready(url, emb, timeout=600)
            ix = SearchIndex(str(ROOT / "task1/artifacts/index_shift"), embedder=f"llamacpp:{url}")
            with feat_file.open("a", encoding="utf-8") as f:
                for q in qs:
                    if q["qid"] in feats:
                        continue
                    hits = ix.hybrid(q["question"], k=30, candidates=30)
                    row = {"qid": q["qid"], "chunk_ids": [h["chunk_id"] for h in hits],
                           "rrf": [h["score"] for h in hits], "how": [h["how"] for h in hits]}
                    f.write(json.dumps(row) + "\n")
                    feats[q["qid"]] = row
        finally:
            emb.terminate()
    same = sum(feats[q["qid"]]["chunk_ids"] == scored[q["qid"]]["chunk_ids"] for q in qs)
    print(f"hybrid order identical to step 5b for {same}/{len(qs)} questions")

    ix = SearchIndex(str(ROOT / "task1/artifacts/index_shift"), load_vectors=False)
    spans = er.chunk_spans(ix)

    def evaluate(skip) -> dict:
        per_q, n_skip = [], 0
        for q in qs:
            s, f = scored[q["qid"]], feats[q["qid"]]
            hits = [{"chunk_id": c} for c in s["chunk_ids"]]
            if skip(f):
                n_skip += 1
                order = hits
            else:
                order = rd.rerank_order(hits, s["scores"], DEPTH)
            cr, sr = er.first_correct_rank(order[:10], spans, q["story_id"], q["gold_paragraph"])
            per_q.append({"chunk_rank": cr, "story_rank": sr})
        m = er.metrics(per_q)
        rate = n_skip / len(qs)
        return {"skip_rate": rate, "recall@1": m["recall@1"], "recall@5": m["recall@5"], "mrr@10": m["mrr@10"],
                "saved_s": rate * DEPTH * per_doc}

    rules = [("never skip (current, depth 20)", lambda f: False)]
    rules.append(("always skip (hybrid only)", lambda f: True))
    rules.append(("agree: top-1 found by both searches", lambda f: f["how"][0] == "keyword+dense"))
    for m_ in (0.002, 0.004, 0.006, 0.008, 0.010):
        rules.append((f"margin >= {m_}", lambda f, m_=m_: f["rrf"][0] - f["rrf"][1] >= m_))
    for m_ in (0.004, 0.008):
        rules.append((f"agree AND margin >= {m_}",
                      lambda f, m_=m_: f["how"][0] == "keyword+dense" and f["rrf"][0] - f["rrf"][1] >= m_))
    rows = [(name, evaluate(fn)) for name, fn in rules]

    L = ["# Task 3 · T3-7 — skip the reranker when the hybrid search is confident (offline)", "",
         f"- {len(qs)} retrieval questions (same as step 5b); reranker scores saved in step 5b, hybrid features recomputed "
         f"(hybrid order identical for {same}/{len(qs)}).",
         f"- Reranking depth {DEPTH} costs {per_doc:.2f} s/passage = {per_doc * DEPTH:.1f} s per question (step 5b).",
         "- Rule fires → keep hybrid order, no reranker. Otherwise rerank the top 20 as now.", "",
         "| rule | skip rate | recall@1 | recall@5 | MRR@10 | est. seconds saved per question |", "|---|---|---|---|---|---|"]
    for name, r in rows:
        L.append(f"| {name} | {r['skip_rate']:.0%} | {r['recall@1']:.3f} | {r['recall@5']:.3f} | "
                 f"{r['mrr@10']:.3f} | {r['saved_s']:.1f} |")
    (ROOT / "task3/docs/step7_rerank_skip.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
