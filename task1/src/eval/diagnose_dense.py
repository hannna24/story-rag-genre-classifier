#!/usr/bin/env python3
"""
diagnose_dense.py — why is dense retrieval losing to BM25 on this corpus?
=========================================================================

Dense search scores below keyword search here, in both the lexical and the
paraphrased question splits. Either the corpus is genuinely hard for embeddings
(999 stories in near-identical generated prose, so every chunk looks alike), or
we are using the model wrong. These four checks separate the two, and all of
them are cheap: no re-embedding of the corpus.

1. SPREAD      How similar is any chunk to any other? If random chunk pairs
               already sit at a high cosine, the model has little room left to
               tell the right chunk from the rest, and a low dense score is the
               corpus, not a bug.
2. RANK CURVE  recall@1/5/10/20/50/100 for dense. If the gold chunk is usually
               at rank 10-30, dense is "close" and a reranker would fix it. If
               it is outside the top 100, dense never saw it at all.
3. PREFIX      Qwen3-Embedding expects an instruction on queries. We invented
               the wording. This re-scores with it removed — 170 short queries,
               seconds — and says whether our wording is helping or hurting.
4. HEADER      Every chunk was embedded with a "Title / Genre / Section" header.
               That header is the same shape for all 7,037 chunks, so it may be
               crowding out the body. This compares each stored chunk vector with
               fresh header-only and body-only vectors for a sample.

Scoring matches eval_retrieval.py: alternative-ending appendix chunks are left
out, and a hit is a chunk of the right story whose paragraph range covers the
gold paragraph. Caveat: the corpus vectors were built in fp16 on a T4, queries
here are encoded in whatever precision the local encoder loads (fp32 on CPU);
the difference is far below the effects this script looks for.

Usage
-----
    python src/eval/diagnose_dense.py --index artifacts/index_shift \\
        --questions artifacts/eval/questions_llm_clean.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "retrieval"))
from search import SearchIndex  # noqa: E402

CUTOFFS = (1, 5, 10, 20, 50, 100)


def gold_ranks(M: np.ndarray, chunk_ids: list[str], spans: dict, qs: list[dict],
               Q: np.ndarray, depth: int) -> list[int | None]:
    """Rank (1-based) of the first chunk covering each question's gold paragraph,
    or None if it is not in the top `depth`. Appendix chunks (not in `spans`) are
    masked out, as in eval_retrieval.py."""
    valid = np.array([cid in spans for cid in chunk_ids])
    S = Q @ M.T
    S[:, ~valid] = -np.inf
    out: list[int | None] = []
    for q, row in zip(qs, S):
        order = np.argsort(-row)[:depth]
        rank = None
        for r, i in enumerate(order, 1):
            sid, a, b = spans[chunk_ids[int(i)]]
            if sid == q["story_id"] and a <= q["gold_paragraph"] <= b:
                rank = r
                break
        out.append(rank)
    return out


def recall(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    return {f"@{c}": round(sum(1 for r in ranks if r and r <= c) / n, 3) for c in CUTOFFS}


def fmt(rec: dict[str, float]) -> str:
    return "  ".join(f"{k}: {v:.3f}" for k, v in rec.items())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--questions", default="artifacts/eval/questions_llm_clean.jsonl")
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--sample", type=int, default=300, help="chunks sampled for the header check")
    ap.add_argument("--out", default=None, help="default: <index>/dense_diagnosis.md")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ix = SearchIndex(args.index)
    if ix.chunk_vectors is None:
        sys.exit(f"{args.index} has no vectors")
    qs = [json.loads(l) for l in open(args.questions, encoding="utf-8")]
    spans = {r["chunk_id"]: (r["story_id"], r["para_start"], r["para_end"])
             for r in ix.db.execute(
                 "SELECT chunk_id, story_id, para_start, para_end FROM chunks WHERE is_appendix = 0")}
    M = ix.chunk_vectors
    rng = np.random.default_rng(42)
    out: dict = {"index": args.index, "embedder": ix.meta.get("embedder"), "n_questions": len(qs)}
    rep: list[str] = [f"# Dense retrieval diagnosis — `{args.index}`\n",
                      f"Embedder: `{ix.meta.get('embedder')}`, {M.shape[0]} chunks × {M.shape[1]} dims, "
                      f"{len(qs)} questions (`{args.questions}`).\n"]

    # ---- 1. spread -------------------------------------------------------- #
    idx = rng.choice(len(M), size=min(2000, len(M)), replace=False)
    S = M[idx] @ M[idx].T
    eye = np.eye(len(idx), dtype=bool)
    story_of = np.array([ix.chunk_ids[int(i)].rsplit("_", 1)[0] for i in idx])
    same = story_of[:, None] == story_of[None, :]
    same_off, diff_off = S[same & ~eye], S[~same]
    out["spread"] = {"diff_story_mean": round(float(diff_off.mean()), 4),
                     "diff_story_p99": round(float(np.percentile(diff_off, 99)), 4),
                     "same_story_mean": round(float(same_off.mean()), 4),
                     "separation": round(float(same_off.mean() - diff_off.mean()), 4)}
    rep += ["## 1. How alike is everything?\n",
            f"- two chunks of **different** stories: mean cosine **{diff_off.mean():.3f}** "
            f"(99th percentile {np.percentile(diff_off, 99):.3f})",
            f"- two chunks of the **same** story: mean cosine **{same_off.mean():.3f}**",
            f"- separation: **{same_off.mean() - diff_off.mean():.3f}**\n",
            "A high floor for unrelated chunks means the model has little room left to single out "
            "the right one; that is the corpus, not a bug.\n"]

    # ---- 2. rank curve + 3. prefix ---------------------------------------- #
    enc = ix._load_encoder()  # loaded once; the prefix is just part of the query string
    instr = ix.meta.get("query_instruction", "")
    texts = [q["question"] for q in qs]
    Q_with = enc([instr + t for t in texts])
    Q_without = enc(texts)
    ranks_with = gold_ranks(M, ix.chunk_ids, spans, qs, Q_with, args.depth)
    ranks_without = gold_ranks(M, ix.chunk_ids, spans, qs, Q_without, args.depth)
    out["recall_with_instruction"] = recall(ranks_with)
    out["recall_without_instruction"] = recall(ranks_without)
    found = [r for r in ranks_with if r]
    out["median_rank_when_found"] = float(np.median(found)) if found else None
    out["lost_beyond_depth"] = sum(1 for r in ranks_with if r is None)
    w5, wo5 = out["recall_with_instruction"]["@5"], out["recall_without_instruction"]["@5"]
    verdict = ("Our wording is **hurting**; drop it." if wo5 > w5 + 0.01 else
               "Keeping it is right." if w5 > wo5 + 0.01 else "It makes no real difference.")
    rep += ["## 2. Where does the right chunk actually land?\n",
            f"- with our instruction prefix:  {fmt(out['recall_with_instruction'])}",
            f"- with no prefix at all:        {fmt(out['recall_without_instruction'])}\n",
            (f"- median rank when it is found at all: **{np.median(found):.0f}**" if found
             else "- never found"),
            f"- not in the top {args.depth} for **{out['lost_beyond_depth']} of {len(qs)}** questions\n",
            "If the gap between @5 and @50 is large, the right chunk is being retrieved but ranked "
            "badly, and a reranker would recover it. If @100 is still low, dense never finds it.\n",
            "## 3. Is the query instruction helping?\n",
            f"recall@5 **{w5:.3f}** with it, **{wo5:.3f}** without it. {verdict}\n"]

    # ---- 4. header -------------------------------------------------------- #
    rows = rng.choice(len(ix.chunk_ids), size=min(args.sample, len(ix.chunk_ids)), replace=False)
    recs = [ix.chunk(ix.chunk_ids[int(i)]) for i in rows]
    heads = [c["embed_text"][:len(c["embed_text"]) - len(c["text"])].strip() for c in recs]
    hv, bv = enc(heads), enc([c["text"] for c in recs])
    full = M[rows]
    out["header"] = {"full_vs_body": round(float((full * bv).sum(1).mean()), 4),
                     "full_vs_header": round(float((full * hv).sum(1).mean()), 4),
                     "header_vs_header_mean": round(float((hv @ hv.T)[~np.eye(len(hv), dtype=bool)].mean()), 4)}
    rep += ["## 4. Is the Title/Genre header crowding out the text?\n",
            f"- chunk vector vs its **body only**:   **{out['header']['full_vs_body']:.3f}**",
            f"- chunk vector vs its **header only**: **{out['header']['full_vs_header']:.3f}**",
            f"- one header vs another header:        **{out['header']['header_vs_header_mean']:.3f}**\n",
            "If a chunk sits closer to its header than to its own body, the header is dominating and "
            "should be dropped from `embed_text` (keep it in the metadata) and re-embedded.\n"]

    out_path = Path(args.out or Path(args.index) / "dense_diagnosis.md")
    out_path.write_text("\n".join(rep) + "\n", encoding="utf-8", newline="\n")
    out_path.with_suffix(".json").write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print("\n".join(rep))
    print(f"written to {out_path}")


if __name__ == "__main__":
    main()
