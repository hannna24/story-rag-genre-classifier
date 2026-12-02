"""Task 3, T3-2 — sentence-level pruning of the answer context: how much shorter, and what is lost? (offline)

The model reads ~820 uncached prompt tokens per detail question (16 s on this CPU, step 4F). Step 5c showed that
dropping whole neighbour passages loses facts. This script prunes at sentence level instead and asks, with no
LLM and no timing (valid on a busy laptop):

  1. How many context tokens does each pruning rule remove? (Qwen3 tokenizer; the same context the chatbot
     builds: reranked top-2 chunks, window ±1, merged — using the saved step-5b reranker scores.)
  2. Of the gold paragraph (the paragraph the question was written from), how many sentences survive?
     This is a proxy for "the answer sentence survives". It cannot prove answer quality: that needs the LLM run
     (pass rate on the 21 detail cases) on a quiet machine.

Pruning rule: sentences are scored by the summed IDF of the question's content words they contain (IDF over all
chunks). Keep the top-M sentences of the whole context plus their ±1 neighbours (pronouns and "he said" need the
sentence next to them). Original order is kept; paragraph breaks are kept.
Reference rows: no pruning (current) and window 0 (hit chunks only, what step 5c's "w0" did).

Usage: python task3/src/8_prune_context.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("task1/src/retrieval", "task1/src/eval", "task1/src/indexing"):
    sys.path.insert(0, str(ROOT / p))

STOP = set("""a an the of and or to in on at by for with from as is are was were be been being it its this that these
those he she they them his her their him who whom whose what which when where why how did do does done has have had not
no yes can could would should will shall may might about into over after before than then there here also any some
all each both more most other such only own same so too very s t just you your i we our us me my""".split())
SEC_PER_TOKEN = 16.4 / 821  # step 4 final: 16.4 s prefill for ~821 uncached prompt tokens


def words(s: str) -> list[str]:
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP and len(w) > 1]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    import eval_retrieval as er
    from search import SearchIndex
    from story_utils import load_tokenizer, split_sentences
    count = load_tokenizer("Qwen/Qwen3-Embedding-0.6B")
    rd_spec = __import__("importlib.util").util.spec_from_file_location("rd", HERE / "5b_rerank_depth.py")
    rd = __import__("importlib.util").util.module_from_spec(rd_spec)
    rd_spec.loader.exec_module(rd)

    ix = SearchIndex(str(ROOT / "task1/artifacts/index_shift"), load_vectors=False)
    scored = {json.loads(l)["qid"]: json.loads(l)
              for l in (ROOT / "task3/artifacts/rerank_depth/scores.jsonl").open(encoding="utf-8")}
    qs = [q for q in map(json.loads, (ROOT / "task1/artifacts/eval/questions_llm_clean.jsonl").open(encoding="utf-8"))
          if q["qid"] in scored]
    paras = {}
    for line in (ROOT / "task1/artifacts/dataset/stories_clean.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        paras[r["id"]] = r["paragraphs"]
    spans = er.chunk_spans(ix)

    # IDF over all chunks
    df, n_chunks = {}, 0
    for (t,) in ix.db.execute("SELECT text FROM chunks"):
        n_chunks += 1
        for w in set(words(t)):
            df[w] = df.get(w, 0) + 1
    idf = lambda w: math.log((n_chunks + 1) / (df.get(w, 0) + 1)) + 1.0  # noqa: E731

    def build_context(q: dict, window: int, k: int = 2) -> list[dict]:
        s = scored[q["qid"]]
        order = rd.rerank_order([{"chunk_id": c} for c in s["chunk_ids"]], s["scores"], 20)[:k]
        picked = []
        for h in order:
            for c in ix.context(h["chunk_id"], window)["chunk_ids"]:
                if c not in picked:
                    picked.append(c)
        return ix.passages(picked)

    def prune(passages: list[dict], question: str, top_m: int) -> list[str]:
        """-> the kept text of each passage (paragraph breaks kept)."""
        qw = set(words(question))
        units = []  # (passage index, paragraph index, sentence text, score)
        for pi, ps in enumerate(passages):
            for pj, para in enumerate(re.split(r"\n\s*\n", ps["text"])):
                for sent in split_sentences(para):
                    sc = sum(idf(w) for w in set(words(sent)) if w in qw)
                    units.append([pi, pj, sent, sc])
        best = sorted(range(len(units)), key=lambda i: -units[i][3])[:top_m]
        keep = set()
        for i in best:
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(units):
                    keep.add(j)
        out = []
        for pi in range(len(passages)):
            paras_out, cur_p = [], None
            for i, (a, b, sent, _) in enumerate(units):
                if a != pi or i not in keep:
                    continue
                if b != cur_p:
                    paras_out.append([])
                    cur_p = b
                paras_out[-1].append(sent)
            out.append("\n\n".join(" ".join(p) for p in paras_out))
        return out

    def norm(s: str) -> str:
        return " ".join(s.split())

    rules = [("current: window ±1, no pruning", 1, None), ("window 0 (hit chunks only, step 5c 'w0')", 0, None)]
    for m in (3, 5, 8, 12):
        rules.append((f"window ±1 + keep top {m} sentences (±1 neighbour)", 1, m))
    rows = []
    for name, window, top_m in rules:
        toks, fr, n_in, all_kept, half_kept = [], [], 0, 0, 0
        for q in qs:
            ps = build_context(q, window)
            texts = [p["text"] for p in ps] if top_m is None else prune(ps, q["question"], top_m)
            toks.append(sum(count(t) for t in texts))
            sid, g = q["story_id"], q["gold_paragraph"]
            in_ctx = any(spans.get(c, (None, 0, -1))[0] == sid and spans[c][1] <= g <= spans[c][2]
                         for p in ps for c in p["chunk_ids"])
            if not in_ctx:
                continue  # the answer paragraph never reached the context: pruning cannot matter
            n_in += 1
            joined = norm(" ".join(texts))
            gs = split_sentences(paras[sid][g]["text"])
            kept = [norm(s) in joined for s in gs]
            f = sum(kept) / max(1, len(kept))
            fr.append(f)
            all_kept += all(kept)
            half_kept += f >= 0.5
        rows.append({"rule": name, "tokens": sum(toks) / len(toks), "n_ctx": n_in,
                     "gold_sent_kept": sum(fr) / max(1, len(fr)), "all": all_kept / max(1, n_in),
                     "half": half_kept / max(1, n_in)})
    base = rows[0]["tokens"]
    L = ["# Task 3 · T3-2 — sentence-level context pruning (offline, token counts)", "",
         f"- {len(qs)} retrieval questions (step 5b), context = reranked top-2 chunks as the chatbot builds it; Qwen3 tokenizer.",
         "- 'gold paragraph sentences kept' is a proxy for the answer sentence surviving; only questions whose gold paragraph reached "
         "the context are counted (column n).",
         f"- Seconds saved = removed tokens × {SEC_PER_TOKEN * 1000:.1f} ms (prefill rate from the final benchmark: 16.4 s for ~821 tokens). "
         "An estimate: real timing needs a quiet laptop.", "",
         "| rule | context tokens (mean) | removed | est. s saved | n | gold-paragraph sentences kept | all kept | ≥ half kept |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rem = base - r["tokens"]
        L.append(f"| {r['rule']} | {r['tokens']:.0f} | {rem / base:.0%} | {rem * SEC_PER_TOKEN:.1f} | {r['n_ctx']} | "
                 f"{r['gold_sent_kept']:.0%} | {r['all']:.0%} | {r['half']:.0%} |")
    (ROOT / "task3/docs/step8_prune_context.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
