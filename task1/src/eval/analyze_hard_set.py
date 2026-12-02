#!/usr/bin/env python3
"""
analyze_hard_set.py — Task 1: what the saved retrieval scores say about the harder question set
===============================================================================================

Reads `retrieval_scores.jsonl` (written by score_retrieval.py on a GPU) and needs no model, so it runs
on a laptop. It answers, from the saved scores only:

  1. Recall@5 per phrasing and mode, with 95% Wilson intervals.
  2. Are the drops real? Exact McNemar tests on the same paragraphs asked three ways.
  3. Where do the misses come from (the failure taxonomy of the reranked top 5)?
  4. Can the system tell WHICH STORY a question is about (story@1 / @3 / @5)?
  5. Does the reranker's score gap work as a confidence gate (precision vs how often it fires)?
  6. What does the LLM actually get to read? "Gold paragraph in the prompt" and prompt size under
     the current rule (top-k chunks ± 1 neighbour) and under story-first alternatives. These are OFFLINE
     ESTIMATES of what a retrieval change would do, not measured answers.
  7. False-premise questions: do reranker scores separate them from answerable ones?

The fair population is "paired": items that have all three versions and no writer flag, so the same
paragraph and the same fact are compared and only the phrasing changes. "all" = every question run.

Reranker scores from sentence-transformers' CrossEncoder are sigmoid probabilities; margins are taken in
logit space (the scale of the raw model output, where a gap of 2 means 7x the odds).

Usage
-----
    python src/eval/analyze_hard_set.py        # writes artifacts/eval/hard_set/analysis.md + analysis.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
sys.path.insert(0, str(HERE))
import eval_retrieval as er  # noqa: E402
import score_retrieval as sr  # noqa: E402
from search import SearchIndex  # noqa: E402

SETS, MODES = sr.SETS, sr.STAGES
LABEL = {"original": "original", "reworded": "reworded", "no_name": "no name"}


# --------------------------------------------------------------------------- #
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired outcomes (a_only = a hit and b miss)."""
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    n = a_only + b_only
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n)
    return {"first_only": a_only, "second_only": b_only, "p": round(p, 5)}


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def med(xs) -> str:
    return f"{statistics.median(xs):.0f}" if xs else ""


# --------------------------------------------------------------------------- #
class Index:
    """Chunk and story facts from the SQLite index (no vectors, no model)."""

    def __init__(self, index_dir: str):
        self.ix = SearchIndex(index_dir, load_vectors=False)
        self.spans = er.chunk_spans(self.ix)  # chunk -> (story, para_start, para_end), appendix excluded
        db = self.ix.db
        rows = db.execute("SELECT chunk_id, tokens_qwen3, prev_chunk_id, next_chunk_id FROM chunks").fetchall()
        self.tok = {r["chunk_id"]: r["tokens_qwen3"] for r in rows}
        self.prev = {r["chunk_id"]: r["prev_chunk_id"] for r in rows}
        self.next = {r["chunk_id"]: r["next_chunk_id"] for r in rows}
        self.story_tok = {r["story_id"]: r["tokens_qwen3"] for r in db.execute("SELECT story_id, tokens_qwen3 FROM stories")}

    def covers(self, cid: str, rec: dict) -> bool:
        sp = self.spans.get(cid)
        return sp is not None and sp[0] == rec["story_id"] and sp[1] <= rec["gold_paragraph"] <= sp[2]

    def ranked(self, rec: dict, mode: str = "rerank") -> list[str]:
        return [c for c in sr.ranked_ids(rec, mode) if c in self.spans]

    def hit(self, rec: dict, mode: str, k: int = 5) -> bool:
        return any(self.covers(c, rec) for c in self.ranked(rec, mode)[:k])

    def window(self, chunk_ids: list[str], w: int = 1) -> list[str]:
        seen: list[str] = []
        for c in chunk_ids:
            for x in ((self.prev.get(c) if w else None), c, (self.next.get(c) if w else None)):
                if x and x not in seen:
                    seen.append(x)
        return seen


# ---- story identification and the confidence gate ------------------------- #
def story_of_top(ix: Index, rec: dict) -> int | None:
    r = ix.ranked(rec)
    return ix.spans[r[0]][0] if r else None


def margin(ix: Index, rec: dict) -> float:
    """Logit gap between the best chunk and the best chunk of a DIFFERENT story (large = the top story
    is clearly ahead). With no other story in the pool the gap is capped."""
    scored = sorted(((p[2], ix.spans[p[0]][0]) for p in rec["pool"] if p[0] in ix.spans), reverse=True)
    if not scored:
        return 0.0
    top_s = scored[0][1]
    others = [s for s, st in scored if st != top_s]
    return logit(scored[0][0]) - (logit(others[0]) if others else -12.0)


def story_ranking(ix: Index, rec: dict, agg: str) -> list[int]:
    per: dict[int, list[float]] = collections.defaultdict(list)
    for p in rec["pool"]:
        if p[0] in ix.spans:
            per[ix.spans[p[0]][0]].append(p[2])
    key = (lambda v: max(v)) if agg == "max" else (lambda v: sum(sorted(v, reverse=True)[:3]))
    return sorted(per, key=lambda s: -key(per[s]))


# ---- what the LLM reads ---------------------------------------------------- #
def read_top(ix: Index, rec: dict, k: int, w: int = 1) -> tuple[bool, int]:
    """Today's rule: the best k chunks overall, each with its neighbours."""
    ctx = ix.window(ix.ranked(rec)[:k], w)
    return any(ix.covers(c, rec) for c in ctx), sum(ix.tok[c] for c in ctx)


def read_story_first(ix: Index, rec: dict, k: int, w: int = 1, whole_max: int = 0) -> tuple[bool, int]:
    """Decide the story first (the story of the top chunk), then read inside it: its best k chunks ± w, or
    the whole story when it is short (<= whole_max tokens)."""
    ranked = ix.ranked(rec)
    t = ix.spans[ranked[0]][0]
    if whole_max and ix.story_tok[t] <= whole_max:
        return t == rec["story_id"], ix.story_tok[t]
    ctx = ix.window([c for c in ranked if ix.spans[c][0] == t][:k], w)
    return any(ix.covers(c, rec) for c in ctx), sum(ix.tok[c] for c in ctx)


def read_gated(ix: Index, rec: dict, thr: float, k: int, whole_max: int) -> tuple[bool, int]:
    """Story-first only when the gap says the story is certain; otherwise today's rule (hedge across stories)."""
    if margin(ix, rec) >= thr:
        return read_story_first(ix, rec, k, 1, whole_max)
    return read_top(ix, rec, k)


def taxonomy(ix: Index, rec: dict) -> str:
    ids = ix.ranked(rec)
    top5 = ids[:5]
    if any(ix.covers(c, rec) for c in top5):
        return "hit"
    if any(ix.spans[c][0] == rec["story_id"] for c in top5):
        return ("right story, gold passage ranked below 5" if any(ix.covers(c, rec) for c in ids)
                else "right story, gold passage not in the pool")
    if any(ix.spans[c][0] == rec["story_id"] for c in ids):
        return "right story in the pool but not in the top 5"
    return "right story not in the pool"


# --------------------------------------------------------------------------- #
def analyse(records: list[dict], ix: Index) -> dict:
    paired = sr.paired_ids(records)
    by = {s: {r["pair_id"]: r for r in records if r["set"] == s} for s in SETS}
    P = sorted(paired)  # the 61 items, in a fixed order
    res: dict = {"n": {s: len(by[s]) for s in SETS}, "paired_items": len(P)}

    # 1 + 2: recall@5 with intervals, and paired tests ------------------------------------------
    hits = {(s, m): [ix.hit(by[s][p], m) for p in P] for s in SETS for m in MODES}
    res["recall5_paired"] = {f"{s}/{m}": {"hits": sum(h), "n": len(h), "recall": round(sum(h) / len(h), 3),
                                          "ci95": wilson(sum(h), len(h))} for (s, m), h in hits.items()}
    allq = {(s, m): [ix.hit(r, m) for r in by[s].values()] for s in SETS for m in MODES}
    res["recall5_all"] = {f"{s}/{m}": {"hits": sum(h), "n": len(h), "recall": round(sum(h) / len(h), 3),
                                       "ci95": wilson(sum(h), len(h))} for (s, m), h in allq.items()}
    tests = [("rerank: original vs reworded", hits["original", "rerank"], hits["reworded", "rerank"]),
             ("rerank: original vs no name", hits["original", "rerank"], hits["no_name", "rerank"]),
             ("rerank: reworded vs no name", hits["reworded", "rerank"], hits["no_name", "rerank"]),
             ("original: hybrid vs reranked", hits["original", "hybrid"], hits["original", "rerank"]),
             ("reworded: hybrid vs reranked", hits["reworded", "hybrid"], hits["reworded", "rerank"]),
             ("no name: hybrid vs reranked", hits["no_name", "hybrid"], hits["no_name", "rerank"]),
             ("no name: dense vs reranked", hits["no_name", "dense"], hits["no_name", "rerank"]),
             ("reworded: dense vs reranked", hits["reworded", "dense"], hits["reworded", "rerank"])]
    res["mcnemar"] = {name: mcnemar(a, b) for name, a, b in tests}

    # 3: failure taxonomy (reranked top 5) ---------------------------------------------------------
    for view, rows_of in (("paired", lambda s: [by[s][p] for p in P]), ("all", lambda s: list(by[s].values()))):
        res[f"taxonomy_{view}"] = {s: dict(collections.Counter(taxonomy(ix, r) for r in rows_of(s))) for s in SETS}

    # 4: which story? -------------------------------------------------------------------------------
    story = {}
    for s in SETS:
        rows = [by[s][p] for p in P]
        d = {}
        for agg in ("max", "sum3"):
            ranks = [story_ranking(ix, r, agg) for r in rows]
            for k in (1, 3, 5):
                d[f"{agg}@{k}"] = round(sum(r["story_id"] in rk[:k] for r, rk in zip(rows, ranks)) / len(rows), 3)
        story[s] = d
    res["story_identification"] = story

    # 5: the confidence gate -------------------------------------------------------------------------
    gate = {}
    for s in SETS:
        rows = [by[s][p] for p in P]
        ok = [story_of_top(ix, r) == r["story_id"] for r in rows]
        mg = [margin(ix, r) for r in rows]
        g = {"top1_story_right": round(sum(ok) / len(ok), 3),
             "auroc_margin": sr.auroc([m for m, o in zip(mg, ok) if o], [m for m, o in zip(mg, ok) if not o])}
        for thr in (1, 2, 3, 4):
            fired = [o for m, o in zip(mg, ok) if m >= thr]
            g[f"margin>={thr}"] = {"fires": round(len(fired) / len(rows), 3),
                                   "precision": round(sum(fired) / len(fired), 3) if fired else None, "n": len(fired)}
        gate[s] = g
    res["gate"] = gate

    # 6: what the LLM reads (offline estimates) ----------------------------------------------------
    policies = {
        "today: top 4 chunks ± 1 (Task 1)": lambda r: read_top(ix, r, 4),
        "top 2 chunks ± 1 (CPU)": lambda r: read_top(ix, r, 2),
        "story first: 4 chunks of the top story ± 1": lambda r: read_story_first(ix, r, 4),
        "story first, whole story if ≤ 1,500 tokens": lambda r: read_story_first(ix, r, 4, 1, 1500),
        "story first, whole story if ≤ 2,500 tokens": lambda r: read_story_first(ix, r, 4, 1, 2500),
        "gated (gap ≥ 2): story first + whole ≤ 1,500, else today": lambda r: read_gated(ix, r, 2, 4, 1500),
    }
    ctx = {}
    for name, fn in policies.items():
        ctx[name] = {}
        for s in SETS:
            out = [fn(by[s][p]) for p in P]
            ctx[name][s] = {"gold_in_prompt": round(sum(h for h, _ in out) / len(out), 3),
                            "median_tokens": statistics.median(t for _, t in out),
                            "mean_tokens": round(statistics.mean(t for _, t in out))}
    res["context"] = ctx

    # 7: false premise ---------------------------------------------------------------------------------
    fp = [r for r in records if r["set"] == "false_premise"]
    top = lambda r: max(p[2] for p in r["pool"])  # noqa: E731
    fpr = {"n": len(fp), "named_story_top1": sum(story_of_top(ix, r) == r["story_id"] for r in fp),
           "named_story_in_top5": sum(any(ix.spans[c][0] == r["story_id"] for c in ix.ranked(r)[:5]) for r in fp),
           "median_top_score_false_premise": round(statistics.median(map(top, fp)), 3),
           "median_margin_false_premise": round(statistics.median(margin(ix, r) for r in fp), 2)}
    for s in SETS:
        rows = [by[s][p] for p in P]
        fpr[f"median_top_score_{s}"] = round(statistics.median(map(top, rows)), 3)
        fpr[f"auroc_top_score_{s}_vs_false_premise"] = sr.auroc([top(r) for r in rows], [top(r) for r in fp])
        fpr[f"auroc_margin_{s}_vs_false_premise"] = sr.auroc([margin(ix, r) for r in rows], [margin(ix, r) for r in fp])
    res["false_premise"] = fpr
    return res


# --------------------------------------------------------------------------- #
def render(res: dict, info: dict) -> str:
    L = ["# Harder question set — retrieval results (analysis of the saved scores)", "",
         f"- Run: {info['hardware'].get('gpu')} , torch {info['hardware'].get('torch')}, peak VRAM "
         f"{info['hardware'].get('peak_vram_gb')} GB, {info['n_questions']} questions in {info['wall_s_this_run']:.0f} s; "
         f"embedder `{info['embedder']}`, reranker `{info['reranker']}`.",
         f"- Latency per question (median, T4): keyword {info['latency']['keyword']['median_ms']} ms, dense "
         f"{info['latency']['dense']['median_ms']} ms, hybrid {info['latency']['hybrid']['median_ms']} ms, rerank of the "
         f"pool {info['latency']['rerank']['median_ms']} ms (p95 {info['latency']['rerank']['p95_ms']} ms).",
         f"- Questions: {res['n']}. **Paired population: {res['paired_items']} items** that have all three versions and no "
         "writer flag (same paragraph, same fact; only the phrasing changes). \"all\" = every question that was run.", ""]
    L += ["## 1. Recall@5 (the right chunk is in the top 5)", "",
          "Paired items, 95% Wilson interval in brackets.", "",
          "| phrasing | keyword | dense | hybrid | + reranker |", "|---|---|---|---|---|"]
    for s in SETS:
        cells = []
        for m in MODES:
            x = res["recall5_paired"][f"{s}/{m}"]
            cells.append(f"{x['recall']:.2f} [{x['ci95'][0]:.2f}–{x['ci95'][1]:.2f}]")
        L.append(f"| {LABEL[s]} | " + " | ".join(cells) + " |")
    L += ["", "All questions that were run (not the same items per phrasing, so only a cross-check):", "",
          "| phrasing | n | keyword | dense | hybrid | + reranker |", "|---|---|---|---|---|---|"]
    for s in SETS:
        L.append(f"| {LABEL[s]} | {res['n'][s]} | " + " | ".join(f"{res['recall5_all'][f'{s}/{m}']['recall']:.2f}" for m in MODES) + " |")

    L += ["", "## 2. Are the differences real? (exact McNemar, paired items)", "",
          "| comparison | only the first hits | only the second hits | p |", "|---|---|---|---|"]
    for name, t in res["mcnemar"].items():
        L.append(f"| {name} | {t['first_only']} | {t['second_only']} | {t['p']:.4f} |")

    L += ["", "## 3. Where the misses come from (reranked top 5, paired items)", "",
          "| outcome | " + " | ".join(LABEL[s] for s in SETS) + " |", "|---|---|---|---|"]
    cats = ["hit", "right story, gold passage ranked below 5", "right story, gold passage not in the pool",
            "right story in the pool but not in the top 5", "right story not in the pool"]
    for c in cats:
        L.append(f"| {c} | " + " | ".join(str(res["taxonomy_paired"][s].get(c, 0)) for s in SETS) + " |")
    L += ["", "## 4. Does the system know which story the question is about?", "",
          "Story chosen by the best single chunk (max) or by the sum of a story's three best chunk scores (sum3).", "",
          "| phrasing | top-1 story, max | top-1, sum3 | right story in top 3 (max) | in top 5 (max) |", "|---|---|---|---|---|"]
    for s in SETS:
        d = res["story_identification"][s]
        L.append(f"| {LABEL[s]} | {d['max@1']:.2f} | {d['sum3@1']:.2f} | {d['max@3']:.2f} | {d['max@5']:.2f} |")

    L += ["", "## 5. Reranker score gap as a confidence gate", "",
          "Gap = logit(best chunk) − logit(best chunk of another story). Precision = share of fired questions whose "
          "top story is right.", "",
          "| phrasing | top-1 story right | AUROC of the gap | gap ≥ 1: fires / precision | ≥ 2 | ≥ 3 | ≥ 4 |",
          "|---|---|---|---|---|---|---|"]
    for s in SETS:
        g = res["gate"][s]
        cells = [f"{pct(g[f'margin>={t}']['fires'])} / " + (pct(g[f'margin>={t}']['precision']) if g[f'margin>={t}']['precision'] is not None else "–")
                 for t in (1, 2, 3, 4)]
        L.append(f"| {LABEL[s]} | {g['top1_story_right']:.2f} | {g['auroc_margin']} | " + " | ".join(cells) + " |")

    L += ["", "## 6. What the LLM gets to read (offline estimate, not a measured answer)", "",
          "Share of questions whose prompt contains the gold paragraph, and the median prompt size in tokens.", "",
          "| rule | " + " | ".join(f"{LABEL[s]}: in prompt / tokens" for s in SETS) + " |", "|---|---|---|---|"]
    for name, d in res["context"].items():
        L.append(f"| {name} | " + " | ".join(f"{pct(d[s]['gold_in_prompt'])} / {d[s]['median_tokens']:.0f}" for s in SETS) + " |")

    f = res["false_premise"]
    L += ["", "## 7. False-premise questions", "",
          f"- {f['n']} questions. Retrieval lands in the story the question names: top-1 {f['named_story_top1']}/{f['n']}, "
          f"in the top 5 {f['named_story_in_top5']}/{f['n']}.",
          f"- Median top reranker score: false premise {f['median_top_score_false_premise']}, original "
          f"{f['median_top_score_original']}, reworded {f['median_top_score_reworded']}, no name {f['median_top_score_no_name']}.",
          "- AUROC of the top score for telling an answerable question from a false-premise one (0.5 = no separation): "
          + ", ".join(f"{LABEL[s]} {f[f'auroc_top_score_{s}_vs_false_premise']}" for s in SETS) + ".",
          "- AUROC of the score gap: " + ", ".join(f"{LABEL[s]} {f[f'auroc_margin_{s}_vs_false_premise']}" for s in SETS) + ".", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="artifacts/eval/hard_set/retrieval_scores.jsonl")
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--out-dir", default="artifacts/eval/hard_set")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    scores = Path(args.scores)
    records = sr.read_jsonl(scores)
    info = json.loads(scores.with_name(scores.stem + "_info.json").read_text(encoding="utf-8"))
    res = analyse(records, Index(args.index))
    out = Path(args.out_dir)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    md = render(res, info)
    (out / "analysis.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)


if __name__ == "__main__":
    main()
