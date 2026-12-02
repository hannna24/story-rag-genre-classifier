#!/usr/bin/env python3
"""
analyze_story_level.py — Task 1 experiment: does finding the story first (from its summary) help?
===============================================================================================

Reads `story_level_scores.jsonl` (score_story_level.py, run on a GPU) and needs no model. The design
and the adoption rule are in docs/task1_story_level_search.md and were fixed BEFORE the run:

    Adopt the primary (fused story ranking, K = 3 stories, passages reranked inside them) only if, on the
    61 paired items, no-name recall@5 rises by >= 10 points (exact McNemar p < 0.05) and original
    recall@5 drops by <= 2 points.

Everything is computed on the "paired" population (items with all three versions and no writer flag),
so the same paragraph is compared across the baseline and the new pipeline.

Usage:  python src/eval/analyze_story_level.py     # writes story_level_analysis.md + .json next to the scores
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
sys.path.insert(0, str(HERE))
import analyze_hard_set as ah  # noqa: E402
import score_retrieval as sr  # noqa: E402

RANKERS = ("chunk", "summary_dense", "summary_bm25", "fused")
SETS = sr.SETS
LABEL = {"original": "original", "reworded": "reworded", "no_name": "no name"}
KS = (1, 2, 3, 5)
PRIMARY_K = 3
RULE_GAIN, RULE_P, RULE_DROP = 0.10, 0.05, 0.02  # the pre-registered adoption rule


def story_list(rec: dict, ranker: str) -> list[int]:
    return [s for s, _ in rec["stories"][ranker]]


def new_passages(rec: dict, k: int) -> list[str]:
    """Chunks of the top-k fused stories, best reranker score first (the filter-then-rerank design)."""
    return [c for _, c in sorted(((prob, cid) for cid, prob, rank in rec["stage2"] if rank < k), reverse=True)]


def variant_ids(ix: ah.Index, rec: dict, name: str) -> list[str]:
    if name == "baseline":
        return ix.ranked(rec, "rerank")
    return new_passages(rec, int(name.rsplit("=", 1)[1]))


def hit(ix: ah.Index, rec: dict, ids: list[str], k: int) -> bool:
    return any(ix.covers(c, rec) for c in ids[:k])


def prompt_has_gold(ix: ah.Index, rec: dict, ids: list[str], k: int) -> tuple[bool, int]:
    ctx = ix.window(ids[:k], 1)
    return any(ix.covers(c, rec) for c in ctx), sum(ix.tok[c] for c in ctx)


# --------------------------------------------------------------------------- #
def analyse(records: list[dict], ix: ah.Index) -> dict:
    paired = sorted(sr.paired_ids(records))
    by = {s: {r["pair_id"]: r for r in records if r["set"] == s} for s in SETS}
    rows = {s: [by[s][p] for p in paired] for s in SETS}
    res: dict = {"paired_items": len(paired), "n": {s: len(by[s]) for s in SETS}}

    # 1. which story? -------------------------------------------------------------------------------------
    res["story"] = {s: {f"{rk}@{k}": round(sum(r["story_id"] in story_list(r, rk)[:k] for r in rows[s]) / len(rows[s]), 3)
                        for rk in RANKERS for k in (1, 3, 5)} for s in SETS}
    res["story_tests"] = {
        f"{s}: fused vs chunk, story@{k}": ah.mcnemar([r["story_id"] in story_list(r, "chunk")[:k] for r in rows[s]],
                                                      [r["story_id"] in story_list(r, "fused")[:k] for r in rows[s]])
        for s in SETS for k in (1, 3)}

    # 2. passages: baseline vs story-first, recall@1/3/5 -------------------------------------------------
    names = ["baseline"] + [f"story-first K={k}" for k in KS]
    hits = {(n, s, k): [hit(ix, r, variant_ids(ix, r, n), k) for r in rows[s]] for n in names for s in SETS for k in (1, 3, 5)}
    res["recall"] = {f"{n}/{s}/@{k}": {"recall": round(sum(h) / len(h), 3), "ci95": ah.wilson(sum(h), len(h))}
                     for (n, s, k), h in hits.items()}
    primary = f"story-first K={PRIMARY_K}"
    res["tests_vs_baseline_at5"] = {s: ah.mcnemar(hits["baseline", s, 5], hits[primary, s, 5]) for s in SETS}

    # 3. the pre-registered decision ---------------------------------------------------------------------
    base = {s: sum(hits["baseline", s, 5]) / len(rows[s]) for s in SETS}
    new = {s: sum(hits[primary, s, 5]) / len(rows[s]) for s in SETS}
    t = res["tests_vs_baseline_at5"]["no_name"]
    gain, drop = new["no_name"] - base["no_name"], base["original"] - new["original"]
    res["decision"] = {"primary": primary, "no_name_gain": round(gain, 3), "no_name_p": t["p"],
                       "no_name_baseline_only": t["first_only"], "no_name_new_only": t["second_only"],
                       "original_drop": round(drop, 3),
                       "adopt": bool(gain >= RULE_GAIN and t["p"] < RULE_P and t["second_only"] > t["first_only"]
                                     and drop <= RULE_DROP)}

    # 4. does the gold passage reach the prompt? -------------------------------------------------------
    ctx = {}
    for n in ("baseline", "story-first K=1", primary):
        for k in (4, 2):
            out = {s: [prompt_has_gold(ix, r, variant_ids(ix, r, n), k) for r in rows[s]] for s in SETS}
            ctx[f"{n}, top {k} ± 1"] = {s: {"gold_in_prompt": round(sum(h for h, _ in o) / len(o), 3),
                                            "median_tokens": statistics.median(t for _, t in o)} for s, o in out.items()}
    res["prompt"] = ctx

    # 5. can a score flag "not sure which story"? (the ask-back idea) ---------------------------------
    sig: dict = {}
    for s in SETS:
        ok = [story_list(r, "fused")[0] == r["story_id"] for r in rows[s]]
        gaps = {"summary cosine gap": [r["stories"]["summary_dense"][0][1] - r["stories"]["summary_dense"][1][1] for r in rows[s]],
                "fused (RRF) gap": [r["stories"]["fused"][0][1] - r["stories"]["fused"][1][1] for r in rows[s]],
                "reranker gap (today)": [ah.margin(ix, r) for r in rows[s]]}
        agree = [len({story_list(r, rk)[0] for rk in ("chunk", "summary_dense", "summary_bm25")}) == 1 for r in rows[s]]
        sig[s] = {"top1_right": round(sum(ok) / len(ok), 3),
                  **{f"auroc {n}": sr.auroc([g for g, o in zip(v, ok) if o], [g for g, o in zip(v, ok) if not o])
                     for n, v in gaps.items()},
                  "all three rankers agree": {"share": round(sum(agree) / len(agree), 3),
                                              "precision": (round(sum(o for a, o in zip(agree, ok) if a) / sum(agree), 3)
                                                            if any(agree) else None), "n": sum(agree)}}
    res["ask_back_signals"] = sig

    # 6. false premise, latency ---------------------------------------------------------------------------
    fp = [r for r in records if r["set"] == "false_premise"]
    res["false_premise"] = {"n": len(fp), "named_story_top1_fused": sum(story_list(r, "fused")[0] == r["story_id"] for r in fp),
                            "named_story_top3_fused": sum(r["story_id"] in story_list(r, "fused")[:3] for r in fp),
                            "named_story_top1_today": sum(story_list(r, "chunk")[0] == r["story_id"] for r in fp)}
    warm = [r for r in records if r.get("warm", True)]
    res["latency"] = {"story_stage_ms_median": round(statistics.median(r["ms2"]["stage1"] for r in warm), 1),
                      "passage_stage_ms_median": round(statistics.median(r["ms2"]["stage2"] for r in warm), 1),
                      "baseline_rerank_ms_median": round(statistics.median(r["ms"]["rerank"] for r in warm), 1),
                      "passages_k3_median": statistics.median(sum(1 for _, _, k in r["stage2"] if k < 3) for r in warm),
                      "passages_baseline_median": statistics.median(len(r["pool"]) for r in warm)}
    return res


# --------------------------------------------------------------------------- #
def headline(res: dict) -> str:
    d = res["decision"]
    L = [f"\nSTORY-LEVEL SEARCH — {res['paired_items']} paired items", "",
         "story right at rank 1 / in the top 3:", "| phrasing | today (chunks) | summary dense | summary BM25 | fused |", "|---|---|---|---|---|"]
    for s in SETS:
        g = res["story"][s]
        L.append(f"| {LABEL[s]} | " + " | ".join(f"{g[f'{rk}@1']:.2f} / {g[f'{rk}@3']:.2f}" for rk in RANKERS) + " |")
    L += ["", "recall@5 of the gold passage:", "| phrasing | today | story-first K=1 | K=2 | K=3 (primary) | K=5 |", "|---|---|---|---|---|---|"]
    for s in SETS:
        r = res["recall"]
        L.append(f"| {LABEL[s]} | {r[f'baseline/{s}/@5']['recall']:.2f} | " + " | ".join(
            f"{r[f'story-first K={k}/{s}/@5']['recall']:.2f}" for k in KS) + " |")
    L += ["", f"DECISION (rule fixed before the run): no-name recall@5 {d['no_name_gain']:+.2f} "
              f"(new only {d['no_name_new_only']}, today only {d['no_name_baseline_only']}, p = {d['no_name_p']}); "
              f"original drop {d['original_drop']:+.3f}  ->  **{'ADOPT' if d['adopt'] else 'REJECT'}**"]
    return "\n".join(L)


def render(res: dict, info: dict | None) -> str:
    L = ["# Story-level search — results (analysis of the saved scores)", ""]
    if info:
        L += [f"- Run: {info['hardware'].get('gpu')}, {info['n_questions']} questions in {info['wall_s_this_run']:.0f} s, peak VRAM "
              f"{info['hardware'].get('peak_vram_gb')} GB; 999 summaries embedded in {info.get('summary_embed_s')} s."]
        if info.get("baseline_reproduction"):
            L.append(f"- Baseline reproduction (this run vs the earlier run): {info['baseline_reproduction']}")
    L += [f"- Paired population: {res['paired_items']} items. Rule fixed before the run (docs/task1_story_level_search.md).", ""]
    L.append(headline(res).split("\n", 1)[1])
    L += ["", "## Tests (exact McNemar, paired items)", "", "| comparison | only the first | only the second | p |", "|---|---|---|---|"]
    for n, t in res["story_tests"].items():
        L.append(f"| {n} | {t['first_only']} | {t['second_only']} | {t['p']:.4f} |")
    for s, t in res["tests_vs_baseline_at5"].items():
        L.append(f"| {LABEL[s]}: today vs story-first K={PRIMARY_K}, recall@5 | {t['first_only']} | {t['second_only']} | {t['p']:.4f} |")
    L += ["", "## Recall@1 / @3 / @5 with 95% intervals", "", "| pipeline | phrasing | recall@1 | recall@3 | recall@5 |", "|---|---|---|---|---|"]
    for n in ["baseline"] + [f"story-first K={k}" for k in KS]:
        for s in SETS:
            cells = [f"{res['recall'][f'{n}/{s}/@{k}']['recall']:.2f} [{res['recall'][f'{n}/{s}/@{k}']['ci95'][0]:.2f}-"
                     f"{res['recall'][f'{n}/{s}/@{k}']['ci95'][1]:.2f}]" for k in (1, 3, 5)]
            L.append(f"| {n} | {LABEL[s]} | " + " | ".join(cells) + " |")
    L += ["", "## Is the gold passage in the prompt? (share / median tokens)", "",
          "| rule | " + " | ".join(LABEL[s] for s in SETS) + " |", "|---|---|---|---|"]
    for n, d in res["prompt"].items():
        L.append(f"| {n} | " + " | ".join(f"{100 * d[s]['gold_in_prompt']:.0f}% / {d[s]['median_tokens']:.0f}" for s in SETS) + " |")
    L += ["", "## Can a score flag \"not sure which story\"? (for the ask-back idea)", "",
          "AUROC for telling a right top story from a wrong one (0.5 = no signal); \"agree\" = the three rankers name the same top story.", "",
          "| phrasing | top-1 right | summary cosine gap | fused gap | reranker gap (today) | rankers agree: share / precision |", "|---|---|---|---|---|---|"]
    for s in SETS:
        g = res["ask_back_signals"][s]
        a = g["all three rankers agree"]
        precision = "-" if a["precision"] is None else "%.0f%%" % (100 * a["precision"])
        L.append(f"| {LABEL[s]} | {g['top1_right']:.2f} | {g['auroc summary cosine gap']} | {g['auroc fused (RRF) gap']} | "
                 f"{g['auroc reranker gap (today)']} | {100 * a['share']:.0f}% / {precision} (n={a['n']}) |")
    f, lat = res["false_premise"], res["latency"]
    L += ["", "## False-premise questions and cost", "",
          f"- Named story ranked first: story-level {f['named_story_top1_fused']}/{f['n']} (today {f['named_story_top1_today']}/{f['n']}); "
          f"in the top 3: {f['named_story_top3_fused']}/{f['n']}.",
          f"- Per question (median, T4): story ranking {lat['story_stage_ms_median']} ms, passage rerank {lat['passage_stage_ms_median']} ms "
          f"for {lat['passages_k3_median']:.0f} passages (K = {PRIMARY_K}); today's rerank {lat['baseline_rerank_ms_median']} ms for "
          f"{lat['passages_baseline_median']:.0f} passages.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="artifacts/eval/hard_set/story_level_scores.jsonl")
    ap.add_argument("--index", default="artifacts/index_shift")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    scores = Path(args.scores)
    records = sr.read_jsonl(scores)
    info_path = scores.with_name(scores.stem + "_info.json")
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else None
    res = analyse(records, ah.Index(args.index))
    out = scores.with_name("story_level_analysis")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    md = render(res, info)
    out.with_suffix(".md").write_text(md, encoding="utf-8", newline="\n")
    print(md)


if __name__ == "__main__":
    main()
