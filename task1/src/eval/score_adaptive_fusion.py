#!/usr/bin/env python3
"""
score_adaptive_fusion.py — Task 1 experiment: is the retrieval approach of the "task1_organized" notebook better than ours?
==========================================================================================================================

The approach (src/retrieval/adaptive_fusion.py, copied as faithfully as possible, nothing tuned): BM25 and dense search over
chunks, each turned into a ranking of STORIES (a story sits where its best chunk is), joined by reciprocal-rank fusion in which
the dense list counts 0.5 when BM25 is confident and 5 when it is not. No reranker. The design, the rule and the caveats are in
docs/task1_adaptive_fusion.md and were fixed before the run.

It runs on OUR chunks, vectors and questions (the 106 paired items of the harder set, each asked three ways); nothing is
re-chunked or re-embedded. Because the approach finds STORIES, not passages, the yardstick is: is the right story first
(hit@1) / among the first five (hit@5). Our own pipeline is scored the same way from the results already saved by the
retrieval experiments (no GPU is needed for that): its stories are taken in the order their best chunk appears.

Variants compared on the same questions
    BM25 alone / dense alone (the two ingredients, story by story)
    fused with a fixed dense weight 1 / 3 / 5 (the notebook's own baselines)
    ADAPTIVE with the notebook's settings (T 1.4, weights 0.5 / 5)              <- the approach
    ours: hybrid pool without a reranker / with bge-reranker-base / with gte-reranker-modernbert-base (today)
and, as the notebook itself did, the three settings (T, w_low, w_high) re-tuned on the first half of OUR questions (the 61
pairs the reranker was chosen on) and tested on the second half (the 45 held-out pairs).

Usage
-----
    python src/eval/score_adaptive_fusion.py                 # all 318 questions; ~5 min on a Kaggle T4, ~15 min on a CPU
    python src/eval/score_adaptive_fusion.py --limit 6       # a smoke test
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "retrieval"), str(SRC / "eval")]
import analyze_hard_set as ah  # noqa: E402
import analyze_rerankers as ar  # noqa: E402
import score_answers as sa  # noqa: E402
import score_retrieval as sr  # noqa: E402
from adaptive_fusion import SETTINGS, AdaptiveFusion, rrf_fuse_weighted  # noqa: E402
from search import SearchIndex  # noqa: E402

GTE = "gte-reranker-modernbert-base"
SAVED = {"selection": "artifacts/eval/hard_set", "held-out": "artifacts/eval/hard_set_heldout"}  # earlier retrieval runs
TYPES = ("original", "reworded", "no_name")
LABEL = {"original": "original", "reworded": "reworded", "no_name": "no name", "hard": "reworded + no name"}
FIXED = (1, 3, 5)
VARIANTS = ["bm25", "dense", "fixed1", "fixed3", "fixed5", "adaptive", "ours_hybrid", "ours_bge", "ours_gte"]
NAME = {"bm25": "BM25 alone", "dense": "dense alone", "fixed1": "fused, dense weight 1", "fixed3": "fused, dense weight 3",
        "fixed5": "fused, dense weight 5", "adaptive": "**ADAPTIVE (the notebook's approach)**",
        "ours_hybrid": "ours: hybrid, no reranker", "ours_bge": "ours: + bge reranker (before)",
        "ours_gte": "ours: + gte reranker (today)"}
# The rule (docs/task1_adaptive_fusion.md, fixed before the run): A beats B only if, on the reworded + no-name questions, hit@1 is
# at least 5 points higher (exact McNemar p < 0.05) and on the original questions hit@1 is not more than 2 points lower.
RULE = {"min_gain": 0.05, "p": 0.05, "orig_max_drop": 0.02}
GRID = {"T": [1.2, 1.4, 1.6, 1.8, 2.0, 2.5], "w_low": [0.5, 1.0], "w_high": [3.0, 5.0]}  # the notebook's own grid


def rank_of(stories: list, gold: int) -> int:
    return stories.index(gold) + 1 if gold in stories else 999


def first_appearance(chunk_ids: list[str], story_of: dict) -> list[int]:
    """Chunks in rank order -> stories in the order their best chunk appears (the story-level list of our pipeline)."""
    seen, out = set(), []
    for c in chunk_ids:
        s = story_of[c]
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def query_vectors(ix: SearchIndex, questions: list[dict], cache: Path) -> dict:
    """One normalized query vector per question (the index's own encoder and instruction); cached by qid."""
    vecs: dict = {}
    if cache.exists():
        d = np.load(cache)
        vecs = dict(zip(d["qids"].tolist(), d["vecs"]))
    todo = [q for q in questions if q["qid"] not in vecs]
    t = time.perf_counter()
    for n, q in enumerate(todo, 1):
        vecs[q["qid"]] = ix.embed_query(q["question"])
        if n % 50 == 0 or n == len(todo):
            print(f"  query vectors {n}/{len(todo)} ({time.perf_counter() - t:.0f} s)", flush=True)
    if todo:
        np.savez(cache, qids=np.array(list(vecs)), vecs=np.stack(list(vecs.values())))
    return vecs


def our_lists(story_of: dict, qids: list[str]) -> dict:
    """Our pipeline as story lists, from the retrieval runs already saved (hybrid pool; + bge; + gte). {} if not found."""
    out: dict = {}
    for _, d in SAVED.items():
        p = Path(d)
        if not (p / "retrieval_scores.jsonl").exists():
            continue
        recs = {r["qid"]: r for r in sr.read_jsonl(p / "retrieval_scores.jsonl")}
        gte = ar.load_scores(p, [GTE]) if (p / f"reranker_scores_{GTE}.jsonl").exists() else {}
        for qid in qids:
            r = recs.get(qid)
            if r is None:
                continue
            ids = [c for c in ar.pool_ids(r) if c in story_of]
            bs = ar.baseline_scores(r)
            lists = {"ours_hybrid": first_appearance(ids, story_of),
                     "ours_bge": first_appearance(sorted(ids, key=lambda c: -bs[c]), story_of)}
            if qid in gte.get(GTE, {}):
                g = gte[GTE][qid]["scores"]
                lists["ours_gte"] = first_appearance(sorted(ids, key=lambda c: -g[c]), story_of)
            out[qid] = lists
    return out


# --------------------------------------------------------------------------- #
def rate(rows: list[dict], variant: str, k: int) -> float | None:
    xs = [r["ranks"][variant] <= k for r in rows if variant in r["ranks"]]
    return sum(xs) / len(xs) if xs else None


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def pts(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:+.1f}"


def fp(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}".rstrip("0").rstrip(".")


def paired(rows: list[dict], a: str, b: str, k: int) -> dict | None:
    rs = [r for r in rows if a in r["ranks"] and b in r["ranks"]]
    if not rs:
        return None
    x, y = [r["ranks"][a] <= k for r in rs], [r["ranks"][b] <= k for r in rs]
    m = ah.mcnemar(y, x)  # "first" = b only, "second" = a only
    return {"n": len(rs), "a": sum(x) / len(rs), "b": sum(y) / len(rs), "delta": (sum(x) - sum(y)) / len(rs),
            "a_only": m["second_only"], "b_only": m["first_only"], "p": m["p"]}


def verdict(rows: list[dict], a: str, b: str) -> dict:
    """Does A beat B by the rule? (hit@1: hard +5 points with p < 0.05; original at most -2)"""
    hard = paired([r for r in rows if r["type"] in ("reworded", "no_name")], a, b, 1)
    orig = paired([r for r in rows if r["type"] == "original"], a, b, 1)
    if hard is None or orig is None:
        return {"computed": False}
    ok = hard["delta"] >= RULE["min_gain"] and hard["p"] < RULE["p"] and orig["delta"] >= -RULE["orig_max_drop"]
    return {"computed": True, "hard": hard, "orig": orig, "beats": ok}


def macro_objective(rows: list[dict], T: float, w_low: float, w_high: float) -> float:
    """The notebook's tuning objective: mean over question types of (hit@1 + hit@5) / 2, for one setting."""
    per = collections.defaultdict(list)
    for r in rows:
        fused, _ = AdaptiveFusion.fuse(r["bm25"], r["dense"], r["conf"], T, w_low, w_high)
        rk = rank_of(fused, r["gold"])
        per[r["type"]].append(((rk == 1) + (rk <= 5)) / 2)
    return float(np.mean([np.mean(v) for v in per.values()])) if per else float("nan")


def tune(rows: list[dict]) -> dict:
    """The notebook's honest tuning: grid search on one half of the stories, report on the other half (here: our 61 selection pairs
    / our 45 held-out pairs, which share no paragraph)."""
    tune_rows = [r for r in rows if r["split"] == "selection"]
    eval_rows = [r for r in rows if r["split"] == "held-out"]
    if not tune_rows or not eval_rows:
        return {"computed": False}
    grid = [{"T": T, "w_low": wl, "w_high": wh, "objective": macro_objective(tune_rows, T, wl, wh)}
            for T, wl, wh in itertools.product(GRID["T"], GRID["w_low"], GRID["w_high"])]
    grid.sort(key=lambda g: -g["objective"])
    best = grid[0]
    settings = {"notebook settings": SETTINGS, "tuned on our 61 pairs": {k: best[k] for k in ("T", "w_low", "w_high")},
                "fixed weight 1": {"T": float("inf"), "w_low": 1.0, "w_high": 1.0},
                "fixed weight 5": {"T": float("inf"), "w_low": 5.0, "w_high": 5.0}}
    result = {}
    for name, s in settings.items():
        ranks = [rank_of(AdaptiveFusion.fuse(r["bm25"], r["dense"], r["conf"], **s)[0], r["gold"]) for r in eval_rows]
        by = {}
        for t in TYPES:
            rk = [x for x, r in zip(ranks, eval_rows) if r["type"] == t]
            by[t] = {"hit1": float(np.mean([x == 1 for x in rk])), "hit5": float(np.mean([x <= 5 for x in rk]))} if rk else None
        result[name] = {"settings": s, "by_type": by}
    return {"computed": True, "best": best, "top5": grid[:5], "held_out": result, "n_tune": len(tune_rows), "n_eval": len(eval_rows)}


# --------------------------------------------------------------------------- #
def render(rows: list[dict], res: dict) -> str:
    hard = [r for r in rows if r["type"] in ("reworded", "no_name")]
    L = ["# Retrieval approach of the notebook `task1_organized`, tested on our questions\n",
         f"{len(rows)} questions = {sum(r['type'] == 'original' for r in rows)} original + {sum(r['type'] == 'reworded' for r in rows)} reworded + "
         f"{sum(r['type'] == 'no_name' for r in rows)} no-name phrasings of the same paragraphs. Nothing was re-chunked or re-embedded. "
         "hit@1 = the right STORY is first, hit@5 = it is among the first five (the approach finds stories, not passages).\n",
         "## Verdict by the rule fixed before the run\n"]
    for key, text in (("vs_ours_gte", "Is the notebook's approach better than today's pipeline (hybrid + gte reranker)?"),
                      ("vs_fixed1", "Does adaptive weighting beat equal weights (the notebook's own baseline) on our questions?")):
        v = res["verdicts"][key]
        if not v["computed"]:
            L.append(f"- {text} **not computed** (the saved results of our pipeline were not found).")
            continue
        L.append(f"- {text} **{'YES' if v['beats'] else 'NO'}**: reworded + no name, hit@1 {pct(v['hard']['b'])} → {pct(v['hard']['a'])} "
                 f"({pts(v['hard']['delta'])} points, p = {fp(v['hard']['p'])}); original {pct(v['orig']['b'])} → {pct(v['orig']['a'])} ({pts(v['orig']['delta'])} points). "
                 f"Needed: +{100 * RULE['min_gain']:.0f} points on the hard questions with p < {RULE['p']}, and at most -{100 * RULE['orig_max_drop']:.0f} on the original ones.")
    L += ["", "## hit@1 / hit@5 by question type\n",
          "| Variant | original | reworded | no name | reworded + no name |", "|---|---|---|---|---|"]
    for v in VARIANTS:
        if not any(v in r["ranks"] for r in rows):
            continue
        cells = []
        for t in ("original", "reworded", "no_name", "hard"):
            sub = hard if t == "hard" else [r for r in rows if r["type"] == t]
            cells.append(f"{pct(rate(sub, v, 1))} / {pct(rate(sub, v, 5))}")
        L.append(f"| {NAME[v]} | " + " | ".join(cells) + " |")
    L += ["", "## Paired comparisons (reworded + no name / original), hit@1 and hit@5\n",
          "| A against B | n | hit@1, B → A | A only / B only | p | hit@5, B → A | A only / B only | p |", "|---|---|---|---|---|---|---|---|"]
    for a, b in (("adaptive", "ours_gte"), ("adaptive", "ours_bge"), ("adaptive", "ours_hybrid"), ("adaptive", "fixed1"), ("adaptive", "fixed5"),
                 ("adaptive", "dense"), ("ours_gte", "ours_hybrid")):
        for label, sub in (("hard", hard), ("original", [r for r in rows if r["type"] == "original"])):
            p1, p5 = paired(sub, a, b, 1), paired(sub, a, b, 5)
            if p1 is None:
                continue
            L.append(f"| {NAME[a]} vs {NAME[b]} ({label}) | {p1['n']} | {pct(p1['b'])} → {pct(p1['a'])} | {p1['a_only']} / {p1['b_only']} | {fp(p1['p'])} | "
                     f"{pct(p5['b'])} → {pct(p5['a'])} | {p5['a_only']} / {p5['b_only']} | {fp(p5['p'])} |")
    L += ["", "## The 61 pairs the reranker was chosen on vs the 45 held-out pairs: hit@1 (reworded + no name)\n",
          "| Variant | selection | held-out |", "|---|---|---|"]
    for v in ("adaptive", "fixed1", "ours_hybrid", "ours_bge", "ours_gte"):
        if any(v in r["ranks"] for r in rows):
            L.append(f"| {NAME[v]} | {pct(rate([r for r in hard if r['split'] == 'selection'], v, 1))} | {pct(rate([r for r in hard if r['split'] == 'held-out'], v, 1))} |")
    conf = collections.defaultdict(list)
    for r in rows:
        conf[r["type"]].append(r["conf"])
    L += ["", "## How often BM25 is confident (the dial of the approach)\n",
          f"Confidence = best story score / second-best; at least {SETTINGS['T']} means the dense list gets weight {SETTINGS['w_low']}, otherwise {SETTINGS['w_high']}. "
          "The notebook's medians on its own questions: original named 1.89, unnamed 1.59, thematic 1.41, paraphrased about 1.1.\n",
          "| Question type | median confidence | share with BM25 trusted |", "|---|---|---|"]
    for t in TYPES:
        if conf[t]:
            L.append(f"| {LABEL[t]} | {statistics.median(conf[t]):.2f} | {pct(np.mean([c >= SETTINGS['T'] for c in conf[t]]))} |")
    tu = res["tuning"]
    L += ["", "## The notebook's tuning, redone on our data (grid on the 61 selection pairs, report on the 45 held-out pairs)\n"]
    if tu["computed"]:
        b = tu["best"]
        L.append(f"Best on the selection pairs: T = {b['T']}, w_low = {b['w_low']}, w_high = {b['w_high']} (objective {100 * b['objective']:.1f}). "
                 f"The notebook's own values were T = {SETTINGS['T']}, w_low = {SETTINGS['w_low']}, w_high = {SETTINGS['w_high']}.\n")
        L += ["| Setting, on the 45 held-out pairs | original hit@1 / hit@5 | reworded | no name |", "|---|---|---|---|"]
        for name, v in tu["held_out"].items():
            cells = [f"{pct(v['by_type'][t]['hit1'])} / {pct(v['by_type'][t]['hit5'])}" if v["by_type"][t] else "—" for t in TYPES]
            L.append(f"| {name} | " + " | ".join(cells) + " |")
    else:
        L.append("Not computed (needs both the selection and the held-out questions).")
    L += ["", "## Speed (this machine)\n",
          f"The approach itself (BM25 over all chunks + dense scores + fusion, without embedding the question): median "
          f"{res['ms_median']:.0f} ms per question (p95 {res['ms_p95']:.0f} ms)."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--out-dir", default="artifacts/eval/adaptive")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out_dir = Path(args.out_dir) / ("smoke" if args.limit else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    questions = [q for q in sa.build_questions(args.seed) if q["question_type"] in TYPES]  # the paired items; no false-premise
    if args.limit:
        questions = questions[:args.limit]
    print(f"{len(questions)} questions ({collections.Counter(q['question_type'] for q in questions)})", flush=True)

    ix = SearchIndex(args.index)
    rows_db = {r["chunk_id"]: (r["story_id"], r["embed_text"]) for r in ix.db.execute("SELECT chunk_id, story_id, embed_text FROM chunks")}
    story_of = {c: s for c, (s, _) in rows_db.items()}
    t = time.perf_counter()
    approach = AdaptiveFusion([rows_db[c][1] for c in ix.chunk_ids], [rows_db[c][0] for c in ix.chunk_ids], ix.chunk_vectors)
    print(f"BM25 index over {len(ix.chunk_ids)} of our chunks built in {time.perf_counter() - t:.1f} s", flush=True)
    vecs = query_vectors(ix, questions, out_dir / "query_vectors.npz")
    ours = our_lists(story_of, [q["qid"] for q in questions])
    print(f"our pipeline's saved results found for {len(ours)} of {len(questions)} questions", flush=True)

    rows, ms = [], []
    for n, q in enumerate(questions, 1):
        t = time.perf_counter()
        bm25_stories, conf = approach.bm25_run(q["question"])
        dense_stories = approach.dense_run(vecs[q["qid"]])
        lists = {"bm25": bm25_stories, "dense": dense_stories}
        for w in FIXED:
            lists[f"fixed{w}"] = rrf_fuse_weighted([bm25_stories, dense_stories], [1, w])
        lists["adaptive"], weight = AdaptiveFusion.fuse(bm25_stories, dense_stories, conf)
        ms.append((time.perf_counter() - t) * 1000)
        lists.update({k: v for k, v in ours.get(q["qid"], {}).items()})
        gold = int(q["story_id"])
        rows.append({"qid": q["qid"], "type": q["question_type"], "split": q["split"], "pair_id": q.get("pair_id") or q["qid"], "gold": gold,
                     "conf": conf, "weight": weight, "bm25": bm25_stories, "dense": dense_stories,
                     "ranks": {k: rank_of(v, gold) for k, v in lists.items()},
                     "top5": {k: [int(s) for s in lists[k][:5]] for k in ("adaptive", "ours_gte") if k in lists}})
        if n % 50 == 0 or n == len(questions):
            print(f"  [{n}/{len(questions)}] adaptive hit@1 so far {rate(rows, 'adaptive', 1):.0%}", flush=True)

    res = {"verdicts": {"vs_ours_gte": verdict(rows, "adaptive", "ours_gte"), "vs_fixed1": verdict(rows, "adaptive", "fixed1")},
           "tuning": tune(rows), "ms_median": statistics.median(ms), "ms_p95": sorted(ms)[min(len(ms) - 1, int(0.95 * len(ms)))]}
    md = render(rows, res)
    (out_dir / "adaptive_analysis.md").write_text(md, encoding="utf-8", newline="\n")
    (out_dir / "adaptive_analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    with open(out_dir / "adaptive_scores.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({k: (v if k not in ("bm25", "dense") else v[:10]) for k, v in r.items()}, ensure_ascii=False) + "\n")
    (out_dir / "adaptive_run_info.json").write_text(json.dumps(
        {"args": vars(args), "n_questions": len(rows), "settings": SETTINGS, "rule": RULE, "wall_s": round(time.perf_counter() - t_start, 1),
         "hardware": sr.hardware()}, indent=1, default=str), encoding="utf-8")
    print("\n" + md)
    print(f"written: {out_dir}")


if __name__ == "__main__":
    main()
