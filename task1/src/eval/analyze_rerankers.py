#!/usr/bin/env python3
"""
analyze_rerankers.py — Task 1 experiment: do stronger rerankers order the saved candidates better?
================================================================================================

Reads the scores written by score_rerankers.py (one file per reranker) and the saved candidate pools of the
story-level run (`story_level_scores.jsonl`, where bge-reranker-base's own scores for the same candidates are).
Needs no model. Design and adoption rule: docs/task1_reranker_test.md, fixed BEFORE the run:

    A candidate is adopted for Task 1 (GPU) only if, on the 61 paired items and on today's candidate pool,
      * hard questions (reworded + no-name pooled, 122 paired outcomes): recall@5 rises >= 10 points over
        bge-reranker-base with exact McNemar p < 0.05 / (number of candidates), AND
      * original questions lose <= 2 points of recall@5.
    Several pass: larger pooled gain, a tie goes to the faster one.

Usage:  python src/eval/analyze_rerankers.py      # writes reranker_analysis.md + .json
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

SETS = sr.SETS
LABEL = {"original": "original", "reworded": "reworded", "no_name": "no name"}
BASE = "bge-reranker-base (today)"
UNION_K = 3  # candidates also include the chunks of the top-3 stories of the story-level run (exploratory ceiling)
RULE_GAIN, RULE_ALPHA, RULE_DROP = 0.10, 0.05, 0.02


def pool_ids(rec: dict) -> list[str]:
    return [p[0] for p in rec["pool"]]


def candidates(rec: dict) -> tuple[list[str], int]:
    """Today's pool first, then the chunks the story-level run added (top-3 stories); n_pool marks the split."""
    pool = pool_ids(rec)
    have = set(pool)
    extra = [cid for cid, _prob, rank in rec.get("stage2", []) if rank < UNION_K and cid not in have]  # none in a plain run
    return pool + extra, len(pool)


def baseline_scores(rec: dict) -> dict[str, float]:
    s = {cid: prob for cid, _rrf, prob, _how in rec["pool"]}
    for cid, prob, rank in rec.get("stage2", []):
        if rank < UNION_K:
            s.setdefault(cid, prob)
    return s


def load_scores(out_dir: Path, names: list[str], tag: str = "") -> dict[str, dict[str, dict]]:
    """name -> qid -> {"scores": {chunk: score}, "ms": .., "n": ..}"""
    res: dict[str, dict[str, dict]] = {}
    for n in names:
        p = out_dir / f"reranker_scores_{n}{tag}.jsonl"
        if p.exists():
            res[n] = {r["qid"]: {"scores": dict(zip(r["cands"], r["scores"])), "ms": r["ms"], "n": len(r["cands"]),
                                 "warm": r.get("warm", True)} for r in sr.read_jsonl(p)}
    return res


def ranked(ix: ah.Index, scores: dict[str, float], ids: list[str]) -> list[str]:
    return [c for c in sorted(ids, key=lambda c: -scores[c]) if c in ix.spans]


def hit(ix: ah.Index, rec: dict, ids: list[str], k: int) -> bool:
    return any(ix.covers(c, rec) for c in ids[:k])


def margin(ix: ah.Index, scores: dict[str, float], ids: list[str]) -> float:
    """Logit gap between the best chunk and the best chunk of another story (probabilities in, logits compared)."""
    sc = sorted(((scores[c], ix.spans[c][0]) for c in ids if c in ix.spans), reverse=True)
    if not sc:
        return 0.0
    others = [s for s, st in sc if st != sc[0][1]]
    return ah.logit(sc[0][0]) - (ah.logit(others[0]) if others else -12.0)


# --------------------------------------------------------------------------- #
def analyse(records: list[dict], ix: ah.Index, scored: dict[str, dict[str, dict]], info: dict | None = None) -> dict:
    cands = list(scored)
    if scored:  # only questions every reranker has scored (a pools file may hold more)
        have = set.intersection(*(set(d) for d in scored.values()))
        records = [r for r in records if r["qid"] in have]
    names = [BASE] + cands
    sc = {BASE: {r["qid"]: {"scores": baseline_scores(r)} for r in records}}
    sc.update(scored)
    paired = sorted(sr.paired_ids(records))
    by = {s: {r["pair_id"]: r for r in records if r["set"] == s} for s in SETS}
    rows = {s: [by[s][p] for p in paired] for s in SETS}
    res: dict = {"paired_items": len(paired), "candidates": cands, "alpha": RULE_ALPHA / max(len(cands), 1)}

    # ---- ranking by every scorer over today's pool ------------------------------------------------
    order = {n: {r["qid"]: ranked(ix, sc[n][r["qid"]]["scores"], pool_ids(r)) for r in records} for n in names}
    hits = {(n, s, k): [hit(ix, r, order[n][r["qid"]], k) for r in rows[s]] for n in names for s in SETS for k in (1, 3, 5)}
    res["recall"] = {f"{n}/{s}/@{k}": {"recall": round(sum(h) / len(h), 3), "ci95": ah.wilson(sum(h), len(h))}
                     for (n, s, k), h in hits.items()}

    # ---- the pre-registered decision --------------------------------------------------------------
    dec = {}
    a_pool = hits[BASE, "reworded", 5] + hits[BASE, "no_name", 5]
    for n in cands:
        b_pool = hits[n, "reworded", 5] + hits[n, "no_name", 5]
        t = ah.mcnemar(a_pool, b_pool)
        gain = (sum(b_pool) - sum(a_pool)) / len(a_pool)
        drop = (sum(hits[BASE, "original", 5]) - sum(hits[n, "original", 5])) / len(rows["original"])
        per = {s: ah.mcnemar(hits[BASE, s, 5], hits[n, s, 5]) for s in SETS}
        ms = [v["ms"] / v["n"] for v in scored[n].values() if v.get("warm", True)]
        dec[n] = {"pooled_hard_gain": round(gain, 3), "pooled_p": t["p"], "base_only": t["first_only"], "new_only": t["second_only"],
                  "original_drop": round(drop, 3), "per_phrasing_tests": per,
                  "ms_per_passage": round(statistics.median(ms), 2) if ms else None,
                  "adopt": bool(gain >= RULE_GAIN and t["p"] < res["alpha"] and t["second_only"] > t["first_only"] and drop <= RULE_DROP)}
    passing = [n for n in cands if dec[n]["adopt"]]
    res["decision"] = dec
    res["winner"] = (sorted(passing, key=lambda n: (-dec[n]["pooled_hard_gain"], dec[n]["ms_per_passage"] or 0))[0] if passing else None)

    # ---- is the gold passage in the prompt? (today's rule and the CPU rule) -----------------------------
    pr = {}
    for n in names:
        for k in (4, 2):
            out = {}
            for s in SETS:
                o = []
                for r in rows[s]:
                    ctx = ix.window(order[n][r["qid"]][:k], 1)
                    o.append((any(ix.covers(c, r) for c in ctx), sum(ix.tok[c] for c in ctx)))
                out[s] = {"gold_in_prompt": round(sum(h for h, _ in o) / len(o), 3), "median_tokens": statistics.median(t for _, t in o)}
            pr[f"{n}, top {k} ± 1"] = out
    res["prompt"] = pr

    # ---- exploratory: today's pool plus the story-level run's chunks (a higher ceiling) -----------------
    uni = {}
    for n in (names if any(r.get("stage2") for r in records) else []):  # needs the story-level run's extra chunks
        for s in SETS:
            h5, have = [], []
            for r in rows[s]:
                ids, _ = candidates(r)
                if n != BASE and not all(c in sc[n][r["qid"]]["scores"] for c in ids):
                    continue
                o = ranked(ix, sc[n][r["qid"]]["scores"], ids)
                h5.append(hit(ix, r, o, 5))
                have.append(any(ix.covers(c, r) for c in ids))
            if h5:
                uni[f"{n}/{s}"] = {"recall@5": round(sum(h5) / len(h5), 3), "gold_in_candidates": round(sum(have) / len(have), 3), "n": len(h5)}
    res["union"] = uni

    # ---- false-premise questions and the score-gap gate -----------------------------------------------
    fp = [r for r in records if r["set"] == "false_premise"]
    gate, fpr = {}, {}
    for n in names:
        top = lambda r, n=n: max(sc[n][r["qid"]]["scores"][c] for c in pool_ids(r))  # noqa: E731
        if fp:  # the confirmation set has no false-premise questions
            fpr[n] = {"n": len(fp), "median_top_false_premise": round(statistics.median(top(r) for r in fp), 3),
                      **{f"auroc_{s}_vs_false_premise": sr.auroc([top(r) for r in rows[s]], [top(r) for r in fp]) for s in SETS}}
        gate[n] = {}
        for s in SETS:
            ids = [pool_ids(r) for r in rows[s]]
            ok = [(ix.spans[order[n][r["qid"]][0]][0] == r["story_id"]) if order[n][r["qid"]] else False for r in rows[s]]
            mg = [margin(ix, sc[n][r["qid"]]["scores"], i) for r, i in zip(rows[s], ids)]
            fired = [o for m, o in zip(mg, ok) if m >= 2]
            gate[n][s] = {"top1_story_right": round(sum(ok) / len(ok), 3),
                          "gap>=2": {"fires": round(len(fired) / len(ok), 3), "precision": round(sum(fired) / len(fired), 3) if fired else None, "n": len(fired)}}
    res["false_premise"], res["gate"] = fpr, gate

    # ---- cost ---------------------------------------------------------------------------------------------
    res["cost"] = {n: {"ms_per_passage": dec[n]["ms_per_passage"], "ms_per_54_passages": (round(dec[n]["ms_per_passage"] * 54) if dec[n]["ms_per_passage"] else None),
                       "peak_vram_gb": (info or {}).get("rerankers", {}).get(n, {}).get("peak_vram_gb")} for n in cands}
    return res


# --------------------------------------------------------------------------- #
def headline(res: dict) -> str:
    names = [BASE] + res["candidates"]
    L = [f"\nRERANKER TEST — {res['paired_items']} paired items, today's candidate pool", "", "recall@5 of the gold passage:",
         "| reranker | original | reworded | no name | hard pooled gain | p | orig. drop | verdict |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = res["recall"]
        cells = [f"{r[f'{n}/{s}/@5']['recall']:.2f}" for s in SETS]
        if n == BASE:
            L.append(f"| {n} | " + " | ".join(cells) + " | - | - | - | - |")
        else:
            d = res["decision"][n]
            L.append(f"| {n} | " + " | ".join(cells) + f" | {d['pooled_hard_gain']:+.3f} | {d['pooled_p']:.4f} | {d['original_drop']:+.3f} | "
                     f"{'**ADOPT**' if d['adopt'] else 'reject'} |")
    L += ["", f"Rule (fixed before the run): pooled hard gain >= +0.10 with p < {res['alpha']:.4f}, original drop <= 0.02. "
          + (f"Winner: **{res['winner']}**." if res["winner"] else "No candidate passes: **REJECT**.")]
    return "\n".join(L)


def smoke_summary(records: list[dict], ix: ah.Index, scored: dict[str, dict[str, dict]]) -> str:
    names = [BASE] + list(scored)
    L = ["", "smoke test (too few questions for the paired analysis): rank of the gold passage in today's pool, per reranker", "",
         "| qid | set | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for r in records:
        if r["gold_paragraph"] is None or any(r["qid"] not in scored[n] for n in scored):
            continue
        cells = []
        for n in names:
            s = baseline_scores(r) if n == BASE else scored[n][r["qid"]]["scores"]
            o = ranked(ix, s, pool_ids(r))
            pos = next((i + 1 for i, c in enumerate(o) if ix.covers(c, r)), None)
            cells.append(str(pos) if pos else "not in pool")
        L.append(f"| {r['qid']} | {r['set']} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def render(res: dict, info: dict | None) -> str:
    L = ["# Reranker test — results (analysis of the saved scores)", ""]
    if info:
        L.append(f"- Run: {info['hardware'].get('gpu')}, {info['wall_s_this_run']:.0f} s this run; "
                 + "; ".join(f"{n}: load {v.get('load_s')} s, peak VRAM {v.get('peak_vram_gb')} GB" for n, v in info["rerankers"].items()))
    L += [f"- Paired population: {res['paired_items']} items. Rule fixed before the run (docs/task1_reranker_test.md).", ""]
    L.append(headline(res).split("\n", 1)[1])
    names = [BASE] + res["candidates"]
    L += ["", "## Recall@1 / @3 / @5 with 95% intervals (today's pool)", "", "| reranker | phrasing | recall@1 | recall@3 | recall@5 |", "|---|---|---|---|---|"]
    for n in names:
        for s in SETS:
            c = [f"{res['recall'][f'{n}/{s}/@{k}']['recall']:.2f} [{res['recall'][f'{n}/{s}/@{k}']['ci95'][0]:.2f}-{res['recall'][f'{n}/{s}/@{k}']['ci95'][1]:.2f}]" for k in (1, 3, 5)]
            L.append(f"| {n} | {LABEL[s]} | " + " | ".join(c) + " |")
    L += ["", "## Each candidate against today's reranker, recall@5 (exact McNemar; today only / candidate only)", "",
          "| candidate | phrasing | today only | candidate only | p |", "|---|---|---|---|---|"]
    for n in res["candidates"]:
        for s in SETS:
            t = res["decision"][n]["per_phrasing_tests"][s]
            L.append(f"| {n} | {LABEL[s]} | {t['first_only']} | {t['second_only']} | {t['p']:.4f} |")
    L += ["", "## Is the gold passage in the prompt? (share / median tokens)", "", "| reranker, rule | " + " | ".join(LABEL[s] for s in SETS) + " |", "|---|---|---|---|"]
    for n, d in res["prompt"].items():
        L.append(f"| {n} | " + " | ".join(f"{100 * d[s]['gold_in_prompt']:.0f}% / {d[s]['median_tokens']:.0f}" for s in SETS) + " |")
    if res["union"]:
        L += ["", "## Exploratory: today's pool plus the story-level run's chunks (higher ceiling)", "",
              "| reranker | phrasing | gold in candidates | recall@5 |", "|---|---|---|---|"]
        for k, v in res["union"].items():
            n, s = k.rsplit("/", 1)
            L.append(f"| {n} | {LABEL[s]} | {v['gold_in_candidates']:.2f} | {v['recall@5']:.2f} |")
    if res["false_premise"]:
        L += ["", "## False-premise questions: can the top score tell them from answerable ones? (AUROC, 0.5 = no)", "",
              "| reranker | median top score, false premise | vs original | vs reworded | vs no name |", "|---|---|---|---|---|"]
        for n, f in res["false_premise"].items():
            L.append(f"| {n} | {f['median_top_false_premise']} | " + " | ".join(str(f[f'auroc_{s}_vs_false_premise']) for s in SETS) + " |")
    L += ["", "## The score-gap gate (gap >= 2 in logits): fires / precision of the top story", "", "| reranker | " + " | ".join(LABEL[s] for s in SETS) + " |", "|---|---|---|---|"]
    for n, g in res["gate"].items():
        cells = [f"{100 * g[s]['gap>=2']['fires']:.0f}% / " + ("-" if g[s]['gap>=2']['precision'] is None else f"{100 * g[s]['gap>=2']['precision']:.0f}%") for s in SETS]
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "## Cost on the T4 (reranker only)", "", "| reranker | ms per passage | per 54-passage pool | peak VRAM GB |", "|---|---|---|---|"]
    for n, c in res["cost"].items():
        L.append(f"| {n} | {c['ms_per_passage']} | {c['ms_per_54_passages']} | {c['peak_vram_gb']} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", default="artifacts/eval/hard_set/story_level_scores.jsonl")
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--out-dir", default="artifacts/eval/hard_set")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out_dir = Path(args.out_dir)
    files = [f for f in sorted(out_dir.glob(f"reranker_scores_*{args.tag}.jsonl")) if args.tag or not f.stem.endswith("_smoke")]
    names = [f.stem[len("reranker_scores_"):len(f.stem) - len(args.tag)] if args.tag else f.stem[len("reranker_scores_"):] for f in files]
    records = sr.read_jsonl(args.pools)
    info_path = out_dir / f"reranker_run_info{args.tag}.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else None
    res = analyse(records, ah.Index(args.index), load_scores(out_dir, names, args.tag), info)
    (out_dir / f"reranker_analysis{args.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    md = render(res, info)
    (out_dir / f"reranker_analysis{args.tag}.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)


if __name__ == "__main__":
    main()
