#!/usr/bin/env python3
"""
analyze_story_expansion.py — apply the rule of docs/task1_story_expansion.md to the saved scores (no GPU, no model)
===================================================================================================================

Reads `expansion_scores.jsonl` (score_story_expansion.py): for each question today's pool scored by gte, plus the chunks of the stories that
gte likes best (E) and of the adaptive search's best stories (A), all scored by gte. From these scores alone it builds every arm:

    T      today: the pool, ranked by gte (the control)
    E1..5  the pool + ALL chunks of gte's best 1..5 stories, ranked by gte          (E3 is the primary arm)
    A3..10 the pool + ALL chunks of the adaptive search's best 3..10 stories, ranked by gte   (A5 is the primary arm)
    E3+A5  both additions together                                                   (exploratory)

and applies the rule that was fixed before the run (an arm beats T only if ALL hold):
    1. recall@5 on the reworded + no-name questions is at least 5 points higher than T's,
    2. exact McNemar p < 0.025 (two primary arms share 0.05) with more arm-only than T-only questions,
    3. recall@5 on the original questions is not more than 2 points lower,
    4. the gain is positive in each split on its own (61 selection pairs, 45 held-out pairs).
The run counts only if the integrity conditions hold (every question scored; the control reproduces the earlier gte run; the adaptive
search reproduces its earlier report).

Usage
-----
    python src/eval/analyze_story_expansion.py                               # artifacts/eval/expansion/expansion_scores.jsonl
    python src/eval/analyze_story_expansion.py --scores artifacts/eval/expansion/smoke/expansion_scores.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "retrieval"), str(SRC / "eval")]
import analyze_hard_set as ah  # noqa: E402
import analyze_rerankers as ar  # noqa: E402
import score_retrieval as sr  # noqa: E402
from story_expansion import chunks_by_story, new_chunks, ranked, story_order  # noqa: E402

GTE = "gte-reranker-modernbert-base"
SAVED = {"selection": "artifacts/eval/hard_set", "held-out": "artifacts/eval/hard_set_heldout"}  # the earlier gte run, for the integrity check
TYPES = ("original", "reworded", "no_name")
HARD = ("reworded", "no_name")
LABEL = {"original": "original", "reworded": "reworded", "no_name": "no name", "hard": "reworded + no name"}
# arm -> (M, K): M = stories taken from gte's ranking of today's pool (story expansion), K = stories taken from the adaptive search
ARMS = {"T": (0, 0), "E1": (1, 0), "E2": (2, 0), "E3": (3, 0), "E5": (5, 0), "A3": (0, 3), "A5": (0, 5), "A10": (0, 10), "E3+A5": (3, 5)}
NAME = {"T": "T: today (pool → gte)", "E1": "E1: + all chunks of gte's best 1 story", "E2": "E2: + best 2 stories", "E3": "**E3: + best 3 stories** (primary)",
        "E5": "E5: + best 5 stories", "A3": "A3: + adaptive search's best 3 stories", "A5": "**A5: + adaptive search's best 5 stories** (primary)",
        "A10": "A10: + adaptive search's best 10 stories", "E3+A5": "E3 + A5 together"}
PRIMARY = ("E3", "A5")
RULE = {"min_gain": 0.05, "alpha": 0.025, "orig_max_drop": 0.02}
INTEGRITY_SAME_TOP5 = 0.95  # share of questions whose re-scored control top 5 equals the saved gte top 5
ADAPTIVE_EARLIER = {"original": (84, 96), "reworded": (55, 83), "no_name": (53, 76)}  # right story first / in the first five, % (docs/task1_adaptive_fusion.md)
ADAPTIVE_TOL = 1
FULL = 318


# --------------------------------------------------------------------------- #
def candidates(arm: str, rec: dict, spans, by_story) -> tuple[list[str], dict[str, float]]:
    """The candidate list of one arm for one question (the pool first, then the new chunks) and every score known for it."""
    m, k = ARMS[arm]
    pool_sc = dict(zip(rec["pool"], rec["pool_scores"]))
    stories = story_order(pool_sc, spans)[:m] + [int(s) for s in rec["a_stories"][:k]]
    cands = list(rec["pool"]) + new_chunks(rec["pool"], stories, by_story)
    sc = {**pool_sc, **dict(zip(rec["extra"], rec["extra_scores"]))}
    missing = [c for c in cands if c not in sc]
    if missing:
        raise ValueError(f"{rec['qid']}, arm {arm}: {len(missing)} candidates were never scored (was the run made with smaller E_MAX / A_MAX?)")
    return cands, sc


def evaluate(rows: list[dict], ix, by_story) -> dict[str, dict[str, dict]]:
    """arm -> qid -> what happened: the hits, the stories, what the prompt would hold, how many chunks were scored."""
    res: dict[str, dict[str, dict]] = {a: {} for a in ARMS}
    for rec in rows:
        for arm in ARMS:
            cands, sc = candidates(arm, rec, ix.spans, by_story)
            order = [c for c in ranked(cands, sc) if c in ix.spans]  # appendix chunks never count
            stories: list[int] = []
            for c in order:
                s = ix.spans[c][0]
                if s not in stories:
                    stories.append(s)
            ctx4, ctx2 = ix.window(order[:4], 1), ix.window(order[:2], 1)
            res[arm][rec["qid"]] = {
                "hit1": any(ix.covers(c, rec) for c in order[:1]), "hit3": any(ix.covers(c, rec) for c in order[:3]),
                "hit5": any(ix.covers(c, rec) for c in order[:5]), "covered": any(ix.covers(c, rec) for c in cands),
                "story1": rec["story_id"] in stories[:1], "story5": rec["story_id"] in stories[:5],
                "prompt4": any(ix.covers(c, rec) for c in ctx4), "tok4": sum(ix.tok[c] for c in ctx4),
                "prompt2": any(ix.covers(c, rec) for c in ctx2), "tok2": sum(ix.tok[c] for c in ctx2),
                "n_cands": len(cands), "n_extra": len(cands) - len(rec["pool"]), "top5": order[:5]}
    return res


def rate(res, rows, arm: str, key: str, types) -> float | None:
    xs = [res[arm][r["qid"]][key] for r in rows if r["set"] in types]
    return sum(xs) / len(xs) if xs else None


def compare(res, rows, x: str, base: str, key: str = "hit5") -> dict:
    """Paired comparison of arm x against arm `base` on the hard questions and on the original ones (exact McNemar)."""
    out = {}
    for label, types in (("hard", HARD), ("original", ("original",))):
        sub = [r for r in rows if r["set"] in types]
        if not sub:
            continue
        a, b = [res[x][r["qid"]][key] for r in sub], [res[base][r["qid"]][key] for r in sub]
        m = ah.mcnemar(a, b)
        out[label] = {"n": len(sub), "x": sum(a) / len(a), "base": sum(b) / len(b), "x_hits": sum(a), "base_hits": sum(b),
                      "delta": (sum(a) - sum(b)) / len(a), "x_only": m["first_only"], "base_only": m["second_only"], "p": m["p"]}
    return out


def verdict(res, rows, arm: str, base: str = "T") -> dict:
    """Does `arm` beat `base` by the rule fixed before the run? (the four conditions of the module docstring)"""
    c = compare(res, rows, arm, base)
    if "hard" not in c or "original" not in c:
        return {"computed": False, "arm": arm, "base": base}
    by_split = {}
    for split in ("selection", "held-out"):
        sub = [r for r in rows if r["set"] in HARD and r["split"] == split]
        by_split[split] = ((sum(res[arm][r["qid"]]["hit5"] for r in sub) - sum(res[base][r["qid"]]["hit5"] for r in sub)) / len(sub)) if sub else None
    hard, orig = c["hard"], c["original"]
    conds = {"gain": round(hard["delta"], 9) >= RULE["min_gain"],
             "p": hard["p"] < RULE["alpha"] and hard["x_only"] > hard["base_only"],
             "original": round(-orig["delta"], 9) <= RULE["orig_max_drop"],
             "splits": all(v is not None and v > 0 for v in by_split.values())}
    return {"computed": True, "arm": arm, "base": base, "hard": hard, "original": orig, "by_split": by_split, "conditions": conds,
            "beats": all(conds.values())}


def integrity(rows: list[dict], res, ix, saved_gte: dict[str, dict], expected: int) -> dict:
    """The three conditions that make the run count (see the module docstring)."""
    out: dict = {"expected": expected, "scored": len(rows), "all_scored": len(rows) == expected}
    same = []
    for rec in rows:
        s = saved_gte.get(rec["qid"])
        if s is not None:
            old = ar.ranked(ix, s, [c for c in rec["pool"] if c in s])[:5]
            same.append(set(old) == set(res["T"][rec["qid"]]["top5"]))
    share = sum(same) / len(same) if same else None
    out["control"] = {"n": len(same), "share": share, "needed": INTEGRITY_SAME_TOP5,
                      "ok": share is not None and share >= INTEGRITY_SAME_TOP5, "checked": bool(same)}
    adaptive = {}
    for t in TYPES:
        sub = [r for r in rows if r["set"] == t]
        if sub:
            h1 = round(100 * sum(r["a_stories"][:1] == [r["story_id"]] for r in sub) / len(sub))
            h5 = round(100 * sum(r["story_id"] in r["a_stories"][:5] for r in sub) / len(sub))
            e1, e5 = ADAPTIVE_EARLIER[t]
            adaptive[t] = {"hit1": h1, "hit5": h5, "earlier": [e1, e5], "ok": abs(h1 - e1) <= ADAPTIVE_TOL and abs(h5 - e5) <= ADAPTIVE_TOL}
    checked = len(rows) == expected  # the earlier report covers all 318 questions; a partial run cannot be compared with it
    out["adaptive"] = {"by_type": adaptive, "checked": checked, "ok": checked and bool(adaptive) and all(v["ok"] for v in adaptive.values())}
    out["ok"] = bool(out["all_scored"] and out["control"]["ok"] and out["adaptive"]["ok"])
    return out


def decide(v_e: dict, v_a: dict, a_vs_e: dict) -> str:
    """What the rule says goes forward (docs/task1_story_expansion.md, 'What each outcome leads to')."""
    e, a = bool(v_e.get("beats")), bool(v_a.get("beats"))
    if e and a:
        return "A5" if a_vs_e.get("beats") else "E3"
    return "E3" if e else "A5" if a else "none"


def analyse(rows: list[dict], ix, saved_gte: dict[str, dict], expected: int = FULL) -> dict:
    by_story = chunks_by_story(ix.spans)
    res = evaluate(rows, ix, by_story)
    out: dict = {"n_questions": len(rows), "by_type": {t: sum(r["set"] == t for r in rows) for t in TYPES}}
    out["integrity"] = integrity(rows, res, ix, saved_gte, expected)
    out["verdicts"] = {a: verdict(res, rows, a) for a in PRIMARY}
    out["a_vs_e"] = verdict(res, rows, "A5", base="E3")
    out["goes_forward"] = decide(out["verdicts"]["E3"], out["verdicts"]["A5"], out["a_vs_e"])
    table: dict = {}
    for arm in ARMS:
        table[arm] = {}
        for label, types in (("original", ("original",)), ("reworded", ("reworded",)), ("no_name", ("no_name",)), ("hard", HARD)):
            sub = [r for r in rows if r["set"] in types]
            if not sub:
                continue
            q = [res[arm][r["qid"]] for r in sub]
            table[arm][label] = {"n": len(q), **{k: round(sum(x[k] for x in q) / len(q), 4) for k in
                                                ("hit1", "hit3", "hit5", "covered", "story1", "story5", "prompt4", "prompt2")},
                                 "tok4": statistics.median(x["tok4"] for x in q), "tok2": statistics.median(x["tok2"] for x in q),
                                 "extra_median": statistics.median(x["n_extra"] for x in q), "cands_median": statistics.median(x["n_cands"] for x in q)}
    out["table"] = table
    out["paired"] = {f"{a} vs {b}": compare(res, rows, a, b) for a, b in
                     (("E3", "T"), ("A5", "T"), ("E3+A5", "T"), ("A5", "E3"), ("E1", "T"), ("E2", "T"), ("E5", "T"), ("A3", "T"), ("A10", "T"))}
    out["splits"] = {arm: {s: rate(res, [r for r in rows if r["split"] == s], arm, "hit5", HARD) for s in ("selection", "held-out")} for arm in ARMS}
    warm = [r for r in rows if r.get("warm", True)]
    out["cost"] = {"ms_pool_median": statistics.median(r["ms_pool"] for r in warm) if warm else None,
                   "ms_extra_median": statistics.median(r["ms_extra"] for r in warm) if warm else None,
                   "pool_median": statistics.median(len(r["pool"]) for r in rows) if rows else None}
    out["adaptive_confident"] = {t: (round(sum(r["a_weight"] < 1 for r in rows if r["set"] == t) / max(1, sum(r["set"] == t for r in rows)), 3)) for t in TYPES}
    return out


# --------------------------------------------------------------------------- #
def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def pts(x) -> str:
    return "—" if x is None else f"{100 * x:+.1f}"


def fp(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}".rstrip("0").rstrip(".")


def pp(p: float) -> str:
    """p as it reads in a sentence: 'p < 0.0001' or 'p = 0.012'."""
    return f"p {fp(p)}" if p < 0.0001 else f"p = {fp(p)}"


def render(res: dict) -> str:
    n, t = res["n_questions"], res["integrity"]
    L = ["# Story expansion and the adaptive search with the gte reranker — results\n",
         f"{n} questions = {res['by_type']['original']} original + {res['by_type']['reworded']} reworded + {res['by_type']['no_name']} no-name phrasings of the same paragraphs "
         "(the paired items of the harder set). recall@5 = the right PASSAGE is among the first 5 chunks the reranker puts first. Design and rule: docs/task1_story_expansion.md.\n"]
    if n != t["expected"]:
        L.append(f"> **Partial run ({n} of {t['expected']} questions): a smoke test, not a result. The verdicts below do not count.**\n")
    L += ["## Integrity (all must hold, otherwise the run is void)\n",
          f"- every question scored: **{'yes' if t['all_scored'] else 'NO'}** ({t['scored']} of {t['expected']})"]
    c = t["control"]
    L.append(f"- the control reproduces the earlier gte run (re-scored pool, same top 5 for at least {pct(c['needed'])}): " +
             (f"**{'OK' if c['ok'] else 'FAILED'}** — {pct(c['share'])} of {c['n']} questions" if c["checked"] else "**not checked** (the saved gte scores were not found)"))
    a = t["adaptive"]
    if a["checked"]:
        cells = ", ".join(f"{LABEL[k]} {v['hit1']}% / {v['hit5']}% (earlier {v['earlier'][0]}% / {v['earlier'][1]}%)" for k, v in a["by_type"].items())
        L.append(f"- the adaptive search reproduces its earlier report (right story first / in the first five, within {ADAPTIVE_TOL} point): **{'OK' if a['ok'] else 'FAILED'}** — {cells}")
    else:
        L.append("- the adaptive search reproduces its earlier report: not checked (partial run)")
    L.append(f"- **integrity: {'OK' if t['ok'] else 'NOT MET — the run is void'}**\n")

    L += ["## Verdict by the rule fixed before the run\n",
          f"An arm beats T only if: recall@5 on the reworded + no-name questions is at least {100 * RULE['min_gain']:.0f} points higher, exact McNemar p < {RULE['alpha']}, "
          f"the original questions lose at most {100 * RULE['orig_max_drop']:.0f} points, and the gain is positive in both the selection and the held-out pairs.\n"]
    for arm in PRIMARY:
        v = res["verdicts"][arm]
        if not v["computed"]:
            L.append(f"- {NAME[arm]}: not computed.")
            continue
        h, o, s = v["hard"], v["original"], v["by_split"]
        ok = v["conditions"]
        L.append(f"- {NAME[arm]} — **{'YES, it beats T' if v['beats'] else 'NO'}**: reworded + no name, recall@5 {pct(h['base'])} → {pct(h['x'])} ({pts(h['delta'])} points, "
                 f"{pp(h['p'])}, arm only {h['x_only']} / T only {h['base_only']}); original {pct(o['base'])} → {pct(o['x'])} ({pts(o['delta'])} points); "
                 f"gain in selection {pts(s['selection'])}, held-out {pts(s['held-out'])}. Conditions: gain {'ok' if ok['gain'] else 'NO'}, p {'ok' if ok['p'] else 'NO'}, "
                 f"original {'ok' if ok['original'] else 'NO'}, both splits {'ok' if ok['splits'] else 'NO'}.")
    ae = res["a_vs_e"]
    if ae["computed"]:
        h = ae["hard"]
        L.append(f"- A5 against E3 directly (the same four conditions, E3 as the base): **{'A5 beats E3' if ae['beats'] else 'A5 does not beat E3'}** — "
                 f"reworded + no name {pct(h['base'])} → {pct(h['x'])} ({pts(h['delta'])} points, {pp(h['p'])}, A5 only {h['x_only']} / E3 only {h['base_only']}).")
    fwd = res["goes_forward"]
    L.append(f"\n**What the rule says goes forward: {'nothing (both rejected, recorded as tested)' if fwd == 'none' else 'E3, story expansion' if fwd == 'E3' else 'A5, the adaptive search + gte'}**"
             + ("" if t["ok"] and n == t["expected"] else " *(void: the integrity conditions are not met or the run is partial)*") + "\n")

    def grid(title: str, cell, note: str = "") -> None:
        L.extend(["", f"## {title}\n"] + ([note + "\n"] if note else []) +
                 ["| Arm | original | reworded | no name | reworded + no name |", "|---|---|---|---|---|"])
        for arm in ARMS:
            L.append(f"| {NAME[arm]} | " + " | ".join(cell(res["table"][arm].get(k)) for k in ("original", "reworded", "no_name", "hard")) + " |")

    grid("recall@5 (the decision measure)", lambda v: pct(v["hit5"]) if v else "—")
    grid("recall@1 / recall@3", lambda v: f"{pct(v['hit1'])} / {pct(v['hit3'])}" if v else "—")
    grid("The right passage is among the candidates (coverage) — the ceiling of recall@5", lambda v: pct(v["covered"]) if v else "—")
    grid("The right story first / among the first five stories of the ranking", lambda v: f"{pct(v['story1'])} / {pct(v['story5'])}" if v else "—")
    grid("What the LLM would read: the right passage in the prompt (top 4 chunks ± 1 neighbour, the GPU rule) / median tokens", lambda v: f"{pct(v['prompt4'])} / {v['tok4']:.0f}" if v else "—")
    grid("The same with the CPU rule (top 2 chunks ± 1)", lambda v: f"{pct(v['prompt2'])} / {v['tok2']:.0f}" if v else "—")
    grid("Chunks scored per question: extra beyond today's pool (median)", lambda v: f"+{v['extra_median']:.0f}" if v else "—")
    L += ["", "## Paired comparisons, recall@5 (exact McNemar; X only / base only)\n",
          "| Comparison | questions | base → X | X only / base only | p |", "|---|---|---|---|---|"]
    for name, c in res["paired"].items():
        for label in ("hard", "original"):
            if label in c:
                v = c[label]
                L.append(f"| {name} ({LABEL[label]}) | {v['n']} | {pct(v['base'])} → {pct(v['x'])} ({pts(v['delta'])}) | {v['x_only']} / {v['base_only']} | {fp(v['p'])} |")
    L += ["", "## The 61 selection pairs (where gte was chosen) and the 45 held-out pairs: recall@5 on reworded + no name\n",
          "| Arm | selection | held-out |", "|---|---|---|"]
    for arm in ARMS:
        L.append(f"| {NAME[arm]} | {pct(res['splits'][arm]['selection'])} | {pct(res['splits'][arm]['held-out'])} |")
    cost = res["cost"]
    ae_conf = res["adaptive_confident"]
    L += ["", "## Cost (this machine; not part of the rule)\n",
          f"- gte on today's pool (median {cost['pool_median']:.0f} chunks): {cost['ms_pool_median']:.0f} ms per question; on the extra chunks of the largest setting scored here "
          f"(E5 ∪ A10): {cost['ms_extra_median']:.0f} ms." if cost["ms_pool_median"] is not None else "- no timing (no warm questions).",
          "- extra chunks per arm: see the table above. On the CPU deployment every passage costs about 0.3–0.4 s (bge Q8_0 in llama.cpp; gte is not measured there), so E3's median +16 would add roughly 5–6 s.",
          f"- the adaptive search trusted BM25 (dense weight < 1) for: original {pct(ae_conf['original'])}, reworded {pct(ae_conf['reworded'])}, no name {pct(ae_conf['no_name'])} of the questions."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="artifacts/eval/expansion/expansion_scores.jsonl")
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--expected", type=int, default=FULL, help="questions a complete run has (318)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = sr.read_jsonl(args.scores)
    saved: dict[str, dict] = {}
    for d in SAVED.values():
        if (Path(d) / f"reranker_scores_{GTE}.jsonl").exists():
            saved.update({q: v["scores"] for q, v in ar.load_scores(Path(d), [GTE]).get(GTE, {}).items()})
    res = analyse(rows, ah.Index(args.index), saved, args.expected)
    md = render(res)
    out = Path(args.scores).parent
    (out / "expansion_analysis.md").write_text(md, encoding="utf-8", newline="\n")
    (out / "expansion_analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(md)
    print(f"written: {out / 'expansion_analysis.md'}")


if __name__ == "__main__":
    main()
