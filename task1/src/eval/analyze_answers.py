#!/usr/bin/env python3
"""
analyze_answers.py — apply the rule of docs/task1_reranker_e2e.md to the graded answers
========================================================================================

Reads what score_answers.py wrote (answers.jsonl, regression_<system>.jsonl, answers_run_info.json) and what
claude_judge.py merged (judgments.jsonl, judge/agreement.json) and prints / writes the verdict. The rule was fixed
before the run; the numbers below are copied from the doc and live in RULE, in one place.

The question the rule answers: does the better ranking of gte-reranker-modernbert-base (retrieval tests: the right
passage in the top 5 for 71% of no-name questions instead of 33%) also make the chatbot's ANSWERS better, without
making the easy cases or the regression suite worse?

Outputs: <dir>/answers_analysis.md and answers_analysis.json

Usage
-----
    python src/eval/analyze_answers.py                      # the real run in artifacts/eval/answers
    python src/eval/analyze_answers.py --dir <other dir>    # e.g. a dry run
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "retrieval"), str(HERE)]
import analyze_hard_set as ah  # noqa: E402
import analyze_rerankers as ar  # noqa: E402
import score_retrieval as sr  # noqa: E402

BGE, GTE = "bge-reranker-base", "gte-reranker-modernbert-base"
# The rule, as written in docs/task1_reranker_e2e.md before the run.
RULE = {
    "claim_min_gain": 0.10,       # correct answers on reworded + no-name questions rise by at least 10 points ...
    "claim_p": 0.05,              # ... with exact McNemar p below this
    "original_max_drop": 0.05,    # on the original questions they may fall by at most 5 points
    "regression_max_drop": 1,     # the 40 regression cases: gte passes at least (bge passes - 1)
    "min_answered": 0.95,         # integrity: at least 95% of the (system, question) pairs have an answer
    "min_agreement": 0.85,        # integrity: the second judge agrees on correct / not-correct for at least 85%
    "min_repro": 0.95,            # integrity: the reranked top 5 equals the earlier retrieval experiment for 95%
}
EXPERIMENT_DIRS = {"selection": "artifacts/eval/hard_set", "held-out": "artifacts/eval/hard_set_heldout"}
TYPES = ("original", "reworded", "no_name")
LABEL = {"original": "original", "reworded": "reworded", "no_name": "no name", "false_premise": "false premise"}
GOOD = {"answer": "correct", "false_premise": "corrects"}


def read(path: Path) -> list[dict]:
    return sr.read_jsonl(path) if path.exists() else []


def pct(x: float | None, d: int = 0) -> str:
    return "—" if x is None else f"{100 * x:.{d}f}%"


def pts(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:+.1f}"


def fp(p: float | None) -> str:
    """p-values: the test rounds to 5 decimals, so a tiny p would print as 0.0."""
    return "—" if p is None else ("< 0.0001" if p < 0.0001 else f"{p:.4f}".rstrip("0").rstrip("."))


def per_system(d: dict) -> str:
    return f"bge {d.get(BGE, 0)}, gte {d.get(GTE, 0)}"


def ci(k: int, n: int) -> str:
    lo, hi = ah.wilson(k, n)
    return f"{100 * k / n:.0f}% ({100 * lo:.0f}–{100 * hi:.0f})" if n else "—"


def p95(xs: list[float]) -> float | None:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else None


# --------------------------------------------------------------------------- #
class Run:
    def __init__(self, d: Path):
        self.dir = d
        self.questions = {q["qid"]: q for q in read(d / "questions_used.jsonl")}
        self.answers = {(r["system"], r["qid"]): r for r in read(d / "answers.jsonl")}
        self.grades = {(r["system"], r["qid"]): r for r in read(d / "judgments.jsonl")}
        self.info = json.loads((d / "answers_run_info.json").read_text(encoding="utf-8")) if (d / "answers_run_info.json").exists() else {}
        ag = d / "judge" / "agreement.json"
        self.agreement = json.loads(ag.read_text(encoding="utf-8")) if ag.exists() else None
        self.regression = {s: read(d / f"regression_{s}.jsonl") for s in (BGE, GTE)}

    def ok(self, system: str, qid: str) -> bool:
        a = self.answers.get((system, qid))
        return bool(a and a.get("answer") is not None and not a.get("error"))

    def qids(self, types) -> list[str]:
        """Questions of these types that BOTH systems answered and the judge graded: the paired population."""
        return sorted(q for q, v in self.questions.items() if v["question_type"] in types
                      and all(self.ok(s, q) and (s, q) in self.grades for s in (BGE, GTE)))


def compare(run: Run, qids: list[str], pred) -> dict:
    """bge vs gte on the same questions: rates, Wilson intervals, the exact McNemar test."""
    a = [bool(pred(run, BGE, q)) for q in qids]
    b = [bool(pred(run, GTE, q)) for q in qids]
    n = len(qids)
    m = ah.mcnemar(a, b)
    return {"n": n, "bge": sum(a), "gte": sum(b), "bge_rate": sum(a) / n if n else None, "gte_rate": sum(b) / n if n else None,
            "delta": (sum(b) - sum(a)) / n if n else None, "bge_only": m["first_only"], "gte_only": m["second_only"], "p": m["p"]}


def correct(run: Run, system: str, qid: str) -> bool:
    return run.grades[(system, qid)]["label"] == "correct"


def in_prompt(run: Run, system: str, qid: str) -> bool:
    return bool(run.answers[(system, qid)].get("gold_in_ctx"))


def in_top5(run: Run, system: str, qid: str) -> bool:
    return bool(run.answers[(system, qid)].get("gold_top5"))


# --------------------------------------------------------------------------- #
def reproduction(run: Run, index_dir: str) -> dict | None:
    """Is the chatbot's reranked top 5 the one the retrieval experiment saved (same question, same reranker)?
    Same = same top-1 chunk and the same set of five. (GPU fp16 vs another device can swap two near-tied
    neighbours; a different top-1 or a different set would mean the switch is wired differently.)"""
    exp: dict = {}
    aix = None
    for d in EXPERIMENT_DIRS.values():
        p = Path(d)
        if not (p / "retrieval_scores.jsonl").exists() or not (p / f"reranker_scores_{GTE}.jsonl").exists():
            continue
        aix = aix or ah.Index(index_dir)
        recs = {r["qid"]: r for r in sr.read_jsonl(p / "retrieval_scores.jsonl")}
        scored = ar.load_scores(p, [GTE])
        for qid, r in recs.items():
            ids = [c for c in ar.pool_ids(r) if c in aix.spans]
            bs = ar.baseline_scores(r)
            exp[(BGE, qid)] = sorted(ids, key=lambda c: -bs[c])
            if qid in scored.get(GTE, {}):
                gs = scored[GTE][qid]["scores"]
                exp[(GTE, qid)] = sorted(ids, key=lambda c: -gs[c])
    if aix is None:
        return None
    out = {}
    for s in (BGE, GTE):
        n = same = top1 = 0
        for (sys_, qid), a in run.answers.items():
            if sys_ != s or (s, qid) not in exp or not a.get("hits"):
                continue
            got = [h[0] for h in a["hits"] if h[0] in aix.spans][:5]
            e = exp[(s, qid)][:5]
            n += 1
            top1 += got[:1] == e[:1]
            same += got[:1] == e[:1] and set(got) == set(e)
        out[s] = {"n": n, "same": same, "top1_same": top1, "rate": same / n if n else None}
    return out


# --------------------------------------------------------------------------- #
def analyse(run: Run, index_dir: str, check_repro: bool = True) -> dict:
    res: dict = {"rule": RULE}
    # ---- completeness
    pairs = [(s, q) for s in (BGE, GTE) for q in run.questions]
    res["answered"] = {s: sum(run.ok(s, q) for q in run.questions) for s in (BGE, GTE)}
    res["errors"] = {s: sum(1 for q in run.questions if (s, q) in run.answers and run.answers[(s, q)].get("error")) for s in (BGE, GTE)}
    res["n_questions"] = len(run.questions)
    res["graded"] = {s: sum((s, q) in run.grades for q in run.questions) for s in (BGE, GTE)}
    res["answered_rate"] = min(res["answered"].values()) / len(run.questions) if run.questions else 0.0
    # ---- main comparison
    groups = {"original": ["original"], "reworded": ["reworded"], "no_name": ["no_name"], "hard": ["reworded", "no_name"]}
    res["correct"], res["gold_in_prompt"], res["gold_top5"], res["lenient"] = {}, {}, {}, {}
    for g, types in groups.items():
        qids = run.qids(types)
        res["correct"][g] = compare(run, qids, correct)
        res["lenient"][g] = compare(run, qids, lambda r, s, q: r.grades[(s, q)]["label"] in ("correct", "partly"))
        res["gold_in_prompt"][g] = compare(run, qids, in_prompt)
        res["gold_top5"][g] = compare(run, qids, in_top5)
    hard = run.qids(["reworded", "no_name"])
    res["by_split"] = {}
    for split in ("selection", "held-out"):
        qs = [q for q in hard if run.questions[q]["split"] == split]
        res["by_split"][split] = {"correct": compare(run, qs, correct), "gold_in_prompt": compare(run, qs, in_prompt)}
    # ---- label mix per system and type
    res["labels"] = {}
    for s in (BGE, GTE):
        for t in TYPES:
            qs = run.qids([t])
            c = collections.Counter(run.grades[(s, q)]["label"] for q in qs)
            res["labels"][f"{s}|{t}"] = {"n": len(qs), **{k: c.get(k, 0) for k in ("correct", "partly", "wrong", "not_found")},
                                         "unsupported": sum(run.grades[(s, q)]["unsupported"] for q in qs)}
    # ---- the reader: what it does with and without the right passage in the prompt (both systems pooled)
    res["reader"] = {}
    for with_gold in (True, False):
        for s in (BGE, GTE, "both"):
            rows = [(sy, q) for q in hard + run.qids(["original"]) for sy in ((BGE, GTE) if s == "both" else (s,))
                    if bool(run.answers[(sy, q)].get("gold_in_ctx")) == with_gold]
            c = collections.Counter(run.grades[k]["label"] for k in rows)
            n = len(rows)
            res["reader"][f"{'gold in prompt' if with_gold else 'gold missing'}|{s}"] = {
                "n": n, **{k: c.get(k, 0) for k in ("correct", "partly", "wrong", "not_found")},
                "unsupported": sum(run.grades[k]["unsupported"] for k in rows)}
    # ---- false premise (informational)
    fp_qs = [q for q, v in run.questions.items() if v["question_type"] == "false_premise"
             and all(run.ok(s, q) and (s, q) in run.grades for s in (BGE, GTE))]
    res["false_premise"] = {s: dict(collections.Counter(run.grades[(s, q)]["label"] for q in fp_qs)) for s in (BGE, GTE)}
    res["false_premise"]["n"] = len(fp_qs)
    res["false_premise"]["accepts"] = compare(run, fp_qs, lambda r, s, q: r.grades[(s, q)]["label"] == "accepts") if fp_qs else None
    # ---- regression suite
    reg = {s: {r["qid"]: r for r in run.regression[s]} for s in (BGE, GTE)}
    both = sorted(set(reg[BGE]) & set(reg[GTE]))
    res["regression"] = {"n": len(both), "bge_pass": sum(bool(reg[BGE][q].get("pass")) for q in both),
                         "gte_pass": sum(bool(reg[GTE][q].get("pass")) for q in both),
                         "bge_route": sum(bool(reg[BGE][q].get("route")) for q in both),
                         "gte_route": sum(bool(reg[GTE][q].get("route")) for q in both),
                         "flips": [{"qid": q, "family": reg[BGE][q]["family"], "bge": bool(reg[BGE][q].get("pass")),
                                    "gte": bool(reg[GTE][q].get("pass")), "turns": reg[BGE][q]["turns"],
                                    "bge_answer": str(reg[BGE][q].get("answer_text"))[:300], "gte_answer": str(reg[GTE][q].get("answer_text"))[:300]}
                                   for q in both if bool(reg[BGE][q].get("pass")) != bool(reg[GTE][q].get("pass"))],
                         "same_answer_text": sum(reg[BGE][q].get("answer_text") == reg[GTE][q].get("answer_text") for q in both)}
    # ---- speed and memory
    res["latency"] = {}
    for s in (BGE, GTE):
        rows = [a for (sy, _), a in run.answers.items() if sy == s and a.get("warm") and a.get("ms_total") is not None]
        res["latency"][s] = {"n": len(rows), "rerank_ms_median": statistics.median([a["ms_rerank"] for a in rows if a.get("ms_rerank") is not None] or [0]),
                             "retrieval_ms_median": statistics.median([a["ms_retrieval"] for a in rows] or [0]),
                             "llm_ms_median": statistics.median([a["ms_llm"] for a in rows] or [0]),
                             "total_ms_median": statistics.median([a["ms_total"] for a in rows] or [0]),
                             "total_ms_p95": p95([a["ms_total"] for a in rows])}
    res["hardware"] = run.info.get("hardware", {})
    res["reranker_dtype"] = run.info.get("reranker_dtype")
    # ---- integrity
    res["reproduction"] = reproduction(run, run.info.get("args", {}).get("index", "artifacts/index_shift")) if check_repro else None
    res["agreement"] = run.agreement
    integ = {"answered": res["answered_rate"] >= RULE["min_answered"],
             "graded": all(res["graded"][s] >= res["answered"][s] for s in (BGE, GTE)) and res["graded"][BGE] > 0,
             "second_judge": run.agreement is not None and run.agreement["good_vs_not_agreement"] >= RULE["min_agreement"],
             "reproduces_experiment": (None if res["reproduction"] is None else
                                       all((v["rate"] or 0) >= RULE["min_repro"] for v in res["reproduction"].values()))}
    res["integrity"] = integ
    # ---- the rule
    h, o, r = res["correct"]["hard"], res["correct"]["original"], res["regression"]
    claim = bool(h["n"]) and h["delta"] >= RULE["claim_min_gain"] and h["p"] < RULE["claim_p"]
    orig = bool(o["n"]) and o["delta"] >= -RULE["original_max_drop"]
    regress = bool(r["n"]) and r["gte_pass"] >= r["bge_pass"] - RULE["regression_max_drop"]
    res["rule_result"] = {"claim": claim, "original_ok": orig, "regression_ok": regress}
    blocked = [k for k, v in integ.items() if v is not True]
    if blocked:
        res["verdict"] = "NOT DECIDED — integrity: " + ", ".join(blocked)
    elif claim and orig and regress:
        res["verdict"] = "KEEP gte as the default reranker"
    else:
        res["verdict"] = "REVERT to bge-reranker-base (a condition failed)"
    return res


# --------------------------------------------------------------------------- #
def yes(x) -> str:
    return "—" if x is None else ("yes" if x else "**NO**")


def render(res: dict) -> str:
    c, g, t5, ln = res["correct"], res["gold_in_prompt"], res["gold_top5"], res["lenient"]
    reg = res["regression"]
    h, o = c["hard"], c["original"]
    L = ["# End-to-end answer check: bge-reranker-base vs gte-reranker-modernbert-base\n",
         f"## Verdict: {res['verdict']}\n",
         "| Rule (fixed before the run) | Needed | Measured | Met |", "|---|---|---|---|",
         f"| Claim: correct answers, reworded + no-name questions (n = {h['n']}) | rise ≥ {100 * RULE['claim_min_gain']:.0f} points, exact McNemar p < {RULE['claim_p']} | "
         f"{pts(h['delta'])} points ({pct(h['bge_rate'])} → {pct(h['gte_rate'])}), p {'= ' + fp(h['p']) if h['p'] >= 0.0001 else fp(h['p'])} | {yes(res['rule_result']['claim'])} |",
         f"| Safeguard: original questions (n = {o['n']}) | fall ≤ {100 * RULE['original_max_drop']:.0f} points | {pts(o['delta'])} points ({pct(o['bge_rate'])} → {pct(o['gte_rate'])}) | {yes(res['rule_result']['original_ok'])} |",
         f"| Safeguard: regression cases (n = {reg['n']}) | gte passes ≥ bge − {RULE['regression_max_drop']} | bge {reg['bge_pass']}, gte {reg['gte_pass']} | {yes(res['rule_result']['regression_ok'])} |",
         "", "### Integrity (the verdict only counts if all hold)\n", "| Check | Needed | Measured | OK |", "|---|---|---|---|",
         f"| Questions answered, no error | ≥ {100 * RULE['min_answered']:.0f}% | {per_system(res['answered'])} of {res['n_questions']} (errors: {per_system(res['errors'])}) | {yes(res['integrity']['answered'])} |",
         f"| Every answer graded | all | {per_system(res['graded'])} | {yes(res['integrity']['graded'])} |",
         f"| Second judge agrees (correct vs not) | ≥ {100 * RULE['min_agreement']:.0f}% | "
         + (f"{pct(res['agreement']['good_vs_not_agreement'])} on {res['agreement']['n']} items, kappa {res['agreement']['kappa_good_vs_not']}" if res["agreement"] else "not run")
         + f" | {yes(res['integrity']['second_judge'])} |",
         f"| Reranked top 5 equals the earlier retrieval experiment | ≥ {100 * RULE['min_repro']:.0f}% | "
         + ("not computed" if res["reproduction"] is None else ", ".join(f"{s}: {v['same']}/{v['n']} (top-1 {v['top1_same']}/{v['n']})" for s, v in res["reproduction"].items()))
         + f" | {yes(res['integrity']['reproduces_experiment'])} |",
         "", f"Reranker precision on the GPU: {res['reranker_dtype']}. Hardware: {res['hardware']}.", ""]

    L += ["## 1. Answers judged correct\n", "Strict = the judge's label `correct`. The gold-in-prompt columns say how often the paragraph that holds the answer reached the model at all.\n",
          "| Questions | n | Correct, bge | Correct, gte | Change | bge only / gte only | McNemar p | Right passage in prompt, bge → gte | In top 5, bge → gte |", "|---|---|---|---|---|---|---|---|---|"]
    for k, name in (("original", "original"), ("reworded", "reworded"), ("no_name", "no name"), ("hard", "reworded + no name")):
        x = c[k]
        L.append(f"| {name} | {x['n']} | {ci(x['bge'], x['n'])} | {ci(x['gte'], x['n'])} | {pts(x['delta'])} | {x['bge_only']} / {x['gte_only']} | {fp(x['p'])} | "
                 f"{pct(g[k]['bge_rate'])} → {pct(g[k]['gte_rate'])} | {pct(t5[k]['bge_rate'])} → {pct(t5[k]['gte_rate'])} |")
    L += ["", "Lenient (correct or partly correct):\n", "| Questions | bge | gte | Change | McNemar p |", "|---|---|---|---|---|"]
    for k, name in (("original", "original"), ("reworded", "reworded"), ("no_name", "no name"), ("hard", "reworded + no name")):
        x = ln[k]
        L.append(f"| {name} | {ci(x['bge'], x['n'])} | {ci(x['gte'], x['n'])} | {pts(x['delta'])} | {fp(x['p'])} |")
    L += ["", "### The 61 pairs the reranker was chosen on vs the 45 held-out pairs (reworded + no name)\n",
          "| Split | n | Correct, bge | Correct, gte | Change | Right passage in prompt, bge → gte |", "|---|---|---|---|---|---|"]
    for split, v in res["by_split"].items():
        x = v["correct"]
        L.append(f"| {split} | {x['n']} | {ci(x['bge'], x['n']) if x['n'] else '—'} | {ci(x['gte'], x['n']) if x['n'] else '—'} | {pts(x['delta'])} | "
                 f"{pct(v['gold_in_prompt']['bge_rate'])} → {pct(v['gold_in_prompt']['gte_rate'])} |")

    L += ["", "## 2. What the answers are, by label\n", "| System | Questions | n | correct | partly | wrong | not found | states unsupported facts |", "|---|---|---|---|---|---|---|---|"]
    for key, v in res["labels"].items():
        s, tname = key.split("|")
        n = v["n"] or 1
        L.append(f"| {s} | {LABEL[tname]} | {v['n']} | {pct(v['correct'] / n)} | {pct(v['partly'] / n)} | {pct(v['wrong'] / n)} | {pct(v['not_found'] / n)} | {pct(v['unsupported'] / n)} |")

    L += ["", "## 3. The reader: what the answer model does with and without the right passage\n",
          "Original + reworded + no-name answers. If the reader behaves the same for both systems, the gain is entirely the ranking.\n",
          "| Passage in prompt? | System | n | correct | partly | wrong | not found | unsupported facts |", "|---|---|---|---|---|---|---|---|"]
    for key, v in res["reader"].items():
        what, s = key.split("|")
        n = v["n"] or 1
        L.append(f"| {what} | {s} | {v['n']} | {pct(v['correct'] / n)} | {pct(v['partly'] / n)} | {pct(v['wrong'] / n)} | {pct(v['not_found'] / n)} | {pct(v['unsupported'] / n)} |")

    fpq = res["false_premise"]  # (not "fp": that is the p-value formatter above)
    L += ["", f"## 4. False-premise questions (n = {fpq['n']}; informational, not part of the rule)\n",
          "`corrects` = says the assumption is wrong; `not_found` = says it cannot find it; `accepts` = goes along with the false assumption.\n",
          "| System | corrects | not found | accepts |", "|---|---|---|---|"]
    for s in (BGE, GTE):
        L.append(f"| {s} | {fpq[s].get('corrects', 0)} | {fpq[s].get('not_found', 0)} | {fpq[s].get('accepts', 0)} |")

    L += ["", f"## 5. Regression suite ({reg['n']} chatbot cases from the Task 2 QA check, router in the loop)\n",
          f"Cases passed: bge {reg['bge_pass']}, gte {reg['gte_pass']}. Routed as expected: bge {reg['bge_route']}, gte {reg['gte_route']}. "
          f"Identical answer text in {reg['same_answer_text']} of {reg['n']}.\n"]
    if reg["flips"]:
        L += ["Cases whose pass/fail changed:\n"]
        for f in reg["flips"]:
            L += [f"- **{f['qid']}** ({f['family']}): bge {'pass' if f['bge'] else 'FAIL'}, gte {'pass' if f['gte'] else 'FAIL'}. {f['turns'][-1]!r}",
                  f"  - bge: {f['bge_answer']}", f"  - gte: {f['gte_answer']}"]
    else:
        L += ["No case changed from pass to fail or the reverse."]

    L += ["", "## 6. Speed and memory (this hardware; first two questions left out)\n", "| System | questions | rerank ms (median) | search + rerank ms | LLM ms | whole answer ms, median / p95 |", "|---|---|---|---|---|---|"]
    for s, v in res["latency"].items():
        L.append(f"| {s} | {v['n']} | {v['rerank_ms_median']:.0f} | {v['retrieval_ms_median']:.0f} | {v['llm_ms_median']:.0f} | {v['total_ms_median']:.0f} / {v['total_ms_p95'] or 0:.0f} |")
    L.append(f"\nPeak VRAM of the whole process (LLM + embedder + both rerankers): {res['hardware'].get('peak_vram_gb')} GB.")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="artifacts/eval/answers")
    ap.add_argument("--no-repro", action="store_true", help="skip the comparison with the saved retrieval experiment")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Path(args.dir)
    run = Run(d)
    res = analyse(run, run.info.get("args", {}).get("index", "artifacts/index_shift"), not args.no_repro)
    md = render(res)
    (d / "answers_analysis.md").write_text(md, encoding="utf-8", newline="\n")
    (d / "answers_analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(md)
    print(f"written: {d / 'answers_analysis.md'}")


if __name__ == "__main__":
    main()
