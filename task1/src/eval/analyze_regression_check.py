#!/usr/bin/env python3
"""
analyze_regression_check.py — the rule of docs/task1_reranker_regression.md applied to the regression runs (no GPU, no model)
==============================================================================================================================

Reads `regression_bge-reranker-base.jsonl` and `regression_gte-reranker-modernbert-base.jsonl` (written by
`score_answers.py --stages regression --cases <suite>`): the same chatbot cases answered once with each reranker and scored by
eval_e2e's Scorer (pass / fail by the checks each case states). The rule, fixed before the run:

    R1  overall: gte passes at least as many cases as bge minus 2.5% of the suite in whole cases (n // 40: 7 of 290, 2 of 81, 1 of 40)
    R2  the families whose right answer is "that is not in these stories" (unanswerable, out_of_scope, unanswerable_in_story):
        gte fails at most 2 more cases than bge
    integrity  every case ran for both systems with no error, and on the 40 cases of the first check bge passes 38 +- 1 and gte 36 +- 1

gte becomes the default for good only if the integrity holds and R1 and R2 are both met.

Usage
-----
    python src/eval/analyze_regression_check.py                       # artifacts/eval/regression_full, the 290 cases of e2e_full (ids made unique)
    python src/eval/analyze_regression_check.py --dir artifacts/eval/regression_small --cases artifacts/eval/e2e_small.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

BGE, GTE = "bge-reranker-base", "gte-reranker-modernbert-base"
REFUSAL_FAMILIES = ("unanswerable", "out_of_scope", "unanswerable_in_story")  # "the answer is: that is not in these stories"
MARGIN_DENOM = 40      # R1: 2.5% of the suite in whole cases = n // 40 (the first check: 1 of 40)
REFUSAL_EXTRA = 2      # R2: gte may fail this many more of the refusal cases than bge
EARLIER = {BGE: 38, GTE: 36}  # passes of the first check on its 40 cases (docs/task1_reranker_e2e.md)
EARLIER_TOL = 1


# --------------------------------------------------------------------------- #
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Two-sided exact p for a_only / b_only discordant pairs."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n)


def margin(n: int) -> int:
    return n // MARGIN_DENOM


def fp(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------- #
def analyse(rows: dict[str, list[dict]], expected: list[str], old_ids: set[str]) -> dict:
    """rows: system -> its result rows; expected: the case ids of the suite as it was run; old_ids: the 40 cases of the first check."""
    by = {s: {r["qid"]: r for r in rows.get(s, [])} for s in (BGE, GTE)}
    exp = list(dict.fromkeys(expected))
    duplicate_ids = len(expected) - len(exp)  # a suite whose ids repeat would silently lose cases (the analysis keys by id)
    missing = {s: [q for q in exp if q not in by[s]] for s in by}
    errors = {s: [q for q in exp if q in by[s] and by[s][q].get("error")] for s in by}
    common = [q for q in exp if q in by[BGE] and q in by[GTE]]
    n = len(common)
    passed = {s: sum(bool(by[s][q].get("pass")) for q in common) for s in by}
    out: dict = {"n": n, "expected": len(exp), "passed": passed, "margin": margin(n)}

    # ---- R1 -------------------------------------------------------------------------------------------------
    out["r1"] = {"ok": n > 0 and passed[GTE] >= passed[BGE] - margin(n), "needed": passed[BGE] - margin(n), "gte_passes": passed[GTE]}

    # ---- R2 -------------------------------------------------------------------------------------------------
    refusal = [q for q in common if by[BGE][q].get("family") in REFUSAL_FAMILIES]
    fails = {s: sum(not by[s][q].get("pass") for q in refusal) for s in by}
    out["r2"] = {"n": len(refusal), "fails": fails, "extra": fails[GTE] - fails[BGE], "allowed": REFUSAL_EXTRA,
                 "ok": fails[GTE] - fails[BGE] <= REFUSAL_EXTRA, "by_family": {
                     f: {"n": sum(by[BGE][q].get("family") == f for q in refusal),
                         **{s: sum(not by[s][q].get("pass") for q in refusal if by[BGE][q].get("family") == f) for s in by}}
                     for f in REFUSAL_FAMILIES}}

    # ---- integrity --------------------------------------------------------------------------------------------
    old = [q for q in common if q in old_ids]
    old_pass = {s: sum(bool(by[s][q].get("pass")) for q in old) for s in by}
    old_checked = len(old) == len(old_ids) and len(old_ids) > 0
    old_ok = old_checked and all(abs(old_pass[s] - EARLIER[s]) <= EARLIER_TOL for s in by)
    all_ran = n == len(exp) and not any(missing.values()) and duplicate_ids == 0
    clean = not any(errors.values())
    out["integrity"] = {"all_ran": all_ran, "duplicate_ids": duplicate_ids, "no_errors": clean, "missing": {s: len(v) for s, v in missing.items()},
                        "errors": {s: errors[s][:5] for s in by}, "old_checked": old_checked, "old_pass": old_pass,
                        "old_earlier": EARLIER, "old_ok": old_ok, "ok": bool(all_ran and clean and old_ok)}
    out["verdict"] = {"gte_for_good": bool(out["integrity"]["ok"] and out["r1"]["ok"] and out["r2"]["ok"])}

    # ---- reported, not decisive ----------------------------------------------------------------------------------
    bge_only = [q for q in common if by[BGE][q].get("pass") and not by[GTE][q].get("pass")]
    gte_only = [q for q in common if by[GTE][q].get("pass") and not by[BGE][q].get("pass")]
    out["mcnemar"] = {"bge_only": len(bge_only), "gte_only": len(gte_only), "p": round(mcnemar_exact(len(bge_only), len(gte_only)), 5)}
    fams = collections.OrderedDict()
    for q in common:
        f = by[BGE][q].get("family")
        fams.setdefault(f, {"n": 0, BGE: 0, GTE: 0})
        fams[f]["n"] += 1
        for s in by:
            fams[f][s] += bool(by[s][q].get("pass"))
    out["families"] = fams
    new = [q for q in common if q not in old_ids]
    out["new_cases"] = {"n": len(new), **{s: sum(bool(by[s][q].get("pass")) for q in new) for s in by},
                        "bge_only": sum(1 for q in bge_only if q not in old_ids), "gte_only": sum(1 for q in gte_only if q not in old_ids)}
    out["over_refusal"] = {s: sum(bool(by[s][q].get("over_refusal")) for q in common) for s in by}
    out["ms_median"] = {s: (statistics.median(by[s][q]["ms_total"] for q in common if by[s][q].get("ms_total") is not None) if common else None)
                        for s in by}
    out["flips"] = [{"qid": q, "family": by[BGE][q].get("family"), "turns": by[BGE][q].get("turns"),
                     "winner": "bge" if q in bge_only else "gte",
                     "bge": {"routed": by[BGE][q].get("routed"), "answer": (by[BGE][q].get("answer_text") or "")[:300]},
                     "gte": {"routed": by[GTE][q].get("routed"), "answer": (by[GTE][q].get("answer_text") or "")[:300]}}
                    for q in common if q in bge_only or q in gte_only]
    out["fail_both"] = [{"qid": q, "family": by[BGE][q].get("family")} for q in common
                        if not by[BGE][q].get("pass") and not by[GTE][q].get("pass")]
    return out


# --------------------------------------------------------------------------- #
def render(res: dict) -> str:
    n, p, i, r1, r2 = res["n"], res["passed"], res["integrity"], res["r1"], res["r2"]
    yes = lambda b: "**met**" if b else "**NOT MET**"  # noqa: E731
    L = ["# Larger regression check: bge-reranker-base against gte-reranker-modernbert-base\n",
         f"{n} chatbot cases (router in the loop, k = 4, window = 1), each answered with both rerankers and scored by the cases' own checks. Rule: docs/task1_reranker_regression.md.\n"]
    if i["missing"][BGE] or i["missing"][GTE] or res["expected"] != n:
        L.append(f"> **Incomplete: {n} of {res['expected']} cases have a result for both systems. The verdict below does not count.**\n")
    L += ["## Integrity (all must hold, otherwise the run is void)\n",
          f"- every case ran for both systems: **{'yes' if i['all_ran'] else 'NO'}** (missing: bge {i['missing'][BGE]}, gte {i['missing'][GTE]}"
          + (f"; {i['duplicate_ids']} case ids of the suite are repeated, so cases would be lost" if i["duplicate_ids"] else "") + ")",
          f"- no case ended in an error: **{'yes' if i['no_errors'] else 'NO'}**" + ("" if i["no_errors"] else f" ({i['errors']})"),
          f"- the setup is the one of the first check: on its 40 cases bge passed {i['old_earlier'][BGE]} and gte {i['old_earlier'][GTE]}; now bge {i['old_pass'][BGE]}, gte {i['old_pass'][GTE]} "
          f"(within {EARLIER_TOL}): " + ("**yes**" if i["old_ok"] else "**NO**" if i["old_checked"] else "**not checked** (the 40 cases are not all in this run)"),
          f"- **integrity: {'OK' if i['ok'] else 'NOT MET — the run is void'}**\n",
          "## Verdict by the rule fixed before the run\n",
          f"- R1, overall: bge passes {p[BGE]} of {n}, gte {p[GTE]}; gte needs at least {r1['needed']} (bge minus {res['margin']}, which is 2.5% of {n}): {yes(r1['ok'])}.",
          f"- R2, the \"not in these stories\" families ({r2['n']} cases): gte fails {r2['fails'][GTE]}, bge {r2['fails'][BGE]}; gte may fail at most {r2['allowed']} more: {yes(r2['ok'])} "
          f"(extra failures of gte: {r2['extra']:+d}).",
          "",
          f"**What the rule says: {'gte takes over as the default for good.' if res['verdict']['gte_for_good'] else 'bge stays the default for good.'}**"
          + ("" if i["ok"] else " *(void: the integrity conditions are not met)*"), ""]
    L += ["## Pass counts by family\n", "| family | cases | bge | gte | difference (gte − bge) |", "|---|---|---|---|---|"]
    for f, v in sorted(res["families"].items(), key=lambda kv: -kv[1]["n"]):
        mark = " ←" if f in REFUSAL_FAMILIES else ""
        L.append(f"| {f}{mark} | {v['n']} | {v[BGE]} | {v[GTE]} | {v[GTE] - v[BGE]:+d} |")
    L += ["", "← the families R2 looks at.", "",
          "## Beyond the rule\n",
          f"- Cases that pass with one reranker and fail with the other: bge only {res['mcnemar']['bge_only']}, gte only {res['mcnemar']['gte_only']} (exact McNemar p = {fp(res['mcnemar']['p'])}).",
          f"- The cases that were not in the first check ({res['new_cases']['n']}): bge passes {res['new_cases'][BGE]}, gte {res['new_cases'][GTE]} (bge only {res['new_cases']['bge_only']}, gte only {res['new_cases']['gte_only']}).",
          f"- Over-refusal (refusing an answerable question): bge {res['over_refusal'][BGE]}, gte {res['over_refusal'][GTE]}.",
          f"- Median time per case: bge {res['ms_median'][BGE]:.0f} ms, gte {res['ms_median'][GTE]:.0f} ms." if n else "- no timing.",
          f"- Failures in the refusal families, by family (bge / gte): "
          + ", ".join(f"{f} {v[BGE]} / {v[GTE]} of {v['n']}" for f, v in r2["by_family"].items()) + ".",
          f"- Fail with both rerankers: {len(res['fail_both'])} cases" + (": " + ", ".join(f"{x['qid']} ({x['family']})" for x in res["fail_both"][:12]) if res["fail_both"] else "") + "."]
    if res["flips"]:
        L += ["", "## The cases that differ\n"]
        for fl in res["flips"]:
            L += [f"### {fl['qid']} ({fl['family']}): passes with **{fl['winner']}** only", f"- turns: {fl['turns']}",
                  f"- bge (route {fl['bge']['routed']}): {fl['bge']['answer']!r}", f"- gte (route {fl['gte']['routed']}): {fl['gte']['answer']!r}", ""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="artifacts/eval/regression_full", help="where score_answers.py wrote regression_<system>.jsonl")
    ap.add_argument("--cases", default="artifacts/eval/e2e_full_unique.jsonl", help="the suite that was run (its case ids are what must all be there)")
    ap.add_argument("--old-cases", default="../task2/artifacts/qa_preservation/cases_40.jsonl", help="the 40 cases of the first check")
    ap.add_argument("--limit", type=int, default=0, help="the run used --limit N / --smoke: only the first N cases are expected")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Path(args.dir)
    rows = {s: read_jsonl(d / f"regression_{s}.jsonl") for s in (BGE, GTE) if (d / f"regression_{s}.jsonl").exists()}
    expected = [c["qid"] for c in read_jsonl(Path(args.cases))]
    if args.limit:
        expected = expected[:args.limit]
    res = analyse(rows, expected, {c["qid"] for c in read_jsonl(Path(args.old_cases))})
    md = render(res)
    (d / "regression_analysis.md").write_text(md, encoding="utf-8", newline="\n")
    (d / "regression_analysis.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(md)
    print(f"written: {d / 'regression_analysis.md'}")


if __name__ == "__main__":
    main()
