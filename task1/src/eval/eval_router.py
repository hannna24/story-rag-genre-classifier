#!/usr/bin/env python3
"""
eval_router.py — score the chatbot's router against hand-labelled questions
===========================================================================

A router can be wrong in ways an end-to-end QA score would hide (a question
answered from the wrong story looks like a retrieval miss). Two routers are
scored: `llm` (the chatbot's router, llm_router.py, needs the LLM on a GPU) and
`rules` (rule_router.py, the baseline it replaced; CPU, no model).
Each case in `router_cases.jsonl` states the route it should get and, where it
matters, the wanted intent, the hard story scope, a story the soft scope must
include, and the genre filter (null = must NOT set one). A case passes only if
every stated field matches.

Usage
-----
    python src/eval/eval_router.py --index artifacts/index_shift                 # LLM router (GPU)
    python src/eval/eval_router.py --index artifacts/index_shift --router rules  # baseline, CPU
    python src/eval/eval_router.py --index artifacts/index_shift --verbose
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "retrieval"))
sys.path.insert(0, str(ROOT / "chatbot"))
from rule_router import RuleRouter  # noqa: E402
from search import SearchIndex  # noqa: E402


def check(case: dict, intent) -> list[str]:
    errs = []
    ok_routes = case.get("route_any") or [case["route"]]  # route_any: both readings answer correctly
    if intent.route not in ok_routes:
        errs.append(f"route {intent.route} != {'/'.join(ok_routes)}")
    if case.get("route_any"):  # the other fields describe the first reading only
        return errs
    if "wants" in case and intent.wants != case["wants"]:
        errs.append(f"wants {intent.wants} != {case['wants']}")
    if "story_ids" in case and sorted(intent.story_ids) != sorted(case["story_ids"]):
        errs.append(f"story_ids {intent.story_ids} != {case['story_ids']}")
    if "prefer_includes" in case and not set(case["prefer_includes"]) <= set(intent.candidate_ids):
        errs.append(f"prefer {intent.candidate_ids[:6]} lacks {case['prefer_includes']}")
    if "genre" in case and intent.genre != case["genre"]:
        errs.append(f"genre {intent.genre!r} != {case['genre']!r}")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--cases", default=str(Path(__file__).with_name("router_cases.jsonl")))
    ap.add_argument("--verbose", action="store_true", help="print every case, not only failures")
    ap.add_argument("--router", choices=["llm", "rules"], default="llm",
                    help="llm = the chatbot's router (GPU) | rules = the baseline (CPU)")
    ap.add_argument("--llm", default="hf:Qwen/Qwen3.5-4B", help="for --router llm (GPU)")
    ap.add_argument("--out", default=None, help="write per-case results as JSON (e.g. for the docs)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import statistics
    import time

    ix = SearchIndex(args.index, load_vectors=False)
    if args.router == "llm":
        from llm import load_llm
        from llm_router import LLMRouter
        router = LLMRouter(ix, load_llm(args.llm))
    else:
        router = RuleRouter(ix)
    cases = [json.loads(l) for l in open(args.cases, encoding="utf-8") if l.strip()]
    passed, times, rows = 0, [], []
    for c in cases:
        t = time.perf_counter()
        intent = router.route(c["q"], c.get("session"))
        ms = (time.perf_counter() - t) * 1000
        times.append(ms)
        errs = check(c, intent)
        passed += not errs
        rows.append({"q": c["q"], "ok": not errs, "errors": errs, "intent": str(intent), "ms": round(ms, 1),
                     "decided_by": intent.decided_by, "raw": getattr(router, "last_raw", None)})
        if errs or args.verbose:
            print(f"{'FAIL' if errs else 'ok  '}  {c['q']}\n      {intent}  ({ms:.0f} ms)")
            for e in errs:
                print(f"      ✗ {e}" + (f"   ({c['why']})" if c.get("why") else ""))
            if errs and getattr(router, "last_raw", None):
                print(f"      LLM said: {router.last_raw.strip()[:200]}")
    fallbacks = sum(r["decided_by"] == "llm-fallback" for r in rows)
    print(f"\n{args.router} router: {passed}/{len(cases)} cases pass · median {statistics.median(times):.0f} ms"
          f" · p95 {sorted(times)[int(len(times) * 0.95) - 1]:.0f} ms"
          + (f" · {fallbacks} fell back" if args.router != "rules" else ""))
    if args.out:
        Path(args.out).write_text(json.dumps({"router": args.router, "passed": passed, "n": len(cases),
                                              "median_ms": statistics.median(times), "cases": rows}, indent=2),
                                  encoding="utf-8", newline="\n")
    sys.exit(0 if passed == len(cases) else 1)


if __name__ == "__main__":
    main()
