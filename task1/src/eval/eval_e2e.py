#!/usr/bin/env python3
"""
eval_e2e.py — run the whole chatbot on the end-to-end set and measure every layer
=================================================================================

For each case (artifacts/eval/e2e_full.jsonl or the 81-case e2e_small.jsonl, built by
build_e2e_set.py) the real chatbot answers every turn with a fresh session; the
final turn is measured. Metrics, by layer:

  Routing      route accuracy — the route (and intent) is one the case allows
  Retrieval    recall@5   — the gold paragraph is inside one of the top-5 ranked chunks
               (cases with a gold paragraph); story recall@5 — a top-5 chunk is from the
               gold story (cases with a gold story); MRR@10 — 1 / rank of the first
               correct chunk in the top 10. The chatbot keeps its ranked hits for this.
  Generation   context precision — share of the passages given to the LLM that the
               answer used: judge-based with --judge, plus a word-overlap proxy always
               (a passage counts as used when ≥ 3 of the answer's content words, or
               ≥ 25% of them, occur in it)
               faithfulness — with --judge, an LLM reads the passages and the answer and
               lists claims the passages do not support; an answer is faithful when
               there are none. Refusals ("I can't find that…") count as faithful.
               key facts / exact strings / refusals / clarify / traps — as the case states
  Efficiency   latency: total median / p95, per route, and split into routing /
               retrieval / LLM time; peak VRAM (torch.cuda.max_memory_allocated summed over
               GPUs, reset per router: excludes the CUDA context) and peak process RAM

The judge is the same local model by default (no external API). A model grading its
own answers is lenient; --judge-llm swaps in another model, and the report says which
judge was used. Treat judge scores as a screen, confirmed by a human spot-check.

Results are appended per case (a dropped GPU session loses nothing; --resume skips
scored cases).

Usage (GPU):
    python src/eval/eval_e2e.py --cases artifacts/eval/e2e_small.jsonl --routers rules,llm --no-answers
    python src/eval/eval_e2e.py --cases artifacts/eval/e2e_small.jsonl --routers llm --judge
`llm` is the chatbot's router; `rules` (rule_router.py) is the baseline it replaced.
Outputs: artifacts/eval/e2e_results_<router>[_noans].jsonl and e2e_report[_noans].md
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "chatbot"), str(ROOT / "retrieval"), str(ROOT / "eval")]
from build_e2e_set import REFUSE_MARKERS  # noqa: E402

ALT_ENDING_WORDS = ["good twist", "bad twist", "suspenseful twist", "alternative ending", "alternative twist"]
STOP = set("""the and that this with from they them their there what when where which while have has had were was
are been being into about over after before then than also just only very some such will would could should
said says story stories passage passages answer find these those his her him she he its it's""".split())

JUDGE_SYSTEM = """You check an answer against the passages it was written from. Reply with ONE line of JSON only:
{"unsupported": ["...", ...], "used": [passage numbers]}
- unsupported: each statement in the answer that the passages do not state or directly imply (copy it
  briefly). Titles, ids and genres shown in the passage headers count as supported. An empty list means
  the answer is fully supported. "I can't find that in these stories" is supported.
- used: the numbers [1], [2], ... of the passages the answer's content actually comes from ([] if none)."""


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower().replace("’", "'"))


def content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z'-]{3,}", norm(s)) if w not in STOP}


def fact_found(fact: str, answer: str) -> bool:
    """A key fact counts if it appears, or if all its content words appear."""
    f, a = norm(fact), norm(answer)
    if f in a:
        return True
    words = [w for w in re.findall(r"[a-z0-9']+", f) if len(w) > 2]
    return bool(words) and all(w in a for w in words)


def split_passages(context: str) -> list[tuple[int, str]]:
    """The numbered passages the chatbot gave the model: '[n] "Title" (id …)' headers."""
    parts = re.split(r'(?m)^\[(\d+)\] "', context or "")
    return [(int(parts[i]), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]


def is_refusal(text: str) -> bool:
    low = norm(text)
    return any(m in low for m in REFUSE_MARKERS)


class Judge:
    """Faithfulness + used passages, from one LLM call per answer."""

    def __init__(self, llm, name: str):
        from llm_router import parse_json

        self.llm, self.name, self.parse = llm, name, parse_json

    def __call__(self, context: str, answer: str) -> dict | None:
        msgs = [{"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": f"Passages:\n{context[:14000]}\n\nAnswer:\n{answer}"}]
        try:
            d = self.parse(self.llm.generate(msgs, 160))
        except Exception:
            return None
        if not d or not isinstance(d.get("unsupported", []), list):
            return None
        used = [int(x) for x in d.get("used", []) if str(x).isdigit()]
        return {"unsupported": [str(u) for u in d.get("unsupported", [])][:6], "used": used}


class Scorer:
    def __init__(self, ix, judge: Judge | None):
        self.spans = {r["chunk_id"]: (r["story_id"], r["para_start"], r["para_end"], bool(r["is_appendix"]))
                      for r in ix.db.execute("SELECT chunk_id, story_id, para_start, para_end, is_appendix FROM chunks")}
        self.judge = judge

    def _rank(self, hits, story, para) -> tuple[int | None, int | None]:
        """1-based rank of the first chunk covering (story, para), and of the first from story."""
        chunk_rank = story_rank = None
        for i, h in enumerate(hits[:10], 1):
            sp = self.spans.get(h["chunk_id"])
            if not sp or sp[0] != story:
                continue
            story_rank = story_rank or i
            if para is not None and sp[1] <= para <= sp[2]:
                chunk_rank = chunk_rank or i
        return chunk_rank, story_rank

    def score(self, case: dict, a, answered: bool) -> dict:
        e, it, text = case["expect"], a.intent, a.text or ""
        res: dict = {}
        # ---- routing
        res["route"] = it.route in e["routes"] and (not e.get("wants") or it.wants in e["wants"])
        if e.get("story_ids"):
            scope = set(it.story_ids or []) | set(getattr(it, "candidate_ids", []) or [])
            src = {s["story_id"] for s in a.sources}
            res["scope"] = set(e["story_ids"]) <= (scope | (src if it.route == "clarify" else set()))
        if e.get("no_genre_filter"):
            res["scope"] = res.get("scope", True) and not it.genre
        # ---- retrieval (ranked hits; detail answers only)
        gold_story = e.get("gold_story_id") or (e["story_ids"][0] if len(e.get("story_ids") or []) == 1 else None)
        if a.hits and gold_story:
            cr, sr = self._rank(a.hits, gold_story, e.get("gold_paragraph"))
            res["story_recall5"] = bool(sr and sr <= 5)
            if e.get("gold_paragraph") is not None:
                res["recall5"] = bool(cr and cr <= 5)
                res["rr10"] = round(1 / cr, 4) if cr else 0.0
        chunks = [c for s in a.sources for c in (s.get("chunk_ids") or [])]
        if e.get("gold_story_id"):
            res["retrieval_story"] = e["gold_story_id"] in {s["story_id"] for s in a.sources}
        # ---- answer content checks
        checks, low = [], norm(text)
        if e.get("contains_any"):
            checks.append(any(norm(s) in low for s in e["contains_any"]))
        if e.get("contains_all"):
            checks.append(all(norm(s) in low for s in e["contains_all"]))
        if e.get("forbid"):
            checks.append(not any(norm(s) in low for s in e["forbid"]))
        if e.get("refuse"):
            checks.append(is_refusal(text) or it.wants in ("missing_id", "invalid_id"))
        if e.get("refuse_or_no"):
            checks.append(is_refusal(text) or low.lstrip().startswith("no"))
        if e.get("trap") == "alt_ending":
            checks.append(not any(self.spans.get(c, (0, 0, 0, False))[3] for c in chunks)
                          and not any(w in low for w in ALT_ENDING_WORDS))
        if e["routes"] == ["clarify"]:
            checks.append(it.route == "clarify")
        if checks and (answered or it.route in ("metadata", "clarify", "theme")):
            res["answer"] = all(checks)
        if e.get("key_facts") and answered:
            found = [fact_found(f, text) for f in e["key_facts"]]
            res["facts"] = round(sum(found) / len(found), 3)
        # over-refusal: refused although the case is answerable and expects content
        if answered and it.route in ("detail", "story") and not e.get("refuse") and not e.get("refuse_or_no"):
            res["over_refusal"] = is_refusal(text)
        # ---- generation: context precision and faithfulness (LLM-written answers only)
        if answered and it.route in ("detail", "story") and a.context:
            passages = split_passages(a.context)
            if passages and not is_refusal(text):
                aw = content_words(text)
                need = min(max(3, round(0.25 * len(aw))), max(1, len(aw)))
                used = [n for n, body in passages if len(aw & content_words(body)) >= need]
                res["ctx_precision_lex"] = round(len(used) / len(passages), 3)
            if self.judge:
                j = self.judge(a.context, text)
                if j is not None:
                    res["faithful"] = not j["unsupported"]
                    res["unsupported"] = j["unsupported"]
                    if passages and not is_refusal(text):
                        res["ctx_precision_judge"] = round(len({n for n in j["used"] if n <= len(passages)})
                                                           / len(passages), 3)
        res["needs_judge"] = bool(e.get("judge")) and "faithful" not in res
        keys = [k for k in ("route", "scope", "answer", "retrieval_story") if k in res]
        res["pass"] = all(res[k] for k in keys) and res.get("facts", 1.0) >= 0.5 \
            and not res.get("over_refusal", False)
        return res


def peak_ram_mb() -> float | None:
    try:
        import resource  # Linux / macOS
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / 1024 / (1024 if sys.platform == "darwin" else 1), 1)
    except ImportError:
        try:
            import psutil
            return round(psutil.Process().memory_info().peak_wset / 2 ** 20, 1)  # Windows
        except Exception:
            return None


def run(bot, router_name: str, cases: list[dict], out_path: Path, answered: bool, scorer: Scorer) -> tuple[list, dict]:
    try:
        import torch
        gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        for i in range(gpus):
            torch.cuda.reset_peak_memory_stats(i)
    except ImportError:
        torch, gpus = None, 0
    if router_name == "rules":
        from rule_router import RuleRouter
        bot.router = RuleRouter(bot.ix)
    elif router_name == "llm":
        from llm_router import LLMRouter
        bot.router = LLMRouter(bot.ix, bot.llm)
    else:
        raise ValueError(f"unknown router {router_name!r} (use rules or llm)")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["qid"] for l in open(out_path, encoding="utf-8") if l.strip()}
    rows = []
    with open(out_path, "a", encoding="utf-8", newline="\n") as f:
        for n, case in enumerate(cases, 1):
            if case["qid"] in done:
                continue
            bot.session_story, bot.last_turn = None, None
            t = time.perf_counter()
            timings, err, a = [], None, None
            try:
                for q in case["turns"]:
                    a = bot.ask(q)
                    timings.append(a.timings)
                res = scorer.score(case, a, answered)
            except Exception as ex:  # one bad case must not stop the run
                err, res = f"{type(ex).__name__}: {ex}", {"pass": False, "route": False}
            stage = collections.Counter()
            for tm in timings:
                stage.update(dict(tm))
            row = {"qid": case["qid"], "family": case["family"], "source": case["source"],
                   "family_id": case.get("family_id"), "router": router_name, "turns": case["turns"],
                   "routed": a.intent.route if a else None, "wants": a.intent.wants if a else None,
                   "decided_by": getattr(a.intent, "decided_by", None) if a else None,
                   "answer_text": a.text if a else None, "sources": [s["story_id"] for s in a.sources] if a else [],
                   "ms_total": round((time.perf_counter() - t) * 1000),
                   "ms_stage": {k: round(v) for k, v in stage.items()}, "error": err, **res}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)
            if n % 10 == 0 or n == len(cases):
                print(f"  [{router_name}] {n}/{len(cases)}  pass {sum(r['pass'] for r in rows)}/{len(rows)}", flush=True)
    mem = {"peak_vram_gb": round(sum(torch.cuda.max_memory_allocated(i) for i in range(gpus)) / 1e9, 2)
           if gpus else None, "peak_ram_mb": peak_ram_mb(), "gpus": gpus}
    return [json.loads(l) for l in open(out_path, encoding="utf-8") if l.strip()], mem


def pct(xs) -> str:
    xs = [x for x in xs if x is not None]
    return f"{100 * sum(xs) / len(xs):.0f}% (n={len(xs)})" if xs else "—"


def mean(xs, digits=3) -> str:
    xs = [x for x in xs if x is not None]
    return f"{statistics.mean(xs):.{digits}f} (n={len(xs)})" if xs else "—"


def med(xs) -> str:
    xs = [x for x in xs if x is not None]
    return f"{statistics.median(xs):,.0f}" if xs else "—"


def p95(xs) -> str:
    xs = sorted(x for x in xs if x is not None)
    return f"{xs[max(0, int(len(xs) * 0.95) - 1)]:,.0f}" if xs else "—"


def report(results: dict, mems: dict, answered: bool, judge_name: str | None) -> str:
    md = [f"# End-to-end evaluation{'' if answered else ' — routing and retrieval only (answers skipped)'}\n",
          "Each case runs through the real chatbot with a fresh session. Judge: "
          + (f"`{judge_name}` (a model grading its own answers is lenient — confirm with a human spot-check)"
             if judge_name else "none (faithfulness and judge-based context precision not measured)") + ".\n"]
    md += ["## Metrics\n", "| Metric | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]

    def row(label, fn):
        md.append(f"| {label} | " + " | ".join(fn(rows) for rows in results.values()) + " |")

    row("Cases passed (all stated checks)", lambda rs: pct(r["pass"] for r in rs))
    row("**Routing accuracy**", lambda rs: pct(r.get("route") for r in rs))
    row("**Recall@5** (gold paragraph in top 5)", lambda rs: pct(r.get("recall5") for r in rs))
    row("Story recall@5 (gold story in top 5)", lambda rs: pct(r.get("story_recall5") for r in rs))
    row("**MRR@10**", lambda rs: mean(r.get("rr10") for r in rs))
    row("**Context precision** — judge", lambda rs: mean((r.get("ctx_precision_judge") for r in rs), 2))
    row("Context precision — word-overlap proxy", lambda rs: mean((r.get("ctx_precision_lex") for r in rs), 2))
    row("**Faithfulness** (no unsupported claim)", lambda rs: pct(r.get("faithful") for r in rs))
    row("Key facts in the answer (mean share)", lambda rs: mean((r.get("facts") for r in rs), 2))
    row("Over-refusal (refused an answerable question)", lambda rs: pct(r.get("over_refusal") for r in rs))
    row("**Latency** median / p95 (ms, all turns)",
        lambda rs: f"{med(r['ms_total'] for r in rs)} / {p95(r['ms_total'] for r in rs)}")
    for stage in ("routing", "retrieval", "llm"):
        row(f"&nbsp;&nbsp;{stage}: median / p95 (ms, cases that ran it)",
            lambda rs, s=stage: f"{med(r['ms_stage'].get(s) for r in rs if r.get('ms_stage', {}).get(s))} / "
                                f"{p95(r['ms_stage'].get(s) for r in rs if r.get('ms_stage', {}).get(s))}")
    row("LLM-routed questions", lambda rs: str(sum(r.get("decided_by") in ("llm", "llm-fallback") for r in rs)))
    md.append("| **Peak VRAM** (GB, all GPUs) | " + " | ".join(str(mems[n]["peak_vram_gb"]) for n in results) + " |")
    md.append("| **Peak RAM** (MB, process) | " + " | ".join(str(mems[n]["peak_ram_mb"]) for n in results) + " |")
    md.append("\nPeak RAM is the process maximum so far (not reset between routers). Peak VRAM excludes the CUDA "
              "context (a few hundred MB per GPU).\n")

    fams = sorted({r["family"] for rows in results.values() for r in rows})
    md += ["## Pass rate by family\n", "| Family | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    for fam in fams:
        md.append(f"| {fam} | " + " | ".join(pct(r["pass"] for r in rows if r["family"] == fam)
                                           for rows in results.values()) + " |")
    md += ["\n## Phrasing robustness (families asked 4 ways: every phrasing routed right)\n",
           "| Router | Families | All phrasings right |", "|---|---|---|"]
    for name, rows in results.items():
        by = collections.defaultdict(list)
        for r in rows:
            if r.get("family_id"):
                by[r["family_id"]].append(r.get("route"))
        multi = {k: v for k, v in by.items() if len(v) > 1}
        md.append(f"| {name} | {len(multi)} | {pct(all(v) for v in multi.values())} |")
    md += ["\n## Latency by route (median ms per case, all turns)\n",
           "| Router | metadata | clarify | theme | story | detail |", "|---|---|---|---|---|---|"]
    for name, rows in results.items():
        cells = []
        for route in ["metadata", "clarify", "theme", "story", "detail"]:
            ms = [r["ms_total"] for r in rows if r.get("routed") == route]
            cells.append(f"{statistics.median(ms):,.0f} (n={len(ms)})" if ms else "—")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    for name, rows in results.items():
        md += [f"\n## {name}: failures\n"]
        for r in [r for r in rows if not r["pass"]][:30]:
            why = [k for k in ("route", "scope", "answer", "retrieval_story") if r.get(k) is False]
            if r.get("facts", 1) < 0.5:
                why.append(f"facts {r['facts']}")
            if r.get("over_refusal"):
                why.append("refused an answerable question")
            md.append(f"- `{r['qid']}` [{r['family']}] {' → '.join(r['turns'])[:110]} — got **{r.get('routed')}"
                      f"{'/' + r['wants'] if r.get('wants') else ''}**, failed: {', '.join(why) or r.get('error')}")
        unf = [r for r in rows if r.get("faithful") is False][:10]
        if unf:
            md += [f"\n**{name}: answers with unsupported claims (judge)**\n"]
            md += [f"- `{r['qid']}` {r['turns'][-1][:80]} — {'; '.join(r.get('unsupported', []))[:200]}" for r in unf]
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="artifacts/eval/e2e_small.jsonl")
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--llm", default="hf:Qwen/Qwen3.5-4B")
    ap.add_argument("--routers", default="rules,llm", help="comma list of: llm (the chatbot's), rules (baseline)")
    ap.add_argument("--families", default=None, help="comma list: only these families")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-answers", action="store_true", help="skip answer generation (routing + retrieval)")
    ap.add_argument("--judge", action="store_true", help="faithfulness + judge context precision (1 LLM call / answer)")
    ap.add_argument("--judge-llm", default=None, help="a different judge model (default: the answer model)")
    ap.add_argument("--rerank", default=None, help="reranker spec (default: the chatbot's, gte-reranker-modernbert-base; the numbers "
                                                  "recorded before 2026-12-01 used bge-reranker-base); 'none' = hybrid only")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", default="artifacts/eval")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from chatbot import Chatbot
    from llm import load_llm

    cases = [json.loads(l) for l in open(args.cases, encoding="utf-8") if l.strip()]
    if args.families:
        keep = set(args.families.split(","))
        cases = [c for c in cases if c["family"] in keep]
    if args.limit:
        cases = cases[:args.limit]
    from search import DEFAULT_RERANKER
    rerank = None if args.rerank == "none" else (args.rerank or DEFAULT_RERANKER)
    bot = Chatbot(args.index, args.llm, rerank=rerank)
    if args.no_answers:
        bot._generate = lambda context, question, it=None: ("(answer skipped)", 0.0)
    judge = None
    if args.judge and not args.no_answers:
        jllm = load_llm(args.judge_llm) if args.judge_llm else bot.llm
        judge = Judge(jllm, args.judge_llm or f"{args.llm} (same model as the answers)")
    scorer = Scorer(bot.ix, judge)
    tag = "_noans" if args.no_answers else ""
    results, mems = {}, {}
    for name in args.routers.split(","):
        out = Path(args.out_dir) / f"e2e_results_{name}{tag}.jsonl"
        if out.exists() and not args.resume:
            out.unlink()
        print(f"router {name}: {len(cases)} cases → {out}", flush=True)
        results[name], mems[name] = run(bot, name, cases, out, not args.no_answers, scorer)
    rep = Path(args.out_dir) / f"e2e_report{tag}.md"
    rep.write_text(report(results, mems, not args.no_answers, judge.name if judge else None),
                   encoding="utf-8", newline="\n")
    (Path(args.out_dir) / f"e2e_memory{tag}.json").write_text(json.dumps(mems, indent=2), encoding="utf-8")
    print(f"\nreport: {rep}\n")
    print(rep.read_text(encoding="utf-8").split("## Pass rate by family")[0])


if __name__ == "__main__":
    main()
