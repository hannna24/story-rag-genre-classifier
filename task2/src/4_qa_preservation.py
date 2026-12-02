#!/usr/bin/env python3
"""
4_qa_preservation.py — evidence that Task 2 training does not degrade Task 1 question answering
==============================================================================================

The genre classifier is a LoRA adapter on the chatbot's own Qwen3.5-4B. The base
weights never change, and the adapter is switched on only for classification. This
script tests that claim on the real Task 1 chatbot instead of asserting it.

One process loads the chatbot once (Qwen3.5-4B bf16 + embedder + reranker) and runs
the same Task 1 questions in three modes:

    A  base             the chatbot exactly as submitted for Task 1 (no adapter)
    B  adapter off      the Task 2 adapter attached (PeftModel), every LLM call inside
                        `disable_adapter()` — how the combined system serves Task 1
    C  adapter on       the same, adapter active — what Task 1 would get without the switch

Expected: B is identical to A (same raw output scores, same routes, same answers,
word for word: decoding is greedy); C differs, which shows that the switch is what
protects Task 1, not luck. The chatbot's router is the same LLM, so C also shows
whether a genre-trained adapter breaks routing (the router answers in JSON).

Measured
--------
1. Raw check: the model's next-token scores (logits) on fixed prompts, A vs B and
   A vs C — max absolute difference. B should be exactly 0.
2. Task 1 metrics per mode, by the end-to-end evaluation of Task 1 (src/eval/eval_e2e.py,
   unchanged): pass rate, route accuracy, key-fact recall, answer checks, over-refusal,
   router fallbacks, latency.
3. Per question: is the route / the answer text identical to mode A?

Question set: a stratified 40-case subset of the 81-case end-to-end set
(task1/artifacts/eval/e2e_small.jsonl): every family kept, sizes proportional, seed 42.
No LLM judge (faithfulness scoring would double the time; identical answers in B
are stronger evidence than a judge score).

Output (task2/artifacts/qa_preservation/): cases_40.jsonl, results_{A,B,C}.jsonl,
logit_check.json, report.md. Each mode appends per case, so a rerun continues.

Usage (GPU; Kaggle 2× T4 — the chatbot peaks at ~12 GB over both cards)
-----
    python task2/src/4_qa_preservation.py --adapter task2/artifacts/qlora_3ep/adapters/epoch_3
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "task1" / "src" / "chatbot"), str(ROOT / "task1" / "src" / "retrieval"), str(ROOT / "task1" / "src" / "eval")]

MODES = {"A": "base (no adapter)", "B": "adapter loaded, switched off", "C": "adapter on"}

# Fixed prompts for the raw check: short and long (the long one exercises the
# Gated DeltaNet layers over ~2K tokens, where LoRA also sits).
def check_prompts(stories_path: Path) -> list[list[dict]]:
    story = next(s for s in map(json.loads, open(stories_path, encoding="utf-8")) if s["valid"])["clean"]
    return [
        [{"role": "user", "content": "Who is the main character of a story usually called?"}],
        [{"role": "system", "content": "Answer only from the passages."},
         {"role": "user", "content": f"Passages:\n\n{story[:9000]}\n\nQuestion: What happens at the end?"}],
        [{"role": "user", "content": 'Reply with JSON only: {"route": "detail"}'}],
    ]


def last_logits(llm, messages: list[dict]):
    torch = llm.torch
    prompt = llm.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    enc = llm.tok(prompt, return_tensors="pt").to(llm.model.device)
    with torch.no_grad():
        return llm.model(**enc).logits[0, -1].float().cpu()


def subset(cases: list[dict], n: int, seed: int) -> list[dict]:
    """n cases, every family kept, sizes proportional to the family (largest remainder)."""
    fam: dict[str, list[dict]] = collections.defaultdict(list)
    for c in cases:
        fam[c["family"]].append(c)
    quota = {f: max(1, n * len(v) / len(cases)) for f, v in fam.items()}
    take = {f: int(q) for f, q in quota.items()}
    for f in sorted(quota, key=lambda f: quota[f] - take[f], reverse=True):
        if sum(take.values()) >= n:
            break
        take[f] += 1
    while sum(take.values()) > n:  # the max(1, …) floor can overshoot: trim the largest families
        f = max(take, key=lambda f: take[f])
        take[f] -= 1
    rng = random.Random(seed)
    out = []
    for f in sorted(fam):
        out += rng.sample(fam[f], take[f])
    return out


def summary(rows: list[dict]) -> dict:
    def share(key):
        xs = [r[key] for r in rows if key in r and r[key] is not None]
        return (sum(xs) / len(xs), len(xs)) if xs else (None, 0)
    facts = [r["facts"] for r in rows if "facts" in r]
    rr = [r["rr10"] for r in rows if "rr10" in r]  # eval_e2e: 1 / rank of the gold chunk in the top 10, 0 if absent
    return {"n": len(rows), "pass": share("pass"), "route": share("route"), "answer": share("answer"),
            "over_refusal": share("over_refusal"), "recall5": share("recall5"),
            "mrr10": (sum(rr) / len(rr), len(rr)) if rr else (None, 0),
            "facts_mean": (sum(facts) / len(facts), len(facts)) if facts else (None, 0),
            "fallbacks": sum(r.get("decided_by") == "llm-fallback" for r in rows),
            "errors": sum(bool(r.get("error")) for r in rows),
            "median_s": statistics.median(r["ms_total"] for r in rows) / 1000 if rows else None}


def report(res: dict[str, list[dict]], logit: dict, mems: dict, adapter: str, n_cases: int) -> str:
    fmt = lambda v: "—" if v[0] is None else f"{100 * v[0]:.0f}% (n={v[1]})"
    S = {m: summary(r) for m, r in res.items()}
    base = {r["qid"]: r for r in res.get("A", [])}
    lines = ["# Task 2 — Task 1 question answering before / after classification training", "",
             f"Adapter: `{adapter}`. {n_cases} Task 1 end-to-end cases (stratified subset of the 81-case set), "
             "full answers, greedy decoding, no LLM judge. Script: `task2/src/4_qa_preservation.py`.", "",
             "## 1. Raw model output (next-token logits on fixed prompts)", "",
             "| Prompt | max abs. difference A vs B | max abs. difference A vs C |", "|---|---|---|"]
    for i, (b, c) in enumerate(zip(logit.get("A_vs_B", []), logit.get("A_vs_C", [])), 1):
        lines.append(f"| {i} | {b:.3g} | {c:.3g} |")
    lines += ["", "## 2. Task 1 metrics", "",
              "| | " + " | ".join(f"{m}: {MODES[m]}" for m in res) + " |",
              "|---|" + "---|" * len(res)]
    rows = [("Pass (all checks)", lambda s: fmt(s["pass"])), ("Route correct", lambda s: fmt(s["route"])),
            ("Recall@5 (gold paragraph in top-5 chunks)", lambda s: fmt(s["recall5"])),
            ("MRR@10", lambda s: "—" if s["mrr10"][0] is None else f"{s['mrr10'][0]:.3f} (n={s['mrr10'][1]})"),
            ("Answer checks", lambda s: fmt(s["answer"])),
            ("Key facts found (mean)", lambda s: "—" if s["facts_mean"][0] is None
             else f"{s['facts_mean'][0]:.2f} (n={s['facts_mean'][1]})"),
            ("Over-refusals", lambda s: fmt(s["over_refusal"])), ("Router fallbacks", lambda s: str(s["fallbacks"])),
            ("Errors", lambda s: str(s["errors"])), ("Median seconds / question", lambda s: f"{s['median_s']:.1f}")]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(S[m]) for m in res) + " |")
    lines.append("| Peak VRAM (GB, sum of GPUs) | " + " | ".join(str(mems.get(m, {}).get("peak_vram_gb")) for m in res) + " |")
    lines.append("| Peak RAM (MB, process maximum so far — not reset between modes) | "
                 + " | ".join(str(mems.get(m, {}).get("peak_ram_mb")) for m in res) + " |")
    lines += ["", "Faithfulness was not judged (no LLM judge, to save GPU time). Where mode B's answers are "
              "identical to mode A's word for word (section 3), its faithfulness is identical by construction."]
    lines += ["", "## 3. Same as mode A, question by question", "", "| Mode | Same route | Same answer text |", "|---|---|---|"]
    for m in res:
        if m == "A":
            continue
        pairs = [(base[r["qid"]], r) for r in res[m] if r["qid"] in base]
        same_route = sum(a["routed"] == b["routed"] and a["wants"] == b["wants"] for a, b in pairs)
        same_text = sum(a["answer_text"] == b["answer_text"] for a, b in pairs)
        lines.append(f"| {m} | {same_route} / {len(pairs)} | {same_text} / {len(pairs)} |")
    if "C" in res:
        diff = [(base[r["qid"]], r) for r in res["C"] if r["qid"] in base and base[r["qid"]]["answer_text"] != r["answer_text"]]
        lines += ["", "## 4. How the answers change with the adapter on (first 8 differences)", ""]
        for a, c in diff[:8]:
            lines += [f"**{a['turns'][-1]}**", f"- A ({a['routed']}): {str(a['answer_text'])[:300]}",
                      f"- C ({c['routed']}): {str(c['answer_text'])[:300]}", ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="the Task 2 LoRA adapter dir")
    ap.add_argument("--cases", default="task1/artifacts/eval/e2e_small.jsonl")
    ap.add_argument("--n", type=int, default=40, help="stratified subset size (0 = all cases)")
    ap.add_argument("--index", default="task1/artifacts/index_shift")
    ap.add_argument("--stories", default="task1/artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--llm", default="hf:Qwen/Qwen3.5-4B")
    ap.add_argument("--rerank", default=None,
                    help="reranker spec; default bge-reranker-base, the one the recorded results (2026-11-28) "
                         "were made with, so a rerun reproduces them. Task 1's default became "
                         "gte-reranker-modernbert-base on 2026-12-01; pass it to test that system")
    ap.add_argument("--modes", default="A,B,C")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="task2/artifacts/qa_preservation")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from chatbot import Chatbot
    from eval_e2e import Scorer, run
    from search import BASELINE_RERANKER

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(l) for l in open(args.cases, encoding="utf-8") if l.strip()]
    if args.n:
        cases = subset(cases, args.n, args.seed)
    with open(out / f"cases_{len(cases)}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(cases)} cases: " + ", ".join(f"{k} {v}" for k, v in sorted(collections.Counter(c['family'] for c in cases).items())),
          flush=True)

    bot = Chatbot(args.index, args.llm, rerank=args.rerank or BASELINE_RERANKER)
    scorer = Scorer(bot.ix, None)
    llm = bot.llm
    plain_generate = llm.generate
    prompts = check_prompts(Path(args.stories))
    modes = args.modes.split(",")
    res, mems, logits = {}, {}, {}

    # ---- A: the Task 1 chatbot as submitted
    logits["A"] = [last_logits(llm, p) for p in prompts]
    if "A" in modes:
        t = time.perf_counter()
        print(f"\n== mode A: {MODES['A']}", flush=True)
        res["A"], mems["A"] = run(bot, "llm", cases, out / "results_A.jsonl", True, scorer)
        print(f"   {time.perf_counter() - t:.0f}s", flush=True)

    # ---- attach the adapter once; B and C differ only in the switch
    from peft import PeftModel
    peft = PeftModel.from_pretrained(llm.model, args.adapter).eval()
    n_lora = sum(1 for n, _ in peft.named_modules() if n.endswith("lora_A"))
    if n_lora == 0:
        raise SystemExit(f"adapter {args.adapter} attached to no layer — B and C would equal A trivially")
    llm.model = peft
    print(f"\nadapter {args.adapter}: {n_lora} LoRA layers attached", flush=True)

    def generate_adapter_off(messages, max_new_tokens=200):
        with peft.disable_adapter():
            return plain_generate(messages, max_new_tokens)

    with peft.disable_adapter():
        logits["B"] = [last_logits(llm, p) for p in prompts]
    logits["C"] = [last_logits(llm, p) for p in prompts]
    check = {"A_vs_B": [float((a - b).abs().max()) for a, b in zip(logits["A"], logits["B"])],
             "A_vs_C": [float((a - c).abs().max()) for a, c in zip(logits["A"], logits["C"])]}
    (out / "logit_check.json").write_text(json.dumps(check, indent=2))
    print(f"raw check: max |A−B| per prompt {check['A_vs_B']} · max |A−C| {check['A_vs_C']}", flush=True)

    if "B" in modes:
        llm.generate = generate_adapter_off  # the router and the answers both go through this
        t = time.perf_counter()
        print(f"\n== mode B: {MODES['B']}", flush=True)
        res["B"], mems["B"] = run(bot, "llm", cases, out / "results_B.jsonl", True, scorer)
        print(f"   {time.perf_counter() - t:.0f}s", flush=True)
    if "C" in modes:
        llm.generate = plain_generate  # adapter active
        t = time.perf_counter()
        print(f"\n== mode C: {MODES['C']}", flush=True)
        res["C"], mems["C"] = run(bot, "llm", cases, out / "results_C.jsonl", True, scorer)
        print(f"   {time.perf_counter() - t:.0f}s", flush=True)

    rep = report(res, check, mems, args.adapter, len(cases))
    (out / "report.md").write_text(rep, encoding="utf-8", newline="\n")
    (out / "memory.json").write_text(json.dumps(mems, indent=2))
    print("\n" + rep)


if __name__ == "__main__":
    main()
