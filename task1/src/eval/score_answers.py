#!/usr/bin/env python3
"""
score_answers.py — Task 1 experiment: does a better-ranked prompt give better ANSWERS?
====================================================================================

The retrieval tests (docs/task1_reranker_test.md) showed that gte-reranker-modernbert-base puts the right
passage in front of the answer model far more often than bge-reranker-base on the harder questions. They
measured the SEARCH only; no answer was ever written for these questions. This script writes them.

The design and the decision rule are in docs/task1_reranker_e2e.md and were fixed before this ran.

What it runs
------------
* "hard" stage — 358 questions, each through the chatbot's own DETAIL pipeline with each reranker in turn:
      hybrid search (BM25 + dense, RRF) -> reranker -> top 4 chunks + 1 neighbour each side -> Qwen3.5-4B.
  The questions are the 106 paired items (61 that the reranker was chosen on + 45 held-out ones) in their three
  phrasings (original / reworded / no name) plus the 40 false-premise questions. The ROUTER IS BYPASSED
  (route forced to "detail"): this test is about the reranker, not about whether a vague question is sent to
  the detail route (that is a separate question, the "ask back" step). Everything else is the chatbot as
  shipped: k = 4, window = 1, the same prompt, greedy decoding, max_new_tokens 200.
* "regression" stage — the 40 chatbot cases of the Task 2 QA check (all 21 question families, router in the
  loop) with each reranker, scored by eval_e2e.py's own Scorer: does the switch break anything that worked?

Both rerankers stay loaded and the two answers for one question are written one after the other, in a fixed
shuffled order, so a run that is cut short still holds a balanced paired sample. Every answer is appended to
the file as it is made; a rerun skips what is already there (Colab sessions end).

Nothing here judges an answer. src/eval/claude_judge.py does that afterwards (blind to the reranker), and
src/eval/analyze_answers.py applies the rule.

Two GPUs (Kaggle T4 x2): split the work in two processes, one per GPU
    CUDA_VISIBLE_DEVICES=0 python src/eval/score_answers.py --shard 0/2 &
    CUDA_VISIBLE_DEVICES=1 python src/eval/score_answers.py --shard 1/2 &
    wait; python src/eval/score_answers.py --merge-shards 2
Shard K takes every 2nd question of the shuffled list (so each half has the same mix of types) and runs the regression
cases for one of the two systems; each writes its own files (answers.shardK.jsonl), and `--merge-shards` joins them
into the answers.jsonl that claude_judge.py and analyze_answers.py read. The answers themselves do not depend on how
the work was split: a question's prompt and answer are the same whichever process makes them.

Usage
-----
    python src/eval/score_answers.py --smoke                 # 8 questions + 3 regression cases, ~3 min on a T4
    python src/eval/score_answers.py                         # everything, about 1.5-2 h on a T4
    python src/eval/score_answers.py --llm stub --stages hard --limit 3   # no LLM: wiring check on any machine
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "chatbot"), str(SRC / "retrieval"), str(SRC / "eval")]
import score_retrieval as sr  # noqa: E402
from search import BASELINE_RERANKER, GTE_RERANKER  # noqa: E402

# the "before" and the "after" of the comparison; short names are used in every file and table (pinned to the two
# models by name, so the comparison stays reproducible whatever the chatbot's default is: gte since 2026-12-01)
SYSTEMS = {"bge-reranker-base": BASELINE_RERANKER, "gte-reranker-modernbert-base": GTE_RERANKER}
# (split name, question files). The 61 selection pairs are the ones the reranker was chosen on; the 45 held-out
# pairs come from paragraphs nobody had used (docs/task1_reranker_test.md, confirmation).
SOURCES = [("selection", ["artifacts/eval/questions_hard.jsonl", "artifacts/eval/questions_false_premise.jsonl"]),
           ("held-out", ["artifacts/eval/questions_hard_heldout.jsonl"])]
TYPES = ("original", "reworded", "no_name", "false_premise")


def build_questions(seed: int = 42) -> list[dict]:
    """The 358 questions, in a fixed shuffled order. A pair counts only if it has all three versions and no
    writer flag (`sr.paired_ids`, exactly as in the retrieval analysis); every false-premise question is kept."""
    out: list[dict] = []
    for split, paths in SOURCES:
        qs = sr.load_questions(paths, 0)
        paired = sr.paired_ids([{"pair_id": q.get("pair_id") or q["qid"], "set": q["question_type"],
                                 "pair_note": q.get("pair_note")} for q in qs])
        for q in qs:
            if q["question_type"] == "false_premise" or (q.get("pair_id") or q["qid"]) in paired:
                out.append({**q, "split": split})
    random.Random(seed).shuffle(out)
    return out


def sanitize_jsonl(path: Path) -> int:
    """Drop lines that are not valid JSON (the last line of a file whose writer was killed mid-write) and make
    sure the file ends with a newline, so the resume logic neither crashes on it nor appends onto a broken line.
    Returns the number of lines dropped."""
    if not path.exists():
        return 0
    good, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            json.loads(line)
            good.append(line)
        except json.JSONDecodeError:
            dropped += 1
    path.write_text("".join(g + "\n" for g in good), encoding="utf-8", newline="\n")
    if dropped:
        print(f"  {path.name}: dropped {dropped} unreadable line(s) from an interrupted write", flush=True)
    return dropped


def smoke_subset(qs: list[dict], per_type: int = 2) -> list[dict]:
    """The first `per_type` questions of each type (in the shuffled order): every code path, a few minutes."""
    got = {t: [q for q in qs if q["question_type"] == t][:per_type] for t in TYPES}
    keep = {q["qid"] for v in got.values() for q in v}
    return [q for q in qs if q["qid"] in keep]


# --------------------------------------------------------------------------- #
def forced_detail(bot, q: dict):
    """The chatbot's DETAIL handler on a question, with no routing and no memory of an earlier question."""
    from db_checks import Intent

    bot.session_story, bot.last_turn = None, None
    return bot._detail(Intent(route="detail", question=q["question"], decided_by="forced-detail"))


def load_rerankers() -> dict:
    """Both rerankers, loaded once and kept (0.3-0.6 GB each). SearchIndex.rerank() keeps the one in
    `ix._reranker` as long as its spec equals `bot.rerank`, so switching system = setting both, no reload."""
    from rerank import Reranker

    return {name: Reranker(spec) for name, spec in SYSTEMS.items()}


def use_reranker(bot, rrs: dict, name: str) -> None:
    bot.ix._reranker = rrs[name]
    bot.rerank = SYSTEMS[name]


def time_reranker_calls(rrs: dict) -> dict:
    """Wrap each reranker's score() to remember the time of its last call (the pipeline's `retrieval` timing
    mixes search and rerank; the reranker is the part that differs between the systems)."""
    last: dict = {}
    for name, rr in rrs.items():
        orig = rr.score

        def timed(query, docs, _o=orig, _n=name):
            t = time.perf_counter()
            out = _o(query, docs)
            last[_n] = (round((time.perf_counter() - t) * 1000, 1), len(docs))
            return out

        rr.score = timed
    return last


# --------------------------------------------------------------------------- #
def hard_stage(bot, rrs, questions: list[dict], out_path: Path, gold, last_rerank: dict) -> list[dict]:
    done = set()
    sanitize_jsonl(out_path)
    if out_path.exists():
        done = {(r["system"], r["qid"]) for r in sr.read_jsonl(out_path)}
    todo = [q for q in questions if any((s, q["qid"]) not in done for s in SYSTEMS)]
    print(f"hard stage: {len(questions)} questions x {len(SYSTEMS)} systems, "
          f"{len(questions) * len(SYSTEMS) - len(done & {(s, q['qid']) for s in SYSTEMS for q in questions})} answers to write", flush=True)
    tally = {s: [0, 0] for s in SYSTEMS}  # [gold in prompt, with gold] per system, over this run, for the progress line
    t_start = time.perf_counter()
    with open(out_path, "a", encoding="utf-8", newline="\n") as f:
        for n, q in enumerate(todo, 1):
            for name in SYSTEMS:
                if (name, q["qid"]) in done:
                    continue
                use_reranker(bot, rrs, name)
                t = time.perf_counter()
                err, a = None, None
                try:
                    a = forced_detail(bot, q)
                except Exception as ex:  # one bad question must not stop a two-hour run
                    err = f"{type(ex).__name__}: {ex}"
                has_gold = q.get("gold_paragraph") is not None
                hits = [[h["chunk_id"], round(float(h["score"]), 5)] for h in a.hits] if a else []
                ctx = [c for s in a.sources for c in s["chunk_ids"]] if a else []
                rec = {"qid": q["qid"], "system": name, "type": q["question_type"], "split": q["split"],
                       "pair_id": q.get("pair_id") or q["qid"], "story_id": q["story_id"], "question": q["question"],
                       "answer": a.text if a else None, "error": err, "hits": hits, "ctx_chunk_ids": ctx,
                       "context": a.context if a else "",
                       "ctx_sha": hashlib.sha1((a.context if a else "").encode()).hexdigest()[:12],
                       "gold_in_ctx": any(gold.covers(c, q) for c in ctx) if has_gold else None,
                       "gold_top5": any(gold.covers(h[0], q) for h in hits[:5]) if has_gold else None,
                       "ms_retrieval": round(a.timings.get("retrieval", 0)) if a else None,
                       "ms_rerank": last_rerank.get(name, (None, None))[0] if a else None,
                       "n_pool": last_rerank.get(name, (None, None))[1] if a else None,
                       "ms_llm": round(a.timings.get("llm", 0)) if a else None,
                       "ms_total": round((time.perf_counter() - t) * 1000), "warm": n > 2}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if has_gold and a:
                    tally[name][0] += bool(rec["gold_in_ctx"])
                    tally[name][1] += 1
            if n % 10 == 0 or n == len(todo):
                el = time.perf_counter() - t_start
                print(f"  [{n}/{len(todo)}] {el / 60:.1f} min, ~{el / n * (len(todo) - n) / 60:.0f} min left | gold passage in the prompt so far: "
                      + "  ".join(f"{s} {v[0]}/{v[1]}" for s, v in tally.items()), flush=True)
    return sr.read_jsonl(out_path)


def regression_stage(bot, rrs, cases_path: Path, out_dir: Path, limit: int, systems: list[str] | None = None) -> dict:
    """The 40 chatbot cases (router in the loop) with each reranker, scored by eval_e2e's Scorer.
    `systems` = only these (a shard runs one system's cases; each system's file is then made by exactly one process)."""
    from eval_e2e import Scorer, run

    cases = sr.read_jsonl(cases_path)
    if limit:
        cases = cases[:limit]
    scorer = Scorer(bot.ix, None)  # no judge: faithfulness is not what this stage asks
    summary = {}
    for name in (systems or list(SYSTEMS)):
        use_reranker(bot, rrs, name)
        t = time.perf_counter()
        sanitize_jsonl(out_dir / f"regression_{name}.jsonl")  # eval_e2e.run() resumes from this file
        print(f"\nregression: {len(cases)} cases with {name}", flush=True)
        rows, mem = run(bot, "llm", cases, out_dir / f"regression_{name}.jsonl", True, scorer)
        summary[name] = {"n": len(rows), "passed": sum(bool(r.get("pass")) for r in rows), "mem": mem,
                         "seconds": round(time.perf_counter() - t)}
        print(f"  {name}: pass {summary[name]['passed']}/{summary[name]['n']} in {summary[name]['seconds']} s", flush=True)
    return summary


# --------------------------------------------------------------------------- #
def parse_shard(text: str | None) -> tuple[int, int] | None:
    """'1/2' -> (1, 2)"""
    if not text:
        return None
    k, _, n = text.partition("/")
    k, n = int(k), int(n)
    if not 0 <= k < n:
        raise SystemExit(f"--shard {text!r}: need 0 <= K < N")
    return k, n


def merge_shards(out_dir: Path, n: int) -> None:
    """answers.shard0..N-1.jsonl -> answers.jsonl (in the order of questions_used.jsonl) and the shards' run infos ->
    answers_run_info.json. Says exactly what is missing, so a half-finished run is never mistaken for a whole one."""
    rows: dict = {}
    for k in range(n):
        p = out_dir / f"answers.shard{k}.jsonl"
        sanitize_jsonl(p)
        for r in (sr.read_jsonl(p) if p.exists() else []):
            rows[(r["system"], r["qid"])] = r
    qs = sr.read_jsonl(out_dir / "questions_used.jsonl")
    order = {q["qid"]: i for i, q in enumerate(qs)}
    merged = sorted(rows.values(), key=lambda r: (order.get(r["qid"], 10 ** 9), r["system"]))
    with open(out_dir / "answers.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    missing = [(s, q["qid"]) for q in qs for s in SYSTEMS if (s, q["qid"]) not in rows]
    print(f"merged {n} shards: {len(merged)} answers for {len(qs)} questions x {len(SYSTEMS)} systems; missing {len(missing)}"
          + (f" (e.g. {missing[:3]})" if missing else ""))
    infos = [json.loads((out_dir / f"answers_run_info.shard{k}.json").read_text(encoding="utf-8"))
             for k in range(n) if (out_dir / f"answers_run_info.shard{k}.json").exists()]
    if not infos:
        print("no shard run infos found: answers_run_info.json not written")
        return
    info = dict(infos[0])
    info["shards"] = n
    info["shard_info"] = [{"shard": i["args"].get("shard"), "wall_s": i["wall_s_this_run"], "reranker_dtype": i["reranker_dtype"],
                           "peak_vram_gb": i["hardware"].get("peak_vram_gb"), "llm_dtype": i.get("llm_dtype")} for i in infos]
    info["wall_s_this_run"] = max(i["wall_s_this_run"] for i in infos)  # the shards ran side by side
    info["hardware"] = {**infos[0]["hardware"], "peak_vram_gb": max((i["hardware"].get("peak_vram_gb") or 0) for i in infos)}
    info["regression"] = {s: v for i in infos for s, v in (i.get("regression") or {}).items()}
    info["reranker_dtype"] = infos[0]["reranker_dtype"] if all(i["reranker_dtype"] == infos[0]["reranker_dtype"] for i in infos) \
        else {"shards_differ": [i["reranker_dtype"] for i in infos]}
    (out_dir / "answers_run_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(f"wall time {info['wall_s_this_run'] / 60:.1f} min (the longest shard); peak VRAM per shard "
          f"{[s['peak_vram_gb'] for s in info['shard_info']]} GB; reranker precision {info['reranker_dtype']}")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="hard,regression", help="comma list of: hard, regression")
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--llm", default="hf:Qwen/Qwen3.5-4B", help="hf:<hub id>, or 'stub' (no model: checks the wiring)")
    ap.add_argument("--cases", default="../task2/artifacts/qa_preservation/cases_40.jsonl")
    ap.add_argument("--out-dir", default="artifacts/eval/answers")
    ap.add_argument("--k", type=int, default=4, help="chunks given to the answer model (the shipped default is 4)")
    ap.add_argument("--window", type=int, default=1, help="neighbours each side (the shipped default is 1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="first N questions / cases only (after the shuffle)")
    ap.add_argument("--smoke", action="store_true", help="2 questions of each type + 3 regression cases")
    ap.add_argument("--shard", default=None, help="K/N: this process does every N-th question (and the regression cases of "
                                                 "system K mod 2); give each process its own GPU (CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--merge-shards", type=int, default=0, metavar="N", help="join answers.shard0..N-1.jsonl and exit (no model)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    stages = args.stages.split(",")
    out_dir = Path(args.out_dir)
    # smoke and stub runs get their own folders: answers from a stub (or a partial smoke run) must never be
    # picked up as "already done" by the real run, which skips every (system, question) found in its file
    if args.llm == "stub":
        out_dir = out_dir / "stub"
    if args.smoke:
        out_dir = out_dir / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_shards:
        merge_shards(out_dir, args.merge_shards)
        return
    t_start = time.perf_counter()
    shard = parse_shard(args.shard)

    questions = build_questions(args.seed)
    if args.smoke:
        questions = smoke_subset(questions)
    elif args.limit:
        questions = questions[:args.limit]
    by_type = {t: sum(q["question_type"] == t for q in questions) for t in TYPES}
    print(f"{len(questions)} questions {by_type}; systems: {', '.join(SYSTEMS)}", flush=True)
    tmp = out_dir / f"questions_used.jsonl.{os.getpid()}.tmp"  # every shard writes the same list; replace() is atomic
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    os.replace(tmp, out_dir / "questions_used.jsonl")
    mine = questions[shard[0]::shard[1]] if shard else questions  # this process's questions (all of them if not split)
    suffix = f".shard{shard[0]}" if shard else ""
    if shard:
        print(f"shard {shard[0]}/{shard[1]}: {len(mine)} of the {len(questions)} questions; files end in {suffix}", flush=True)

    from chatbot import Chatbot

    stub = args.llm == "stub"
    bot = Chatbot(args.index, "none" if stub else args.llm, rerank=BASELINE_RERANKER, k=args.k, window=args.window)  # use_reranker() sets each system's
    if stub:  # no model: the answer is the start of the first passage, so every other part runs for real
        bot._generate = lambda context, question, it=None: ("(stub) " + context.split("\n", 1)[-1][:120], 0.0)
    rrs = load_rerankers()
    print("rerankers loaded: " + ", ".join(f"{n} ({r.dtype})" for n, r in rrs.items()), flush=True)
    last_rerank = time_reranker_calls(rrs)

    info: dict = {"args": vars(args), "systems": SYSTEMS, "n_questions": len(questions), "by_type": by_type,
                  "k": bot.k, "window": bot.window, "max_new_tokens": bot.max_new_tokens}
    if "hard" in stages:
        from analyze_hard_set import Index as GoldIndex

        gold = GoldIndex(args.index)  # which chunks cover a question's gold paragraph
        hard_stage(bot, rrs, mine, out_dir / f"answers{suffix}.jsonl", gold, last_rerank)
    if "regression" in stages:
        names = list(SYSTEMS)
        mine_systems = [s for i, s in enumerate(names) if not shard or i % shard[1] == shard[0]]  # one system per shard
        info["regression"] = regression_stage(bot, rrs, Path(args.cases), out_dir,
                                              3 if args.smoke else args.limit, mine_systems)
    info["reranker_dtype"] = {n: r.dtype for n, r in rrs.items()}  # read AFTER the run: a fp16 overflow switches to fp32
    info["wall_s_this_run"] = round(time.perf_counter() - t_start, 1)
    info["hardware"] = sr.hardware()
    try:
        info["llm_dtype"] = str(next(bot.llm.model.parameters()).dtype)
    except Exception:
        info["llm_dtype"] = None
    (out_dir / f"answers_run_info{suffix}.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(f"\ndone in {info['wall_s_this_run'] / 60:.1f} min; peak VRAM {info['hardware'].get('peak_vram_gb')} GB; "
          f"reranker precision {info['reranker_dtype']}\nanswers: {out_dir}/answers{suffix}.jsonl", flush=True)


if __name__ == "__main__":
    main()
