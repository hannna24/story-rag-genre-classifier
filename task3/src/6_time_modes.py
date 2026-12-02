"""Task 3, step 5f — time the UI modes on CPU: Lookup (SQLite only) and Summarize (SQLite → LLM, cached).

Lookup: 10 typical inputs (id, missing id, invalid id, genre, partial genre, exact / partial / duplicate
title, no match), each run --reps times after one warm-up; median and p95 per input. No server needed:
the point of the mode is that nothing but SQLite is touched (checked: the embedder and reranker are
never loaded).

Summarize: 4 stories by length — the median flash fiction, the median full story, a long one (41st
longest) and the longest (3,630 tokens) — with the deployment LLM server (Qwen3.5-4B Q4_K_M, step 5e
settings: 2 slots × 6,144 ctx, --cache-ram 0, --ctx-checkpoints 8, genre adapter at scale 0). Each is
requested twice from a fresh summary cache: the first request streams (time to first token + total,
prompt tokens), the second must come from the cache. Summaries are saved for a read.

Usage: python task3/src/6_time_modes.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("task1/src/chatbot", "task1/src/retrieval"):
    sys.path.insert(0, str(ROOT / p))
_spec = importlib.util.spec_from_file_location("smoke", HERE / "1_cpu_smoke_test.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)

LOOKUPS = ["457580", "id 297904", "523", "308506", "Science Fiction", "Romance",
           "Eldoria's Enchanted Whispers", "cosmic rift", "The Voyage of the Sea Serpent", "qqqq zzzz"]


def pick_stories(db_path: Path) -> list[dict]:
    db = sqlite3.connect(str(db_path))
    q = "SELECT story_id, title, tokens_qwen3, story_type FROM stories WHERE valid=1 AND story_type=? " \
        "ORDER BY tokens_qwen3 LIMIT 1 OFFSET ?"
    n_flash = db.execute("SELECT COUNT(*) FROM stories WHERE valid=1 AND story_type='flash_fiction'").fetchone()[0]
    n_full = db.execute("SELECT COUNT(*) FROM stories WHERE valid=1 AND story_type='full_story'").fetchone()[0]
    rows = [db.execute(q, ("flash_fiction", n_flash // 2)).fetchone(),
            db.execute(q, ("full_story", n_full // 2)).fetchone(),
            db.execute(q, ("full_story", n_full - 41)).fetchone(),
            db.execute(q, ("full_story", n_full - 1)).fetchone()]
    return [dict(zip(("story_id", "title", "tokens", "type"), r)) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, default=Path("task3/runtime/llama-b12845"))
    ap.add_argument("--model", type=Path, default=Path("task3/models/qwen3.5-4b-q4km/Qwen3.5-4B-Q4_K_M.gguf"))
    ap.add_argument("--lora", type=Path, default=Path("task3/models/genre-lora/genre-lora-qlora3ep-epoch3-f16.gguf"))
    ap.add_argument("--index", default="task1/artifacts/index_shift")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--out", type=Path, default=Path("task3/artifacts/modes"))
    ap.add_argument("--report", type=Path, default=Path("task3/docs/step5f_modes_timing.md"))
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.out.mkdir(parents=True, exist_ok=True)

    from chatbot import Chatbot
    from modes import SummaryCache, lookup, summarize

    res: dict = {"hardware": smoke.hardware_info(), "lookup": [], "summarize": []}
    # ---------------- Lookup: no model at all ----------------
    bot = Chatbot(args.index, "none", rerank=None)
    for qtext in LOOKUPS:
        lookup(bot, qtext)  # warm-up (SQLite page cache)
        ms = []
        for _ in range(args.reps):
            t = time.perf_counter()
            a = lookup(bot, qtext)
            ms.append((time.perf_counter() - t) * 1000)
        ms.sort()
        res["lookup"].append({"input": qtext, "kind": a.intent.wants, "median_ms": round(statistics.median(ms), 2),
                              "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 2), "n_sources": len(a.sources),
                              "answer_start": a.text[:80]})
        print(f"lookup {qtext!r}: {res['lookup'][-1]['median_ms']} ms ({a.intent.wants})", flush=True)
    res["lookup_loaded_models"] = {"embedder": bot.ix._encode is not None,
                                   "reranker": getattr(bot.ix, "_reranker", None) is not None}

    # ---------------- Summarize: LLM server, cached ----------------
    cache_file = args.out / "summaries.db"
    if cache_file.exists():
        cache_file.unlink()
    cache = SummaryCache(cache_file)
    cmd = [str(args.bin / f"llama-server{smoke.EXE}"), "-m", str(args.model), "-t", "8", "-c", "12288",
           "-np", "2", "--port", str(args.port), "--jinja", "--checkpoint-min-step", "256",
           "--cache-ram", "0", "--ctx-checkpoints", "8", "--lora", str(args.lora), "--lora-init-without-apply"]
    proc = subprocess.Popen(cmd, stdout=open(args.out / "server.log", "w", encoding="utf-8"),
                            stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{args.port}"
    try:
        res["server_load_s"] = round(smoke.wait_ready(url, proc, timeout=900), 1)
        bot = Chatbot(args.index, f"llamacpp:{url}", rerank=None)
        t = time.perf_counter()
        bot.llm.generate([{"role": "user", "content": "Say OK."}], 4)  # warm-up: pages the weights in
        res["warmup_s"] = round(time.perf_counter() - t, 1)
        first: list = [None]
        bot.on_token = lambda piece: first.__setitem__(0, first[0] or time.perf_counter())
        for st in pick_stories(Path(args.index) / "stories.db"):
            row = {**st}
            for attempt in ("first", "repeat"):
                first[0] = None
                t = time.perf_counter()
                a = summarize(bot, str(st["story_id"]), cache)
                total = time.perf_counter() - t
                row[attempt] = {"total_s": round(total, 2),
                                "ttft_s": round(first[0] - t, 2) if first[0] else None,
                                "from_cache": "cache" in a.timings}
                if attempt == "first":
                    row["first"].update({k: bot.llm.last_timings.get(k) for k in ("prompt_n", "cache_n", "prompt_ms",
                                                                                  "predicted_n", "predicted_ms")})
                    row["summary"] = a.text
            res["summarize"].append(row)
            print(f"summarize {st['story_id']} ({st['tokens']} tok): first {row['first']['total_s']} s "
                  f"(TTFT {row['first']['ttft_s']} s), repeat {row['repeat']['total_s']} s "
                  f"cache={row['repeat']['from_cache']}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    (args.out / "timing.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    L = ["# Task 3 · step 5f — UI modes timed on CPU", "",
         f"- {res['hardware']['cpu']}, {res['hardware']['ram_gb']} GB RAM. Script: `task3/src/6_time_modes.py`.", "",
         f"## Lookup (SQLite only; {args.reps} runs per input after a warm-up)", "",
         f"Models loaded during all lookups: embedder {res['lookup_loaded_models']['embedder']}, "
         f"reranker {res['lookup_loaded_models']['reranker']}; no LLM exists in this process.", "",
         "| input | resolved as | stories returned | median ms | p95 ms |", "|---|---|---|---|---|"]
    L += [f"| `{r['input']}` | {r['kind']} | {r['n_sources']} | {r['median_ms']} | {r['p95_ms']} |" for r in res["lookup"]]
    L += ["", "## Summarize (SQLite → Qwen3.5-4B Q4_K_M, llama.cpp, step 5e server settings; fresh cache)", "",
          f"Server load {res['server_load_s']} s, warm-up {res['warmup_s']} s.", "",
          "| story | type | story tokens | prompt tokens | first: time to first token s | first: total s | "
          "generated tokens | repeat (cache) s |", "|---|---|---|---|---|---|---|---|"]
    for r in res["summarize"]:
        f = r["first"]
        L.append(f"| {r['title']} ({r['story_id']}) | {r['type']} | {r['tokens']} | "
                 f"{(f.get('prompt_n') or 0) + (f.get('cache_n') or 0)} | {f['ttft_s']} | {f['total_s']} | "
                 f"{f.get('predicted_n')} | {r['repeat']['total_s']} (from cache: {r['repeat']['from_cache']}) |")
    L += ["", "## The summaries (first request)", ""]
    L += [f"**{r['title']}** ({r['story_id']}): {r['summary']}\n" for r in res["summarize"]]
    args.report.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
