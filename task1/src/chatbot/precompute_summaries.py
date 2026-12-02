#!/usr/bin/env python3
"""
precompute_summaries.py — summarize every story once, offline (Task 3)
=====================================================================
The dataset is fixed (998 valid stories), so a summary never has to be generated while a user
waits: this script runs Task 1's own whole-story call (`Chatbot._story`, same prompt, same notes
about truncated stories / alternative endings) for each story and stores the text in the
`SummaryCache` under the fixed label `PRECOMPUTED_MODEL`. Summarize mode then answers from the
cache in 0 ms on any runtime (GPU or CPU); stories not in the cache still fall back to live
generation.

Resumable: stories already in the cache are skipped, and every summary is committed as soon as
it is written, so a crashed or killed run loses at most one story.

Usage (GPU, Kaggle/Colab):
    python src/chatbot/precompute_summaries.py --index artifacts/index_shift \
        --llm hf:Qwen/Qwen3.5-4B --cache artifacts/cache/summaries.db [--limit 20]
Writes <cache dir>/precompute_log.jsonl (one line per story: id, tokens, seconds, output tokens)
and prints a final check (all valid stories present, none empty).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "retrieval"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--llm", default="hf:Qwen/Qwen3.5-4B", help="hf:<id> (GPU) or llamacpp:<url> (CPU)")
    ap.add_argument("--cache", type=Path, default=Path("artifacts/cache/summaries.db"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N missing stories (timing test)")
    ap.add_argument("--shortest-first", action="store_true", help="order by length instead of by id")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from chatbot import Chatbot, _row  # noqa: F401
    from modes import PRECOMPUTED_MODEL, SummaryCache, _intent

    stories_db = sqlite3.connect(str(Path(args.index) / "stories.db"))
    ids = [r[0] for r in stories_db.execute(
        "SELECT story_id FROM stories WHERE valid=1 ORDER BY " +
        ("tokens_qwen3, story_id" if args.shortest_first else "story_id"))]
    cache = SummaryCache(args.cache)
    todo = [i for i in ids if cache.get(i, PRECOMPUTED_MODEL) is None]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(ids)} valid stories, {len(ids) - len([i for i in ids if cache.get(i, PRECOMPUTED_MODEL) is None])} "
          f"already cached, {len(todo)} to do", flush=True)

    bot = Chatbot(args.index, args.llm, rerank=None)  # _story needs the database and the LLM only
    log = open(args.cache.parent / "precompute_log.jsonl", "a", encoding="utf-8")
    t_all = time.perf_counter()
    for n, sid in enumerate(todo, 1):
        s = bot.ix.story(sid)
        it = _intent("story", f"Summarize the story \"{s['title']}\".", wants="summary", story_ids=[sid],
                     reason="precompute")
        t = time.perf_counter()
        a = bot._story(it)
        dt = time.perf_counter() - t
        if not a.text.strip():
            print(f"  {sid}: EMPTY answer, not stored", flush=True)
            continue
        cache.put(sid, PRECOMPUTED_MODEL, a.text, dt * 1000)
        log.write(json.dumps({"story_id": sid, "tokens": s.get("tokens_qwen3"), "seconds": round(dt, 2),
                              "summary_chars": len(a.text), "llm": bot.llm.name}) + "\n")
        log.flush()
        eta = (time.perf_counter() - t_all) / n * (len(todo) - n) / 60
        print(f"[{n}/{len(todo)}] {sid} {s.get('tokens_qwen3')} tok  {dt:.1f} s  ETA {eta:.0f} min", flush=True)

    have = [i for i in ids if (cache.get(i, PRECOMPUTED_MODEL) or "").strip()]
    print(f"check: {len(have)}/{len(ids)} valid stories have a non-empty precomputed summary; "
          f"wall {(time.perf_counter() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
