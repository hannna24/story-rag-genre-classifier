#!/usr/bin/env python3
"""
claude_summaries.py — summaries written by Claude (Claude Code subagents), imported into the cache
===============================================================================================
Offline preparation step: instead of running the 4B model over all stories, Claude reads them in
batches and writes the summaries; this script moves the data in and out.

    export  stories.db → <dir>/batches/batch_NN.json  (20 stories each: id, title, genre, notes, text)
    check   <dir>/out/out_NN.json (id → summary) against the batches: missing / empty / too long
    import  out files → SummaryCache under the label PRECOMPUTED_CLAUDE

The summaries are NOT the deployed model's output; the cache label says so, and the report must too.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "retrieval"))
BATCH = 20


def load_stories(index: str) -> list[dict]:
    db = sqlite3.connect(str(Path(index) / "stories.db"))
    db.row_factory = sqlite3.Row
    return [dict(r) for r in db.execute("SELECT * FROM stories WHERE valid=1 ORDER BY story_id")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["export", "check", "import"])
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--dir", type=Path, default=Path("artifacts/claude_summaries"))
    ap.add_argument("--cache", type=Path, default=Path("artifacts/cache/summaries.db"))
    args = ap.parse_args()
    stories = load_stories(args.index)
    bdir, odir = args.dir / "batches", args.dir / "out"

    if args.cmd == "export":
        bdir.mkdir(parents=True, exist_ok=True)
        odir.mkdir(parents=True, exist_ok=True)
        for b in range(0, len(stories), BATCH):
            items = []
            for s in stories[b:b + BATCH]:
                notes = []
                if s["ending_truncated"]:
                    notes.append("the text breaks off mid-sentence at the end")
                if s["has_alternative_endings"]:
                    notes.append("alternative twist endings are listed after the story; they are not what happens")
                items.append({"story_id": s["story_id"], "title": s["title"], "genre": s["genre"],
                              "notes": notes, "text": s["text"]})
            (bdir / f"batch_{b // BATCH:02d}.json").write_text(
                json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(stories)} stories -> {(len(stories) + BATCH - 1) // BATCH} batches in {bdir}")
        return

    got: dict[int, str] = {}
    for f in sorted(odir.glob("out_*.json")):
        got.update({int(k): v for k, v in json.loads(f.read_text(encoding="utf-8")).items()})
    want = {s["story_id"] for s in stories}
    empty = [i for i, v in got.items() if not v.strip()]
    long_ = [i for i, v in got.items() if len(v.split()) > 160]
    print(f"{len(set(got) & want)}/{len(want)} stories written; "
          f"empty {len(empty)}, over 160 words {len(long_)}, unknown ids {len(set(got) - want)}")
    if args.cmd == "import":
        from modes import PRECOMPUTED_CLAUDE, SummaryCache
        cache = SummaryCache(args.cache)
        n = 0
        for i, v in got.items():
            if i in want and v.strip():
                cache.put(i, PRECOMPUTED_CLAUDE, v.strip(), 0.0)
                n += 1
        print(f"imported {n} into {args.cache}")


if __name__ == "__main__":
    main()
