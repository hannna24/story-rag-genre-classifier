#!/usr/bin/env python3
"""
export_train_stories.py — the 699 training stories as plain files, for generating synthetic stories
=================================================================================================

Synthetic-story augmentation (stories written by an external LLM, e.g. Claude) must
see **training stories only**: a generator shown validation or test stories could
reproduce their content, and the scores on those sets would no longer measure
generalisation. This writes the training split, and the dataset's own leaked
generation prompt (record 308506, excluded from every split), which shows how the
original stories were produced and is the best template for new ones.

Outputs (task2/artifacts/train_export/):
    train_stories.jsonl          story_id, genre, title, text (cleaned, step 1 of Task 1)
    train_stories.csv            the same, for spreadsheets
    generation_prompt_308506.txt the leaked prompt, as found in the dataset

Usage:  python task2/src/export_train_stories.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="task2/artifacts/splits/splits.jsonl")
    ap.add_argument("--stories", default="task1/artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--out", default="task2/artifacts/train_export")
    args = ap.parse_args()

    stories = {s["id"]: s for s in map(json.loads, open(args.stories, encoding="utf-8"))}
    train = [r for r in map(json.loads, open(args.splits, encoding="utf-8")) if r["split"] == "train"]
    rows = [{"story_id": r["story_id"], "genre": r["genre"], "title": r["title"],
             "text": stories[r["story_id"]]["clean"]} for r in sorted(train, key=lambda r: (r["genre"], r["row"]))]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train_stories.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "train_stories.csv", "w", encoding="utf-8-sig", newline="") as f:  # BOM: Excel reads UTF-8
        w = csv.DictWriter(f, fieldnames=["story_id", "genre", "title", "text"])
        w.writeheader()
        w.writerows(rows)
    leaked = stories[308506]
    (out / "generation_prompt_308506.txt").write_text(leaked.get("story_raw") or leaked["clean"], encoding="utf-8")

    genres = {r["genre"] for r in rows}
    print(f"{len(rows)} training stories, {len(genres)} genres → {out}/train_stories.jsonl / .csv")
    print(f"leaked generation prompt → {out}/generation_prompt_308506.txt")


if __name__ == "__main__":
    main()
