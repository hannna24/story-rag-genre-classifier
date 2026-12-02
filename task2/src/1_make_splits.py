#!/usr/bin/env python3
"""
1_make_splits.py — Task 2: fixed, stratified data splits for the genre classifier
================================================================================

Input: task1/artifacts/dataset/stories_clean.jsonl (step 1 of the indexing pipeline).
Output (task2/artifacts/splits/):
    labels.json      the 99 genres, sorted; a genre's index is its class id
    splits.jsonl     one row per valid story: story_id, row, title, genre, label,
                     fold (0–4), split (train / val / test), population, tokens_qwen3
    splits_report.md counts per split and population

Why this split
--------------
- **99 classes, not 100**: "Historical Adventure" fills two slots of the genre
  cycle (20 stories); every other genre has 10. Record 308506 is the leaked
  generation prompt, not a story, and is left out → 999 stories.
- **~10 stories per class is very little**, so every split is stratified by genre:
  a class missing from training could never be predicted, and a class missing
  from test could never be scored.
- **5 folds per genre, 2 stories each** (4 for Historical Adventure). Fold 0 is
  the test set (2 per genre → 200 stories); one story of fold 1 is validation
  (1 per genre, 2 for Historical Adventure → 101); the other 698 are training
  (7 per genre). Fantasy has 9 valid stories (the leaked prompt was one of its
  10), so it gets 6 / 1 / 2. The fold column also allows 5-fold cross-validation for cheap
  stages (e.g. a head on frozen features), whose test-set numbers alone would be
  noisy: one story is 0.5 points of test accuracy.
- **Two populations.** Rows 0–899 are full stories (median ~1.2K tokens), rows
  900–999 flash fiction (~125–285 tokens); every genre has exactly one flash story
  (Historical Adventure two). The split is random within each genre, not forced
  by population, and `population` is recorded so test accuracy can be reported
  for each: a classifier that only works on long stories should show it.
- Seed 42, so the split is the same on every machine (laptop, Kaggle).

Usage
-----
    python task2/src/1_make_splits.py          # from the project root
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

N_FOLDS = 5
TEST_FOLD = 0
VAL_FOLD = 1
FLASH_FROM_ROW = 900


def assign(stories: list[dict], seed: int) -> list[dict]:
    """Per genre: shuffle, deal into 5 folds round-robin, then name the splits."""
    rng = random.Random(seed)
    by_genre: dict[str, list[dict]] = collections.defaultdict(list)
    for s in sorted(stories, key=lambda s: s["row"]):  # fixed order before shuffling
        by_genre[s["genre"]].append(s)
    labels = sorted(by_genre)
    rows = []
    for genre in labels:
        group = by_genre[genre][:]
        rng.shuffle(group)
        val_taken = 0
        # 1 per 10 stories: 1, or 2 for Historical Adventure; at least 1, so Fantasy (9 valid
        # stories) still has a validation story — `// 10` gave it none (first run, 2026-11-28)
        val_quota = max(1, round(len(group) / 10))
        for i, s in enumerate(group):
            fold = i % N_FOLDS
            if fold == TEST_FOLD:
                split = "test"
            elif fold == VAL_FOLD and val_taken < val_quota:
                split, val_taken = "val", val_taken + 1
            else:
                split = "train"
            rows.append({"story_id": s["id"], "row": s["row"], "title": s["title"], "genre": genre,
                         "label": labels.index(genre), "fold": fold, "split": split,
                         "population": "flash" if s["row"] >= FLASH_FROM_ROW else "full",
                         "tokens_qwen3": s["tokens_qwen3"]})
    return sorted(rows, key=lambda r: r["row"]), labels


def report(rows: list[dict], labels: list[str], seed: int) -> str:
    c = collections.Counter((r["split"], r["population"]) for r in rows)
    per_genre = collections.Counter((r["genre"], r["split"]) for r in rows)
    lines = ["# Task 2 — data splits", "",
             f"{len(rows)} valid stories, {len(labels)} genres, seed {seed}. "
             "Script: `task2/src/1_make_splits.py`.", "",
             "| Split | Full stories | Flash fiction | Total |", "|---|---|---|---|"]
    for sp in ("train", "val", "test"):
        lines.append(f"| {sp} | {c[(sp, 'full')]} | {c[(sp, 'flash')]} | {c[(sp, 'full')] + c[(sp, 'flash')]} |")
    shapes = collections.Counter(tuple(per_genre[(g, sp)] for sp in ("train", "val", "test")) for g in labels)
    lines += ["", "Stories per genre (train / val / test): "
              + ", ".join(f"{a}/{b}/{t} × {n} genres" for (a, b, t), n in sorted(shapes.items()))]
    tok = sorted(r["tokens_qwen3"] for r in rows if r["split"] == "train")
    lines += ["", f"Training story length (Qwen3 tokenizer): median {tok[len(tok) // 2]}, max {tok[-1]} tokens."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stories", default="task1/artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--out", default="task2/artifacts/splits")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    stories = [json.loads(l) for l in open(args.stories, encoding="utf-8") if l.strip()]
    stories = [s for s in stories if s["valid"]]  # drops 308506, the leaked prompt
    rows, labels = assign(stories, args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    with open(out / "splits.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = report(rows, labels, args.seed)
    (out / "splits_report.md").write_text(rep, encoding="utf-8", newline="\n")
    print(rep)


if __name__ == "__main__":
    main()
