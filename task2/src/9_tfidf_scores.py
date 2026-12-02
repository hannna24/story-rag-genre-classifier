#!/usr/bin/env python3
"""
9_tfidf_scores.py — Task 2, enhancement T2-1 / T2-2 (cascade): TF-IDF + logistic regression, scores for all 99 genres
====================================================================================================================

A classifier with no LLM: word 1-2-gram TF-IDF features on the story text only (no title), logistic regression,
trained on the 699 TRAIN stories only. Used two ways:
  - T2-1 reference point (validation accuracy 0.65, top-3 0.86, about 2 ms per story);
  - T2-2 cascade: its top-3 genres are the only ones the LLM may choose from (see 8_analyze_label_scores.py --tfidf).

Writes the same file format as 7_score_all_labels.py (scores = log-probabilities in labels.json order), so the
analysis treats it like one more adapter. The test split is refused unless --allow-test is passed.
CPU only, about a minute. Fixed settings, nothing tuned (C=20, as in the T2-1 check).

    python task2/src/9_tfidf_scores.py            # -> task2/artifacts/label_scores/tfidf/scores_val.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="task2/artifacts/splits/splits.jsonl")
    ap.add_argument("--labels", default="task2/artifacts/splits/labels.json")
    ap.add_argument("--stories", default="task1/artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--out", default="task2/artifacts/label_scores/tfidf")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("refusing the test split: pass --allow-test only when the plan says to score it")

    labels = json.load(open(args.labels, encoding="utf-8"))
    text = {s["id"]: s["clean"] for s in map(json.loads, open(args.stories, encoding="utf-8")) if s["valid"]}
    rows = [json.loads(l) for l in open(args.splits, encoding="utf-8")]
    train = [r for r in rows if r["split"] == "train"]
    target = [r for r in rows if r["split"] == args.split]
    model = make_pipeline(TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.9),
                          LogisticRegression(C=20, max_iter=200))
    model.fit([text[r["story_id"]] for r in train], [r["label"] for r in train])
    classes = list(model[-1].classes_)
    assert classes == list(range(len(labels))), "some genre has no training story"
    logp = np.log(np.clip(model.predict_proba([text[r["story_id"]] for r in target]), 1e-12, None))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"scores_{args.split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r, s in zip(target, logp):
            f.write(json.dumps({"story_id": r["story_id"], "gold": r["genre"], "scores": [round(float(x), 4) for x in s],
                                "population": r["population"]}) + "\n")
    acc = float(np.mean([labels[int(np.argmax(s))] == r["genre"] for r, s in zip(target, logp)]))
    top3 = float(np.mean([r["label"] in np.argsort(-s)[:3] for r, s in zip(target, logp)]))
    print(f"{len(target)} {args.split} stories: accuracy {acc:.3f}, top-3 {top3:.3f} -> {out}")


if __name__ == "__main__":
    main()
