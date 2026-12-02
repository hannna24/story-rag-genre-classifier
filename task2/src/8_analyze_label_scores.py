#!/usr/bin/env python3
"""
8_analyze_label_scores.py — Task 2, enhancement T2-2 (step 2): what do the 99 scores buy us?
===========================================================================================

Reads the score files written by 7_score_all_labels.py (CPU only, a few seconds) and compares, on the
VALIDATION stories:

    A  each adapter alone (its best of 99)                     — should reproduce the earlier numbers
    B  + calibration: score - alpha * (label's mean score over the stories)
       a label the model favours everywhere has a high mean, so it is pulled down; one it neglects is raised
    C  ensemble: average of the adapters' scores (equal weights, no tuning)
    D  ensemble + calibration

Only ONE number is tuned (alpha, grid 0 .. 1.5). To avoid judging on the stories it was tuned on, the
validation stories are split in two halves (stratified by position, fixed seed): alpha chosen on half 1 is
scored on half 2 and vice versa, and the two halves are pooled. THAT cross-fitted accuracy is the number the
adoption rule uses (rule fixed before the run: adopt only if it reaches 0.80; plain model 0.75).
The accuracy with alpha tuned on all 100 stories is printed too, for reference only: it is optimistic.

Also reported: top-3 accuracy, genres never predicted, and a 95% bootstrap interval on the decision number.

Usage:
    python task2/src/8_analyze_label_scores.py --adapters run2_ep3 run1_ep2 aug_ep2 synth_ep2
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

ALPHAS = [round(0.1 * k, 1) for k in range(0, 16)]


def load(root: Path, name: str, split: str, labels: list[str]):
    rows = [json.loads(l) for l in open(root / name / f"scores_{split}.jsonl", encoding="utf-8")]
    rows.sort(key=lambda r: r["story_id"])
    gold = np.array([labels.index(r["gold"]) for r in rows])
    return [r["story_id"] for r in rows], gold, np.array([r["scores"] for r in rows], dtype=np.float64)


def calibrate(S: np.ndarray, alpha: float, mean: np.ndarray) -> np.ndarray:
    return S - alpha * mean


def acc(S: np.ndarray, gold: np.ndarray) -> float:
    return float((S.argmax(1) == gold).mean())


def crossfit(S: np.ndarray, gold: np.ndarray, seed: int = 42):
    """alpha tuned on one half, scored on the other, both ways; returns (pooled accuracy, per-story correct)."""
    n = len(gold)
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    halves = [np.array(sorted(idx[: n // 2])), np.array(sorted(idx[n // 2:]))]
    correct = np.zeros(n, dtype=bool)
    alphas = []
    for tune, test in ((0, 1), (1, 0)):
        t, e = halves[tune], halves[test]
        mean = S[t].mean(0)  # the label means come from the tuning half only
        best = max(ALPHAS, key=lambda a: (acc(calibrate(S[t], a, mean), gold[t]), -a))
        alphas.append(best)
        correct[e] = calibrate(S[e], best, mean).argmax(1) == gold[e]
    return float(correct.mean()), correct, alphas


def bootstrap(correct: np.ndarray, reps: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    m = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(reps)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="task2/artifacts/label_scores")
    ap.add_argument("--labels", default="task2/artifacts/splits/labels.json")
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--tfidf", default=None, help="folder name of the TF-IDF scores (9_tfidf_scores.py): adds the cascade rows")
    ap.add_argument("--split", default="val")
    ap.add_argument("--rule", type=float, default=0.80)
    ap.add_argument("--out", default="task2/docs/t2_2_label_scores_report.md")
    args = ap.parse_args()

    labels = json.load(open(args.labels, encoding="utf-8"))
    root = Path(args.root)
    data = {a: load(root, a, args.split, labels) for a in args.adapters}
    ids0, gold, _ = data[args.adapters[0]]
    for a, (ids, g, _) in data.items():
        if ids != ids0:
            raise SystemExit(f"{a}: not the same stories as {args.adapters[0]}")
    n = len(gold)
    scores = {a: d[2] for a, d in data.items()}
    ens = np.mean([scores[a] for a in args.adapters], axis=0)

    def top3(S):
        return float(np.mean([g in np.argsort(-s)[:3] for s, g in zip(S, gold)]))

    def never(S):
        return len(labels) - len(set(S.argmax(1).tolist()))

    lines = [f"# Task 2 — T2-2: scores for all 99 genres ({args.split}, {n} stories)", "",
             "Decision number = alpha tuned on one half and scored on the other (cross-fitted). "
             f"Rule: adopt only if it reaches **{args.rule:.2f}**.", "",
             "| Variant | Accuracy (decision number) | 95% interval | Tuned on all stories (optimistic) | Top-3 | Genres never predicted |",
             "|---|---|---|---|---|---|"]
    results = {}

    def add(name: str, S: np.ndarray):
        plain = acc(S, gold)
        cf, correct, alphas = crossfit(S, gold)
        mean = S.mean(0)
        a_all = max(ALPHAS, key=lambda a: (acc(calibrate(S, a, mean), gold), -a))
        full = acc(calibrate(S, a_all, mean), gold)
        lo, hi = bootstrap(correct)
        cal_never = never(calibrate(S, a_all, mean))
        results[name] = cf
        lines.append(f"| {name} — plain | {plain:.3f} | | | {top3(S):.3f} | {never(S)} |")
        lines.append(f"| {name} — calibrated (alpha {alphas[0]}/{alphas[1]}) | **{cf:.3f}** | {lo:.3f} – {hi:.3f} | "
                     f"{full:.3f} (alpha {a_all}) | {top3(calibrate(S, a_all, mean)):.3f} | {cal_never} |")

    for a in args.adapters:
        add(f"A/B  {a}", scores[a])
    add(f"C/D  ensemble of {len(args.adapters)}", ens)

    if args.tfidf:  # cascade: the LLM may only choose among TF-IDF's top-k genres; k = 3 is fixed in advance (k = 5 is information only)
        ids_t, g_t, T = load(root, args.tfidf, args.split, labels)
        if ids_t != ids0:
            raise SystemExit("tfidf scores are not for the same stories")
        lines += ["", "## Cascade: TF-IDF proposes, the LLM chooses", "",
                  "No tuning: the LLM's best genre among TF-IDF's top-k. The cap is TF-IDF's own top-k accuracy.", "",
                  "| Variant | k | Accuracy | Cap (TF-IDF top-k) |", "|---|---|---|---|"]
        for k in (3, 5):
            top = np.argsort(-T, axis=1)[:, :k]
            mask = np.full_like(T, -np.inf)
            np.put_along_axis(mask, top, 0.0, axis=1)
            cap = float(np.mean([g in t for g, t in zip(gold, top)]))
            for name, S in [(a, scores[a]) for a in args.adapters] + [("ensemble", ens)]:
                v = acc(S + mask, gold)
                lines.append(f"| {name} | {k} | {v:.3f} | {cap:.3f} |")
                if k == 3:
                    results[f"cascade k=3  {name}"] = v

    best_name = max(results, key=results.get)
    best = results[best_name]
    verdict = "RULE MET — score the test set once" if best >= args.rule else "RULE NOT MET — record as rejected, do not score the test set"
    lines += ["", f"Best decision number: **{best:.3f}** ({best_name}). {verdict}.", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
