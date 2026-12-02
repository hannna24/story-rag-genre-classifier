#!/usr/bin/env python3
"""
10_confidence_and_ceiling.py — Task 2, T2-5 (confidence intervals) and T2-3 (why 0.715 is hard to beat)
=======================================================================================================

CPU only, from predictions already saved on disk (nothing is run on a model). Prints a markdown report and
writes it to task2/docs/t2_5_confidence_report.md.

T2-5  How sure are we of the numbers on 200 test stories?
    * accuracy of the final model with a 95% Wilson interval and a 95% bootstrap interval (stories resampled)
    * macro F1 with a bootstrap interval
    * the gain over the zero-shot baseline with a PAIRED bootstrap interval (same stories, same resample) and an
      exact McNemar test (only the stories where exactly one of the two models is right count)
    * the same pair of numbers for final vs the augmented run (informational test from section 8 of the report)

T2-3  What limits the accuracy?
    Of the test errors, how many are between labels that overlap in meaning?
    Two readings, kept apart on purpose:
      (a) a RULE: the two names share a word (ignoring "fiction"), e.g. "Psychological Horror" / "Horror"
      (b) a JUDGMENT: a short hand-written list of pairs that mean nearly the same (SYNONYMS below). It was written
          AFTER reading the errors, so it is an upper bound for "how much is label overlap", not a result.
    "Relaxed accuracy" = accuracy if those errors were counted as right. It is a ceiling estimate, never a score.

Usage (from the project root, where task2/ lives):
    python task2/src/10_confidence_and_ceiling.py
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

FINAL = "task2/artifacts/qlora_3ep/test_epoch_3/predictions_test.jsonl"
ZERO = "task2/artifacts/zero_shot/predictions_test.jsonl"
AUG = "task2/artifacts/qlora_aug768/test_epoch_2/predictions_test.jsonl"
OUT = "task2/docs/t2_5_confidence_report.md"
REPS, SEED = 10000, 42

# pairs of genre names that mean (nearly) the same or where one is a sub-type of the other — a judgment, see docstring
SYNONYMS = [
    ("Comedy", "Humor"), ("Satire", "Humor"), ("Family Drama", "Domestic Fiction"), ("Espionage", "Spy Fiction"),
    ("Technological Thriller", "Techno-Thriller"), ("Apocalyptic", "Post-Apocalyptic"), ("Military Fiction", "War"),
    ("Steampunk Fantasy", "Steampunk"), ("Science Fiction", "Space Opera"), ("Psychological Horror", "Horror"),
    ("Historical Fiction", "Historical Adventure"), ("Soft Science Fiction", "Futuristic"),
    ("Mystery", "Mystery Thriller"), ("Mystery Thriller", "Thriller"), ("Survival", "Disaster"),
]


def load(path: str) -> dict[int, tuple[str, str]]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return {r["story_id"]: (r["gold"], r["pred"]) for r in rows}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def macro_f1(gold: list[str], pred: list[str]) -> float:
    """Macro F1 over the labels that occur in gold or in the predictions (the convention of the report)."""
    labels = sorted(set(gold) | set(pred))
    tp, fp, fn = Counter(), Counter(), Counter()
    for g, p in zip(gold, pred):
        if g == p:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    f = []
    for l in labels:
        d = 2 * tp[l] + fp[l] + fn[l]
        f.append(2 * tp[l] / d if d else 0.0)
    return float(np.mean(f))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p for b stories only model 1 got right, c only model 2 (binomial 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def toks(name: str) -> set[str]:
    return {w for w in re.split(r"[\s\-]+", name.lower()) if w and w != "fiction"}


def main() -> None:
    final, zero, aug = load(FINAL), load(ZERO), load(AUG)
    ids = sorted(final)
    assert ids == sorted(zero) == sorted(aug), "not the same test stories"
    n = len(ids)
    gold = [final[i][0] for i in ids]
    pf = [final[i][1] for i in ids]
    pz = [zero[i][1] for i in ids]
    pa = [aug[i][1] for i in ids]
    cf = np.array([g == p for g, p in zip(gold, pf)])
    cz = np.array([g == p for g, p in zip(gold, pz)])
    ca = np.array([g == p for g, p in zip(gold, pa)])

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, (REPS, n))   # one set of resamples, shared by every comparison (paired)
    g_arr, pf_arr, pz_arr = np.array(gold), np.array(pf), np.array(pz)

    def pct(a):
        return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

    acc_f = cf[idx].mean(1)
    acc_z = cz[idx].mean(1)
    acc_a = ca[idx].mean(1)

    k = int(cf.sum())
    lo_w, hi_w = wilson(k, n)
    lo_b, hi_b = pct(acc_f)
    gain = cf.mean() - cz.mean()
    lo_g, hi_g = pct(acc_f - acc_z)
    b = int((cf & ~cz).sum())
    c = int((~cf & cz).sum())
    p_z = mcnemar_exact(b, c)
    d_aug = cf.mean() - ca.mean()
    lo_a, hi_a = pct(acc_f - acc_a)
    b2 = int((cf & ~ca).sum())
    c2 = int((~cf & ca).sum())
    p_a = mcnemar_exact(b2, c2)

    # ---- ceiling: which errors are between overlapping labels?
    err = [(g, p) for g, p in zip(gold, pf) if g != p]
    syn = {frozenset(x) for x in SYNONYMS}
    shared = [e for e in err if toks(e[0]) & toks(e[1])]
    listed = [e for e in err if frozenset(e) in syn]
    either = [e for e in err if (toks(e[0]) & toks(e[1])) or frozenset(e) in syn]
    other = [e for e in err if e not in either]

    L = []
    L.append("# Task 2 — T2-5 confidence intervals and T2-3 what limits the accuracy (test set, 200 stories)")
    L.append("")
    L.append("Computed on the laptop by `task2/src/10_confidence_and_ceiling.py` from the saved test predictions "
             f"(no model run). Bootstrap: {REPS:,} resamples of the 200 stories, seed {SEED}; the paired comparisons use the "
             "same resamples for both models.")
    L.append("")
    L.append("## T2-5 How sure are we of the numbers?")
    L.append("")
    L.append("| Quantity | Value | 95% interval | How |")
    L.append("|---|---|---|---|")
    L.append(f"| Final model accuracy | {cf.mean():.3f} ({k}/{n}) | {lo_w:.3f} – {hi_w:.3f} | Wilson |")
    L.append(f"| Final model accuracy | {cf.mean():.3f} | {lo_b:.3f} – {hi_b:.3f} | bootstrap |")
    L.append(f"| Zero-shot accuracy | {cz.mean():.3f} ({int(cz.sum())}/{n}) | {pct(acc_z)[0]:.3f} – {pct(acc_z)[1]:.3f} | bootstrap |")
    L.append(f"| **Gain, final minus zero-shot (accuracy)** | **{gain:+.3f}** | **{lo_g:+.3f} – {hi_g:+.3f}** | paired bootstrap |")
    L.append(f"| Stories only the final model gets right / only zero-shot | {b} / {c} | | exact McNemar p = {p_z:.2g} |")
    L.append(f"| Final minus augmented run (accuracy) | {d_aug:+.3f} | {lo_a:+.3f} – {hi_a:+.3f} | paired bootstrap; only final {b2} / only augmented {c2}, exact McNemar p = {p_a:.2g} |")
    L.append("")
    L.append(f"Macro F1 ({macro_f1(gold, pf):.3f} final, {macro_f1(gold, pz):.3f} zero-shot) has no interval here on purpose: "
             "with 99 genres and about 2 test stories each, a bootstrap drops some genres from every resample and the "
             "interval comes out biased low (the point estimate fell at its upper edge). Accuracy is the number to trust.")
    L.append("")
    L.append("Reading: the true accuracy of this model on new stories like these is plausibly anywhere in about "
             f"{lo_w:.2f}–{hi_w:.2f}; the gain over zero-shot is far outside that noise. The difference between the final "
             f"model and the augmented run ({d_aug:+.3f}) is inside it, which agrees with the \"no reliable gain\" decision. "
             "On the 100 validation stories the interval is wider still (0.66–0.83 for 0.750, see the T2-2 report), so "
             "differences of 2–4 points between runs cannot be told apart from chance with 100 or 200 stories.")
    L.append("")
    L.append("## T2-3 Why 0.715 is hard to beat")
    L.append("")
    L.append(f"The final model makes {len(err)} errors on {n} test stories. Of these:")
    L.append("")
    L.append("| Kind of error | Count | Share of errors | Accuracy if these were counted right |")
    L.append("|---|---|---|---|")
    L.append(f"| Names share a word (rule, e.g. Psychological Horror → Horror) | {len(shared)} | {len(shared)/len(err):.0%} | {(k+len(shared))/n:.3f} |")
    L.append(f"| Pair is on a hand-written synonym / sub-type list (judgment) | {len(listed)} | {len(listed)/len(err):.0%} | {(k+len(listed))/n:.3f} |")
    L.append(f"| **Either of the two** | **{len(either)}** | **{len(either)/len(err):.0%}** | **{(k+len(either))/n:.3f}** |")
    L.append(f"| Neither (a genuinely different genre) | {len(other)} | {len(other)/len(err):.0%} | |")
    L.append("")
    L.append("The hand-written list was made after reading the errors, so the last two rows are an upper bound on how much "
             "of the loss is label overlap, not a measured score. The rule row is the objective part.")
    L.append("")
    L.append("Evidence from other runs (not recomputed here): on the 100 validation stories the right genre is in the model's "
             "top 3 for about 90% (T2-2 report, `t2_2_label_scores_report.md`) — so the model usually knows the answer "
             "is one of a few neighbours but cannot choose between them; a TF-IDF baseline with no LLM already "
             "reaches 0.86 top-3 on the same stories.")
    L.append("")
    L.append("The most frequent pairs (count: gold → predicted):")
    L.append("")
    for (g, p), cnt in sorted(Counter(err).items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
        L.append(f"- {cnt}: {g} → {p}")
    L.append("")
    L.append("Errors outside both readings:")
    L.append("")
    for (g, p), cnt in sorted(Counter(other).items(), key=lambda kv: (-kv[1], kv[0])):
        L.append(f"- {cnt}: {g} → {p}")
    L.append("")
    text = "\n".join(L) + "\n"
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT).write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
