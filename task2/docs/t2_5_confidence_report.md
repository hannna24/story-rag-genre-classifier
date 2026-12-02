# Task 2 — confidence intervals and what limits the accuracy (test set, 200 stories)

Computed on the laptop by `task2/src/10_confidence_and_ceiling.py` from the saved test predictions (no model run). Bootstrap: 10,000 resamples of the 200 stories, seed 42; the paired comparisons use the same resamples for both models.

## How sure are we of the numbers?

| Quantity | Value | 95% interval | How |
|---|---|---|---|
| Final model accuracy | 0.715 (143/200) | 0.649 – 0.773 | Wilson |
| Final model accuracy | 0.715 | 0.650 – 0.775 | bootstrap |
| Zero-shot accuracy | 0.420 (84/200) | 0.355 – 0.490 | bootstrap |
| **Gain, final minus zero-shot (accuracy)** | **+0.295** | **+0.215 – +0.375** | paired bootstrap |
| Stories only the final model gets right / only zero-shot | 70 / 11 | | exact McNemar p = 1.2e-11 |
| Final minus augmented run (accuracy) | +0.040 | -0.010 – +0.090 | paired bootstrap; only final 16 / only augmented 8, exact McNemar p = 0.15 |

Macro F1 (0.686 final, 0.383 zero-shot) has no interval here on purpose: with 99 genres and about 2 test stories each, a bootstrap drops some genres from every resample and the interval comes out biased low (the point estimate fell at its upper edge). Accuracy is the number to trust.

Reading: the true accuracy of this model on new stories like these is plausibly anywhere in about 0.65–0.77; the gain over zero-shot is far outside that noise. The difference between the final model and the augmented run (+0.040) is inside it, which agrees with the "no reliable gain" decision. On the 100 validation stories the interval is wider still (0.66–0.83 for 0.750, see the all-genre scoring report), so differences of 2–4 points between runs cannot be told apart from chance with 100 or 200 stories.

## Why 0.715 is hard to beat

The final model makes 57 errors on 200 test stories. Of these:

| Kind of error | Count | Share of errors | Accuracy if these were counted right |
|---|---|---|---|
| Names share a word (rule, e.g. Psychological Horror → Horror) | 16 | 28% | 0.795 |
| Pair is on a hand-written synonym / sub-type list (judgment) | 24 | 42% | 0.835 |
| **Either of the two** | **30** | **53%** | **0.865** |
| Neither (a genuinely different genre) | 27 | 47% | |

The hand-written list was made after reading the errors, so the last two rows are an upper bound on how much of the loss is label overlap, not a measured score. The rule row is the objective part.

Evidence from other runs (not recomputed here): on the 100 validation stories the right genre is in the model's top 3 for about 90% (`t2_2_label_scores_report.md`) — so the model usually knows the answer is one of a few neighbours but cannot choose between them; a TF-IDF baseline with no LLM already reaches 0.86 top-3 on the same stories.

The most frequent pairs (count: gold → predicted):

- 2: Alternate Reality → Steampunk Fantasy
- 2: Comedy → Humor
- 2: Family Drama → Domestic Fiction
- 2: Futuristic → Dystopian
- 2: Psychological Horror → Horror
- 2: Satire → Humor
- 2: Science Fiction → Space Opera
- 2: Technological Thriller → Techno-Thriller
- 1: Adventure → Historical Adventure
- 1: Anthology → Slice of Life

Errors outside both readings:

- 2: Alternate Reality → Steampunk Fantasy
- 2: Futuristic → Dystopian
- 1: Anthology → Slice of Life
- 1: Evolutionary Fiction → Experimental
- 1: Existential Drama → Coming-of-Middle-Age
- 1: Experimental → Philosophical Comedy
- 1: Fairy Tale → Dreamlike
- 1: Fairy Tale → Fantasy
- 1: Fantasy → Magical Realism
- 1: Folklore → Dreamlike
- 1: Gothic → Supernatural Drama
- 1: Hard Science Fiction → Space Thriller
- 1: Humor → Animal Fiction
- 1: Inspirational → Coming-of-Middle-Age
- 1: Magical Realism → Dreamlike
- 1: Mythology → Fantasy
- 1: Mythology → Mystery
- 1: Paranormal → Horror
- 1: Philosophical Fiction → Coming-of-Age
- 1: Psychological Thriller → Horror
- 1: Religious Fiction → Mythic Fiction
- 1: Soft Science Fiction → Space Exploration
- 1: Supernatural Drama → Horror
- 1: Supernatural Drama → Urban Fantasy
- 1: Techno-Thriller → Cyberpunk

