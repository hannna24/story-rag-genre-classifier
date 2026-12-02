# Task 2 — scores for all 99 genres (val, 100 stories)

Run on Kaggle 2x T4, 2026-12-01 (`task2/notebooks/task2_kaggle_label_scores.ipynb`, scripts `7_score_all_labels.py`, `8_analyze_label_scores.py`).
The table below is the summary the notebook printed; the per-story score files are not kept in this repository.
The TF-IDF cascade variant was not tested.

Correctness check before the full run: on 5 stories the best of the 99 scores gave the same genre as the constrained decoder (5/5).
Scoring speed: about 31 s per story (about 52 min per model, 100 stories), peak VRAM 7.55 + 4.66 GB.

Decision number = alpha tuned on one half of the validation stories and scored on the other (cross-fitted). Rule fixed before the run:
adopt only if it reaches **0.80** (plain final model: 0.75).

| Variant | Accuracy (decision number) | 95% interval | Tuned on all stories (optimistic) | Top-3 | Genres never predicted |
|---|---|---|---|---|---|
| A/B  final model (epoch 3) — plain | 0.750 | | | 0.900 | 19 |
| A/B  final model (epoch 3) — calibrated (alpha 0.0/0.6) | **0.750** | 0.660 – 0.830 | 0.750 (alpha 0.0) | 0.900 | 19 |
| A/B  earlier model, same stories (epoch 2) — plain | 0.730 | | | 0.860 | 18 |
| A/B  earlier model, same stories (epoch 2) — calibrated (alpha 0.2/0.1) | **0.740** | 0.650 – 0.820 | 0.750 (alpha 0.2) | 0.890 | 18 |
| A/B  window-augmented (epoch 2) — plain | 0.740 | | | 0.900 | 17 |
| A/B  window-augmented (epoch 2) — calibrated (alpha 0.3/0.8) | **0.740** | 0.650 – 0.820 | 0.770 (alpha 0.6) | 0.890 | 17 |
| A/B  generated-stories (epoch 2) — plain | 0.760 | | | 0.910 | 18 |
| A/B  generated-stories (epoch 2) — calibrated (alpha 0.5/0.0) | **0.760** | 0.670 – 0.840 | 0.790 (alpha 0.5) | 0.900 | 19 |
| C/D  ensemble of 4 — plain | 0.770 | | | 0.900 | 16 |
| C/D  ensemble of 4 — calibrated (alpha 0.3/0.0) | **0.770** | 0.680 – 0.850 | 0.790 (alpha 0.3) | 0.900 | 15 |

Best decision number: **0.770** (ensemble of 4). **Rule not met → rejected; the test set was not scored; the final model is unchanged.**

## Reading
- The ensemble gains +2 points over the final model (0.750 → 0.770), inside the noise of a 100-story validation set; the four models make mostly the same mistakes.
- Calibration adds 0–1 point, and 15–19 genres are still never predicted.
- The right genre is in the model's top 3 for about 90% of stories: the difficulty is telling near-synonym genres apart.
- Not tested: the TF-IDF cascade (the LLM chooses only among TF-IDF's top 3; cap 0.86, below the model's own top-3 of 0.90, so little gain was expected). Re-running it needs about 53 min of GPU per model.
