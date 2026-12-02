# Task 2 — Genre classification with multi-task preservation

**Result.** The Task 1 LLM (Qwen3.5-4B) was turned into a 99-genre classifier with a generative QLoRA adapter.
On 200 held-out test stories, accuracy rose from **0.420 zero-shot to 0.715**, and macro F1 from **0.383 to 0.686**. The 95% interval for the 0.715 is 0.65–0.77, and the gain over zero-shot
(+29.5 points) is far outside it (§8c).
With the adapter switched off, the Task 1 chatbot is **bit-for-bit unchanged**: identical logits and 40/40 identical
answers. The whole system, Task 1 plus Task 2, peaks at **11.34 GB of VRAM on one T4**.

Code: `task2/src/` (numbered in run order). Runners: `task2/notebooks/task2_kaggle.ipynb` (Kaggle, 2× T4) and
`task2/notebooks/task2_colab_qa.ipynb` (Colab, 1× T4). Outputs: `task2/artifacts/`. Figures: `task2/docs/figures/`.

---

## 1. Approach and why

| Decision | Chosen | Alternatives considered | Why |
|---|---|---|---|
| One model or two | **One**: the Task 1 base plus a LoRA adapter | a second, separate classifier (e.g. a small encoder) | The brief prefers one multi-purpose model. One base in memory serves both tasks; the adapter adds 130 MB. |
| Protecting Task 1 | adapter **switched off** for chat, on for classification | full fine-tuning; LoRA merged into the weights; mixing QA data into training (rehearsal) | The base weights never change, so Task 1 cannot be degraded. That is proven by measurement (§6), not assumed. Merging or full fine-tuning would change the chatbot's model. |
| Classifier form | **generative**: the model writes the genre name | LoRA plus a linear classification head (my first choice) | Zero-shot, training and evaluation share **one prompt and one decoder**, so "before vs after" differs only in the weights. Cost: at first no score for all 99 labels (added later by scoring every name, §8b: the right genre is in the top 3 for about 90% of validation stories). |
| Output control | decoding **constrained to the 99 names** (a token trie) | free generation, then fuzzy matching to a label | Every answer is a valid label, with no second fuzzy decision inside the measurement. Labels that are prefixes of others (Mystery / Mystery Comedy) may end or continue. |
| Fine-tuning method | **QLoRA**: 4-bit NF4 base, LoRA in fp32, fp16 compute | LoRA on a bf16 base; full fine-tuning | Kaggle T4s have 15.6 GB and no bf16. A 4-bit base leaves room for full-length stories (up to 4,068 tokens). |
| Input | **story text only, no title** | title plus text | The brief says "from the story text", and titles often name the genre outright. |

## 2. Data and preprocessing

- **Source:** Task 1's cleaned stories (`task1/artifacts/dataset/stories_clean.jsonl`). Stray chat tokens and "The End" markers
  are removed, and the two sets of alternative endings are moved out of the text (not seen by the classifier). Record
  **308506 (the leaked generation prompt) is excluded**, leaving **999 stories**.
- **99 classes, not 100.** "Historical Adventure" fills two slots of the dataset's genre cycle (20 stories). Fantasy has
  9 valid stories; every other genre has 10.
- **Split** (`1_make_splits.py`): **stratified by genre, seed 42**, 5 folds per genre. Fold 0 is test (2 per genre), one
  story from fold 1 is validation, and the rest is training.

| Split | Full stories | Flash fiction | Total |
|---|---|---|---|
| Train | 630 | 69 | **699** |
| Validation | 94 | 6 | **100** |
| Test | 175 | 25 | **200** |

  Per genre: 7 / 1 / 2. Historical Adventure is 14 / 2 / 4 and Fantasy 6 / 1 / 2. A first version gave Fantasy no
  validation story; the split report's per-genre table caught it, and the quota rule was fixed.
- **Training examples:** the prompt (`prompts.py`: the 99 genres, the story, the question), then the genre name and the
  end token. The **loss is computed on the answer tokens only** (≤ 7), so the model learns the label, not to reproduce
  the story. **Full stories, no truncation** (median 1,622, max 4,068 tokens). **No augmentation** in the main model
  (an augmentation experiment is in §8).

## 3. Training setup (`3_train_qlora.py`)

| Setting | Value | Reasoning |
|---|---|---|
| Base | Qwen3.5-4B, 4-bit NF4, double quantisation, fp16 compute | fits a T4 with full stories |
| LoRA | rank 16, alpha 32, dropout 0.05 | the standard QLoRA starting point |
| LoRA targets | all 248 linear layers of the language model: attention (q/k/v/o), **Gated DeltaNet** (in_proj_qkv / z / a / b, out_proj), MLP | Qwen3.5 is a hybrid model, and 24 of its 32 layers are DeltaNet. Attention-only LoRA would skip most of the model. Vision encoder and lm_head excluded. |
| Trainable parameters | 32.5 M | |
| Optimiser | AdamW, learning rate 2e-4, cosine decay, 3% warmup, weight decay 0 | the standard QLoRA starting point |
| Batch | 1 per GPU × 8 accumulation × 2 GPUs = **16 stories per step** | stories differ in length (400–4,068 tokens), so one per GPU means no padding |
| Epochs | 3, with validation scored after every epoch; epoch 3 was chosen (it added 3 points over epoch 2) | |
| Memory tricks | gradient checkpointing; scores computed **only at the answer positions** | scoring a 4K-token story over the full 248K-token vocabulary would need about 4 GB |
| Seed | 42 | |
| Hardware | Kaggle, **2× Tesla T4** (15.6 GB each), one training process per GPU | |
| Time | **3 epochs in 2 h 08 min** (3.65 s per story per epoch, 132 steps) | |
| Peak VRAM | **9.04 + 9.17 GB** | well under each T4's 15.6 GB |

## 4. Metrics at each stage

Every stage uses the same prompt and constrained decoder. Validation (100 stories) was scored at every epoch. Test
(200 stories) was scored **once**, on the epoch chosen by validation.

![Validation accuracy and macro F1 by epoch](figures/fig1_metrics_by_epoch.svg)

| Stage | Accuracy | Macro P | Macro R | Macro F1 | Genres predicted (of 99) | Most-predicted genre |
|---|---|---|---|---|---|---|
| Val, epoch 0 (zero-shot) | 0.410 | 0.339 | 0.409 | 0.352 | 55 | Fantasy, 13% |
| Val, epoch 1 | 0.610 | 0.510 | 0.606 | 0.538 | 69 | Folklore, 6% |
| Val, epoch 2 | 0.720 | 0.662 | 0.717 | 0.678 | 80 | Fairy Tale, 5% |
| Val, epoch 3 | **0.750** | 0.678 | 0.747 | **0.698** | 80 | Techno-Thriller, 4% |
| **Test, zero-shot** | 0.420 | 0.424 | 0.424 | 0.383 | 67 | Fantasy, 12% |
| **Test, final (epoch 3)** | **0.715** | **0.718** | **0.712** | **0.686** | 90 | Horror, 4% |

Test by population: full stories 0.434 → **0.726**, flash fiction 0.320 → **0.640**.
Validation noise: 100 stories give an interval of about ±8 points around 0.75 (95% interval 0.66 to 0.83), so differences of a few points are noise.

![Training loss](figures/fig4_training_loss.svg)

Training loss, on the answer tokens only: 0.83 at the start → about 0.3 after epoch 1 → about 0.3 after epoch 2 → 0.09–0.15 in epoch 3.

## 5. What the metrics show

**a. Training first removes a bias, then sharpens boundaries.**
- Zero-shot, the model collapses many stories onto a few broad genres: "Fantasy" took 12–13% of all predictions (fair
  share: 2%), and only 55–67 of the 99 genres were ever used. Its macro precision (0.34) is *below* its recall (0.41),
  the signature of over-predicting a few labels.
- After training, 90 genres are used, no genre takes more than 4%, and precision equals recall (0.72 / 0.71).
- The model learned *this dataset's label set*.

**b. Returns diminish quickly, and training is stable.**

![Stories gained and lost](figures/fig2_gained_lost.svg)

| Transition | Gained (wrong → right) | Lost (right → wrong) |
|---|---|---|
| Val, epoch 0 → 1 | 26 | 6 |
| Val, epoch 1 → 2 | 16 | 5 |
| Val, epoch 2 → 3 | 7 | 4 |
| Test, zero-shot → final | 70 | 11 |

- Training rarely breaks what the base model already knew.
- Epoch 3 adds +3 points, inside the noise of a 100-story validation set (about ±8 points). Two epochs give almost all
  of the benefit.
- Training loss keeps falling while validation flattens. There's no overfitting (validation doesn't drop), but more
  epochs on 699 stories add little.

**c. Confidence becomes trustworthy.**
- The log-probability of the chosen label separates right from wrong answers better after training: median −0.02 vs
  −0.43, against −0.15 vs −0.61 zero-shot.
- Answers above −0.1 are **95% correct on validation and 90% on test**, and cover **53–56%** of stories (16–20%
  zero-shot).
- A deployment could flag the uncertain rest for review.

**d. The remaining errors are mostly neighbouring genres.**

![Test confusion matrix](figures/fig3_confusion_test.svg)

- The 13 genres with zero test recall are broad parents or near-synonyms of a sibling: Comedy and Satire (→ Humor),
  Science Fiction, Soft Science Fiction, Space Opera, Futuristic, Mythology, Fairy Tale, Family Drama (→ Domestic
  Fiction), Psychological Horror (→ Horror).
- With 7 training stories per genre, and every story generated from just a genre name, part of this error is likely
  irreducible: a story written for "Spy Fiction" and one for "Espionage" can be indistinguishable.
- Full 99 × 99 matrix: `figures/confusion_test_full.csv`.

**e. Every story length gains, long stories the most.**

| Story length (tokens) | Zero-shot | Final |
|---|---|---|
| < 1,060 | 0.41 | 0.64 |
| 1,060–1,301 | 0.49 | 0.79 |
| ≥ 1,301 | 0.36 | **0.72** |

  Zero-shot was confused most by long stories, which mix many themes. The shortest third, including flash fiction,
  gains least, because short texts carry fewer genre clues.

**f. The numbers generalise.** Zero-shot scored 0.41 on validation and 0.42 on test. The final model scored 0.75 on
validation and 0.715 on test. The small drop is the expected effect of choosing the epoch on validation, and it's
within the measured noise.

**g. A small bias remains.** "Historical Adventure" was predicted 6 times for 4 true test stories. It has double the
training data (14 stories).

## 6. Task 1 is preserved: before / after (`4_qa_preservation.py`)

The Task 1 chatbot answered 40 end-to-end questions three ways, in one process on **Colab, 1× T4**:
- **A:** base Qwen, exactly as submitted for Task 1;
- **B:** Task 2 adapter loaded but switched off (`disable_adapter()`);
- **C:** adapter on.

The 40 questions are a stratified subset of Task 1's 81-case evaluation set, covering all 21 question types. They are
scored by Task 1's own evaluation code, unchanged. Greedy decoding, full answers.

| Check | A: base | **B: adapter off** | C: adapter on |
|---|---|---|---|
| Raw output vs A: max logit difference, 3 fixed prompts | — | **0.0 / 0.0 / 0.0** | 1.5 / 6.7 / 4.3 |
| Same route as A | — | **40 / 40** | 37 / 40 |
| Same answer as A, word for word | — | **40 / 40** | 25 / 40 |
| Pass (all checks) | 95% | **95%** | 92% |
| Route correct | 100% | **100%** | 98% |
| Answer checks | 96% | **96%** | 93% |
| Recall@5 / MRR@10 (questions with a gold paragraph, n = 2) | 100% / 0.667 | 100% / 0.667 | 100% / 0.667 |
| Median seconds per question | 5.0 | 5.2 | 6.8 |
| Peak VRAM (one T4) | 11.21 GB | **11.34 GB** | 11.15 GB |

- **B equals A bit for bit.** Every Task 1 metric is therefore unchanged. That includes **faithfulness**, which was not
  re-judged (no LLM judge, to save GPU time): identical answers have identical faithfulness.
- **C shows that the switch does real work.** The logits move, 15 answers change wording, and 3 routes change. For
  example, a "what genre is …" question went to search instead of the database. One answer mixed in a second story.
- With the adapter on, QA drops only slightly (95% → 92%). The genre adapter alters QA rather than wrecking it, and
  switching it off removes even that.
- **Retrieval** (embedder + reranker) does not use Qwen. Task 1's 170-question retrieval evaluation (Recall@5 0.953,
  MRR@10 0.828) stands as measured. These numbers, and the 40-question check above, used the bge reranker; the check was not repeated with the gte reranker that Task 1 uses now.

**Techniques against catastrophic forgetting.** The base weights are frozen (LoRA); the adapter is separate and unmerged;
it is active only on classification calls. No QA data mixing (rehearsal) is needed, because QA never runs through the
adapter. The cost is classification latency: an unmerged adapter is slightly slower than a merged one.

## 7. VRAM budget (Task 1 + Task 2 ≤ 24 GB)

| Configuration | Peak VRAM |
|---|---|
| **Serving both tasks**: Qwen3.5-4B bf16 + embedder + bge reranker + Task 2 adapter (Colab, 1× T4) | **11.34 GB** |
| Classifier evaluation: bf16 base + adapter, longest test stories (Kaggle, 2× T4) | 8.63 + 5.95 = 14.58 GB |
| QLoRA training (one-off, not serving) | 9.04 + 9.17 GB |

Serving both tasks uses less than half of the 24 GB budget.

## 8. Augmentation experiment: chunk windows

**Result: no reliable gain. Not adopted. The final model is unchanged.**

| | Plain (final) | **Augmented** |
|---|---|---|
| Val accuracy, epoch 1 | 0.61 | **0.69** |
| Val accuracy, epoch 2 | 0.72 | **0.76** (macro F1 0.710) |
| Val accuracy, epoch 3 | 0.75 | — |
| Optimizer steps per epoch | 44 | 94 |
| Training time | 2 h 08 min (3 epochs) | 2 h 27 min (2 epochs) |
| Peak VRAM per T4 | 9.04 / 9.17 GB | 9.16 / 9.16 GB |
| **Test accuracy / macro F1** *(informational, after the model choice)* | **0.715 / 0.686** | 0.675 / 0.645 |

- **Below the bar.** Epoch-2 validation reached 0.76, under the pre-set 0.77.
- **The epoch-1 lead is mostly more optimizer steps.** An augmented epoch has 2.1× the examples. At equal steps,
  augmentation does not win: 94 steps gave 0.69 vs 0.72 for plain at 88 steps; 188 steps gave 0.76 vs 0.75 for
  plain at 132 steps.
- **Test confirms "no reliable gain".** Run after the decision, for information only. The augmented model scored 0.675
  vs 0.715 (story by story: +8 / −16, 163/200 identical predictions). McNemar exact p = 0.15, not significant either
  way.
- **Validation and test disagree in direction** (+1 point on validation, −4 on test). That is exactly why the rule
  required ≥ 5 points: adopting on the small validation lead would have picked the weaker model.
- **Flash fiction did not benefit,** although windows resemble short stories: 0.64 → 0.56 on 25 stories.
- **Peak VRAM is unchanged** (9.16 GB per T4): more data costs time, not memory.
- **Reading:** more views of the same 7 stories per genre add no new information about where one genre ends and
  another begins. That fits §5d: the remaining errors are label overlap, not a lack of text variety.
- **A side note:** on 75.5% of test stories at least one of the two models is right (vs 71.5% for the final model
  alone). An ensemble might add a few points; it needed a decoder that scores all 99 labels, which was built and
  tested in §8b.

Design of the experiment:
- **Hypothesis:** 7 stories per genre show each genre from too few angles.
- **Method:** each training story of ≥ 1,152 tokens also contributes ~768-token windows of whole paragraphs. That
  adds 790 windows from 365 stories, for 1,489 examples. The windows tile each story exactly (checked).
- **Training:** same prompt and hyperparameters, 2 epochs. Validation and test are untouched and scored on whole
  stories.
- **Decision rule, fixed before running:** adopt only if epoch-2 validation accuracy reaches ≥ 0.77, i.e. ≥ 5 points
  above the plain model (0.72). That is beyond the noise of a 100-story validation set.
- **Synthetic stories were tried afterwards:** see §8b. They did not pass the rule either. The 699 training
  stories and the dataset's leaked generation prompt were exported for that (`export_train_stories.py` →
  `task2/artifacts/train_export/`, training split only).

## 8b. Two more enhancements, both rejected by their rules

Each had its adoption rule written before the run, and the test set was **not scored** for either, because neither
reached its bar on validation (100 stories). The final model is unchanged: epoch 3, test 0.715.

| Idea | Rule (fixed before) | Result on validation | Decision |
|---|---|---|---|
| A baseline with no LLM: TF-IDF words + logistic regression (`9_tfidf_scores.py`) | reference point only | accuracy 0.650, right genre in its top 3 for 0.860; 5-fold cross-validation 0.54 ± 0.03; 2 ms per story | reference: the LLM gains 10 points over plain vocabulary |
| **Train on generated stories.** 333 stories written by Claude from the dataset's own generation prompt (234 full, 99 flash), added to the 699 real training stories, 3 epochs | best validation accuracy ≥ **0.80** | epoch 1 / 2 / 3 = 0.650 / 0.770 / 0.760 (plain model 0.610 / 0.720 / 0.750) | **Rejected.** Best 0.770 < 0.80. The gain of +1 to +5 points is inside the noise of a 100-story validation set. |
| **Score all 99 genres, not only the top one**, then correct over-used genres and average models (`7_score_all_labels.py`, `8_analyze_label_scores.py`) | cross-fitted validation accuracy ≥ **0.80** | final model alone 0.750; best single model 0.760; average of 4 models **0.770** (95% interval 0.68–0.85); calibration adds 0–1 point | **Rejected.** Best 0.770 < 0.80. |

What the two results say together:
- **Generated stories:** the current model gets only 0.541 on them (0.715 on real test stories), so they are harder or
  stylistically different, and training on them overfits (training loss 0.78 → 0.06) while validation stays flat.
  Cost: 195 steps, 10,582 s on 2× T4, peak 9.16 + 9.17 GB. Files: `task2/artifacts/synthetic/`, `task2/artifacts/qlora_synth/`.
- **All-label scores:** four models trained differently make mostly the same mistakes, so averaging them gains about
  2 points. The right genre is in the model's top 3 for about 90% of validation stories, so the limit is choosing
  between close genres (§8c), not finding the area.
- **Method check:** before the 4-model run, the best of the 99 scores matched the constrained decoder on 5 of 5
  stories. Scoring cost about 31 s per story (about 52 min per model on 2× T4).
- **Limits of this evidence:** the all-genre numbers are the summary the notebook printed (`t2_2_label_scores_report.md`);
  the per-story score files are not kept here. The cascade (the LLM chooses among TF-IDF's top 3, capped at 0.86, below
  the model's own top 3 of 0.90) was not tested; we expect little gain. The generated-stories
  training run was done once (about 3 hours), so its run-to-run spread was not measured.

## 8c. How sure are we of 0.715, and what limits it

Computed from the saved test predictions, no model run (`task2/src/10_confidence_and_ceiling.py` →
`task2/docs/t2_5_confidence_report.md`).

**Confidence intervals, 200 test stories, 95%:**

| Quantity | Value | Interval |
|---|---|---|
| Final model accuracy | 0.715 | **0.65 – 0.77** (Wilson; bootstrap gives 0.65 – 0.78) |
| Zero-shot accuracy | 0.420 | 0.36 – 0.49 (bootstrap) |
| **Gain over zero-shot** | **+0.295** | **+0.22 – +0.38** (paired bootstrap); 70 stories only the final model gets right, 11 only zero-shot, exact McNemar p ≈ 1e-11 |
| Final minus the augmented run (§8) | +0.040 | −0.01 – +0.09 (paired); 16 against 8, p = 0.15 |

The gain from training is certain; differences of a few points between runs are not. That is why every enhancement
had a rule of at least +5 points on validation (whose interval is wider still: 0.66–0.83 around 0.750). Macro F1 has no
interval on purpose: with 99 genres and about 2 test stories each, a bootstrap is biased low.

**What limits the accuracy.** The final model makes 57 errors on 200 stories.
- **16 of 57 (28%)** are between names that share a word (Psychological Horror → Horror, Techno-Thriller ↔ Technological
  Thriller, Mystery → Mystery Thriller). This is a rule, not an opinion.
- **30 of 57 (53%)** are between overlapping genres if I also count a short hand-written list of near-synonym pairs
  (Comedy / Satire → Humor, Family Drama ↔ Domestic Fiction, Espionage ↔ Spy Fiction). The list was written after
  reading the errors, so this is an upper bound, not a score. Counting all 30 as right would give 0.865, a ceiling
  estimate and not a result.
- **27 of 57 (47%)** are genuinely different genres (for example Folklore → Dreamlike, Futuristic → Dystopian).
- On validation the right genre is in the model's top 3 for about 90% of stories (§8b).

So 0.715 is not far from what the labels allow: the 99 genres overlap in meaning and there are only about 7 training
stories per genre. More text variety (§8b) did not help; more real stories per genre, or merging the overlapping
labels or counting a neighbouring genre as correct (merging would change the brief's 99-class task), is what could.

**Not done:** a strong LLM labelling the test set (time, and the test set is used once; the ceiling above is estimated from the errors instead); 5-fold cross-validation of the LLM (about 2 hours per run; it was done only for the TF-IDF baseline, 0.54 ± 0.03); a classification head (never trained, so no claim is made about it); repeating the generated-stories run (about 3 hours).

## 9. Challenges and how they were solved

| Problem | What happened | Solution |
|---|---|---|
| Slow GPUs | T4: no native bf16 and no fast Gated DeltaNet kernels, 6.1 s per story just to read it | Measured flash-linear-attention (88 s to compile, then 6.50 vs 6.11 s per story, identical predictions): **no gain on T4**, dropped. Trained in fp16 on 2 GPUs in parallel. |
| Memory | full-vocabulary scores for a 4K-token story ≈ 4 GB | scores computed at the ≤ 7 answer positions only; 4-bit base; 9 GB per GPU |
| fp16 start-up | the first ~12 optimizer steps overflowed and were skipped (`grad_norm NaN`, learning rate stuck at 0). A 2-step trial couldn't show learning. | Confirmed from the full log that training proceeds from step 15. Skipped steps also delay the learning-rate schedule. |
| Small sets | 100 validation and 200 test stories give a noise of about ±8 and ±6 points; the windows idea led by 1 point on validation and lost by 4 on test | A rule written before every run, the test set used once, and confidence intervals (§8c). |
| Overlapping labels | Comedy / Humor / Satire, Techno-Thriller / Technological Thriller, Spy Fiction / Espionage | Analysed in §5d. They cap reachable accuracy. |

## 10. What I would do differently

1. **Train on bf16 hardware** (L4 / A100): no fp16 skipped steps (better reproducibility), roughly 2–4× faster.
2. **Run long jobs in the background,** with checkpoints copied off the machine after every epoch.
3. **Validate inside training:** one forward pass per validation story gives the per-epoch curve without separate
   12-minute runs.
4. **Report with cross-validation:** with about 10 stories per genre, 5-fold cross-validation would put error bars on
   every number. §8c adds bootstrap intervals on the test predictions as a first step.
5. **Handle label overlap explicitly:** also report accuracy that credits a predicted genre in the same family, or
   train with label smoothing between known near-synonyms. §8c gives a rough estimate (30 of 57 errors), not a method.
6. **Measure CPU cost from the start:** shorter inputs (first 1–2K tokens) are the obvious CPU speed lever (Task 3).
   Its accuracy cost could have been measured alongside training.

## 11. Reproduce

```bash
python task2/src/1_make_splits.py                                   # CPU, seconds
# GPU (Kaggle 2× T4 — task2/notebooks/task2_kaggle.ipynb):
python task2/src/2_zero_shot.py --split test                       # stage 0
torchrun --nproc_per_node 2 task2/src/3_train_qlora.py --stop-after 3 --out task2/artifacts/qlora_3ep
python task2/src/2_zero_shot.py --split val  --adapter task2/artifacts/qlora_3ep/adapters/epoch_N --out …/eval_epoch_N
python task2/src/2_zero_shot.py --split test --adapter task2/artifacts/qlora_3ep/adapters/epoch_3 --out …/test_epoch_3
# GPU (Colab 1× T4 — task2/notebooks/task2_colab_qa.ipynb):
python task2/src/4_qa_preservation.py --adapter task2/artifacts/qlora_3ep/adapters/epoch_3
python task2/src/5_make_figures.py                                  # CPU: figures from saved predictions
python task2/src/10_confidence_and_ceiling.py                       # CPU: intervals and error analysis (section 8c)
# All-genre scoring (GPU): 7_score_all_labels.py per trained model, then 8_analyze_label_scores.py (task2/notebooks/task2_kaggle_label_scores.ipynb); generated stories: task2/notebooks/task2_kaggle_synth.ipynb
```
Measured on Kaggle and Colab with torch 2.11.0, transformers 5.24.1, peft 0.22.0.
