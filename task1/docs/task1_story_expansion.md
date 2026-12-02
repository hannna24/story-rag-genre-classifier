# Task 1 — experiment: read all the passages of the stories the reranker likes (story expansion), and the adaptive search with the gte reranker

Status: **run 2026-12-01 on Kaggle; story expansion (E3) passes the retrieval rule narrowly, the adaptive search + gte (A5) does not; recorded as "not adopted"** (see "Result" and "Decision" at the end). The
design, the rule, the prediction and the caveats below were fixed before any number of this experiment was produced. Retrieval only: the chatbot is not changed by this experiment.

## Why
Two questions led here.

1. The adaptive-fusion test (`docs/task1_adaptive_fusion.md`) was rejected, and its report showed why: the approach is about as good as our own search **without a reranker**; the whole gap to
   today's pipeline is the gte reranker. We were asked: *what if the reranker is added to that approach?* (That test's rule said "both no: nothing to follow up", so this is a new test with its own rule.)
2. Looking at where the remaining misses are (saved results only, nothing run), with gte the reranker is no longer the weak part. On the 106 paired items (61 selection + 45 held-out), per phrasing:

| | original | reworded | no name |
|---|---|---|---|
| the right **story** is among today's candidates (BM25 30 + dense 30 → ≤ 60 chunks) | 99% | 97% | 98% |
| the right **passage** is among them | 98% (104/106) | 85% (90/106) | 75% (79/106) |
| gte recall@5 (right passage in its top 5) | 98% (104/106) | 82% (87/106) | 71% (75/106) |
| lost before the reranker (not a candidate) | 2 | 16 | 27 |
| lost at the reranker (a candidate, but below the top 5) | 0 | 3 | 4 |

So the misses now happen **before** the reranker: the right story is there, the right paragraph of it is not. A better story-finder (the adaptive search) can add at most 2–3% of questions
as new *stories*. What can add passages is reading **all the chunks of the stories that look right**. If every chunk of gte's best M stories is added to today's candidates, the right passage
would be among the candidates (coverage, not recall@5) for:

| candidates | original | reworded | no name | extra chunks to score (median) |
|---|---|---|---|---|
| today's pool | 104/106 | 90/106 (85%) | 79/106 (75%) | – |
| + all chunks of gte's best 1 story | 104/106 | 96/106 (91%) | 96/106 (91%) | 1 / 3 / 4 |
| + best 3 stories | 105/106 | 99/106 (93%) | 100/106 (94%) | 14 / 16 / 16 |
| + best 5 stories | 105/106 | 101/106 (95%) | 102/106 (96%) | 25 / 27 / 27 |

(computed from the saved gte scores; the gte top-1 story is the right one for 85% / 84% of the reworded / no-name questions, top-3 for 92% / 93%). Whether gte then puts that passage into its
top 5 among more, similar-looking candidates is exactly what the run measures.

## What is tested (same 318 questions as the adaptive test: the 106 paired items of the harder set, each asked three ways)
All arms end the same way: **gte-reranker-modernbert-base scores every candidate, the candidates are ranked by that score, recall@5 is read from the top 5.** A cross-encoder scores each
(question, passage) pair on its own, so adding candidates never changes the scores of the others; no "second pass" over old candidates is needed.

* **T — today (control).** Today's pool (saved: BM25 30 + dense 30, equal-weight RRF, ≤ 60 chunks) → gte. Re-scored in the same run, so every arm is measured on the same machine and library versions.
* **A — the adaptive search + gte (what was asked).** Run the notebook's approach exactly as in `src/retrieval/adaptive_fusion.py` (BM25 with stems and stop words + dense, story lists, weighted RRF,
  T 1.4 / weights 0.5 and 5, nothing tuned) → its best **K** stories → **all chunks of those stories are added to today's pool** → gte. **Primary: K = 5.**
* **E — story expansion (new, no new search).** gte scores today's pool; the best **M** stories (each placed by its best chunk's score) get **all their chunks** added; only the new chunks are scored;
  everything is ranked by gte. **Primary: M = 3.**
* Exploratory (reported, not decision criteria): E with M = 1, 2, 5; A with K = 3, 10; E(3) and A(5) together. They cost no extra GPU time: one scoring pass covers the chunks of gte's best 5 stories
  and of the adaptive search's best 10.

The chunks of a story are its non-appendix chunks (the "alternative endings" chunks of two stories can never be the gold passage and are left out, as in every earlier analysis). The candidates are
scored from `embed_text` (title / genre / section header + body), as the pipeline does.

## Yardstick
recall@5 of the gold **passage**: one of the top 5 ranked chunks covers the gold paragraph (the definition of every earlier retrieval experiment). Also reported: recall@1 / @3, the share of questions
whose gold passage is among the candidates, the right story at rank 1 / 3 / 5, and — because what counts for the answer is what the LLM reads — whether the gold passage is in the prompt under the
chatbot's rule (top 4 chunks ± 1 neighbour; and top 2 ± 1, the CPU rule) with its size in tokens.

## Rule (fixed before the run)
Two comparisons, each arm against T. **Arm X beats T** only if all four hold:
1. on the 212 reworded + no-name questions, recall@5 is **at least 5 points higher** than T's (T's is expected to be 162/212 = 76.4%; so X needs at least 173/212);
2. the paired exact McNemar test (X only / T only) gives **p < 0.025** (two arms share α = 0.05), with more X-only than T-only;
3. on the 106 original questions, recall@5 is **not more than 2 points lower** than T's (at most 2 questions);
4. the gain on the reworded + no-name questions is **positive in each split on its own** (61 selection pairs and 45 held-out pairs; the first set is where gte was chosen and where the
   "ceiling" table above was first looked at, the second is the clean check).

**Integrity conditions** (if one fails, the run is void: find the cause and rerun; no arm is judged):
* all 318 questions are scored;
* the control reproduces the earlier gte run: for at least 95% of the 318 questions the top-5 chunks (as a set) of the re-scored pool equal the top 5 of the saved gte scores for the same pool;
* the adaptive search reproduces its own earlier report: the right story at rank 1 / within 5 is 84% / 96% (original), 55% / 83% (reworded), 53% / 76% (no name), each within 1 point.

**What each outcome leads to**
* E beats T: the next step is an end-to-end **answers check** (the same design as `docs/task1_reranker_e2e.md`: blind grading, a regression suite), not a switch. It also needs a CPU cost decision for Task 3
  (every extra passage costs about 0.3–0.4 s in llama.cpp; E(3) adds about 16). The cheaper settings of the exploratory table (E(1) adds about 4) can be considered then, and are confirmed by that test, not by this one.
* A beats T and E does not: the same, for A.
* Both beat T: compare them directly (exact McNemar, A against E, same four conditions with E as the base). A goes forward only if it beats E by the rule; otherwise E goes forward (no new search code,
  no BM25 / NLTK dependency, the story ranking is the one gte already made).
* Neither beats T: recorded as tested and not adopted, like the story-level search and the adaptive search.

## Prediction (written before the run)
* **E(3):** the gold passage is among the candidates for 105/106 original, 99/106 reworded and 100/106 no-name questions (computed above; the run should reproduce it up to fp16 noise).
  Today gte converts 97% (reworded) and 95% (no name) of the covered questions into a top-5 hit; with more, similar-looking candidates I expect 90–95%, so recall@5 of about **0.84–0.89 reworded and
  0.80–0.88 no name**, i.e. a gain of about **+6 to +12 points** on the hard questions (from 76.4%), original unchanged (±1). I expect E to pass.
* **A(5):** smaller. The adaptive search has the right story in its best 5 for only 80% of the hard questions (gte's own ranking: 94–96%), and its extra candidates overlap what E would add.
  I expect a gain of **+1 to +7 points**, more likely failing the +5 / p < 0.025 bar than passing, and **E(3) ≥ A(5)**.
* **Cost:** E(3) scores about 16 more passages per question (about +0.13 s on a T4 at 8 ms a passage); A(5) about 20–35 more.

## Caveats known before the run
* Retrieval only. More same-story passages in the candidates could change answers in ways recall@5 does not see (for example an out-of-scope question looking more answerable); that is what the answers
  check is for. The false-premise questions are not used here (no gold passage).
* E cannot find a story that is not among today's candidates (about 2–3% of the hard questions); A can, in principle.
* Claude wrote our questions, and 212 hard questions give wide intervals for differences of a few points.
* The selection pairs were used to choose gte and were looked at for the ceiling table above; the held-out pairs are the clean check (condition 4).
* A is run on our chunks and vectors, not the notebook's own chunking; its settings were tuned on the notebook's questions and did not transfer in the earlier test (the confidence dial is "BM25 trusted" for only
  13–14% of our reworded / no-name questions). Nothing is re-tuned here.
* gte is the chatbot's default reranker for good since the larger regression check of 2026-12-01 (`docs/task1_reranker_regression.md`); this test builds on gte and pins it by name. Story expansion with bge as the story picker is not tested: bge has the right story first for only about half of the hard questions.

## Files
`src/retrieval/story_expansion.py` (the candidate-building functions, no model), `src/eval/score_story_expansion.py` (the experiment, GPU), `src/eval/analyze_story_expansion.py` (the rule and the report, no GPU),
`tests/test_story_expansion.py`, `notebooks/kaggle_story_expansion.ipynb` + `artifacts/colab/story-ai_kaggle_expansion.zip` (built by `notebooks/build_kaggle_expansion.py`). Outputs in
`artifacts/eval/expansion/`: `expansion_scores.jsonl`, `expansion_run_info.json`, `query_vectors.npz`, `expansion_analysis.md` / `.json`.

## Result (Kaggle T4, 2026-12-01: 318 questions, 348 s, gte in fp16 with no fallback to fp32; report `artifacts/eval/expansion/expansion_analysis.md`, recomputed on the laptop from the saved scores with an identical output)
**Integrity: all met.** 318 of 318 questions scored; the re-scored control has the same top 5 as the earlier gte run for 100% of them; the adaptive search reproduced its earlier report exactly (right story first / in the
first five: original 84% / 96%, reworded 55% / 83%, no name 53% / 76%).

**By the rule: E3 (story expansion) beats T; A5 (the adaptive search + gte) does not; the rule sends E3 forward.**

| | T: today | **E3**: + all chunks of gte's best 3 stories | **A5**: + all chunks of the adaptive search's best 5 stories |
|---|---|---|---|
| recall@5, reworded + no name (212) | 76.4% (162) | **82.1% (174)** | 79.7% (169) |
| gain, exact McNemar | – | **+5.7 points, 16 against 4, p = 0.0118** | +3.3 points, 11 against 4, p = 0.1185 |
| recall@5, original (106) | 98% (104) | 99% (105) | 99% (105) |
| gain in the 61 selection pairs / the 45 held-out pairs | – | +7.4 / +3.3 | +4.9 / +1.1 |
| rule | – | all four conditions met | gain and p not met |

The pass is narrow: the bar was 173 of 212 and E3 has 174 (the p-value is not narrow: 16 against 4). Reworded 82% → 85%, no name 71% → 79%; recall@1 hardly moves (60% → 61%), the gain is at ranks 2–5, and all 16
questions E3 won were passages that were not candidates under T (they enter at ranks 1–5).

**The prediction.** The coverage numbers reproduced exactly (the right passage among the candidates: 99% / 93% / 94% for original / reworded / no name, against 98% / 85% / 75% today). The recall@5 gain, +5.7 points, came out a
little under the +6 to +12 predicted: with more, similar-looking candidates gte turns fewer of the covered no-name questions into top-5 hits (84% against 95% today; reworded 91% against 97%). For A5 the prediction held (+3.3 inside
+1 to +7, below the bar, and E3 ≥ A5).

**Exploratory settings** (not decision criteria; all against T on the 212 hard questions): E1 (the best story only, +4 chunks) +4.2 points, p = 0.023; E2 +4.2; E5 +5.7 (+27 chunks, no better than E3); A3 +2.4, p = 0.27;
A10 (+62 chunks) +5.2, p = 0.019; E3 + A5 together +6.1, p = 0.007 (+35 chunks). So the adaptive search helps as a candidate source only when it is made to read ten stories, at four times the cost of E3; its best 5 stories
cover the right passage for 93% of the reworded but only 85% of the no-name questions (E3: 93% / 94%).

**Does the gain reach what the LLM reads?** (an extra check added after seeing the result, not part of the rule; computed offline in the same way, this measure gave exactly the prompt coverage that the answers check then measured, 51% → 82%, and the share of correct answers followed it, 50% → 77%). **On the GPU rule (top 4
chunks ± 1 neighbour) it does not: the right passage is in the prompt for 84.4% of the hard questions today and 84.4% with E3 (4 gained, 4 lost, p = 1).** Of the 16 questions E3 wins on recall@5, 11 already had the right
passage in today's prompt: the neighbour window had pulled it in next to a chunk that was already ranked. On the CPU rule (top 2 chunks ± 1) it does: 75.0% → 77.8% with E3 (6 gained, 0 lost, p = 0.031), 79.2% with E5 (9 / 0),
78.3% with A10; the original questions 96% → 97%.

**Cost.** E3 scores a median of 16 more passages per question: +0.12 s on the T4 (gte ≈ 8 ms a passage), and roughly +5–6 s on the CPU stack (about 0.3–0.4 s a passage with the Q8_0 bge reranker; gte is not measured there),
on a detail question that takes about 35 s end to end (about +15%).

## Decision
**Decided with the user, 2026-12-01: story expansion is recorded as "passes the retrieval rule, not adopted", and the answers check is not run.** The adaptive search + gte (A5) is rejected by its rule.

Why. The rule written before the run said: E3 beats T on recall@5, so the next step would be an end-to-end answers check (and a CPU cost decision). The extra check made after the result (the part "Does the gain reach what the LLM
reads?") shows that on the GPU the right passage is in the prompt as often with or without expansion (84% against 84%), so an answers check should find no difference, and it would cost about two and a half hours of GPU plus
the grading; on the CPU the gain (+2.8 points of prompt coverage on the hard questions, none on the easy ones) costs about 5–6 s a question, which is not a good trade today. The finding that matters stays: with gte the
remaining misses on the hard questions happen before the reranker (the right story is a candidate, its right paragraph is not), and the neighbour window already hides most of them from the LLM.

Nothing in the chatbot was changed (`src/retrieval/story_expansion.py` is not called by it). Deck slides 58 and 59 (2026-12-01). If Task 3 latency improves enough to pay 5 s, the CPU rule is the place to look again (E5 gives
79% against 75% in the CPU prompt).
