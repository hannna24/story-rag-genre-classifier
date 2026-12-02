# Task 1 — experiment: do the better-ranked passages give better answers?

Status: **run and graded 2026-12-01; the rule's verdict is "not met" (one safeguard missed by one case); the user chose B (default back to bge, larger regression check); the larger check met both its rules, so gte is the default for good (`docs/task1_reranker_regression.md`, 2026-12-01) — see "Result" and "Decision" at the end.** The design, the grading protocol,
the prediction and the rule below were fixed before any answer was generated.

## Why
The reranker experiments (`docs/task1_reranker_test.md`) measured the SEARCH only: with gte-reranker-modernbert-base the passage that holds
the answer reaches the top 5 for 71% of no-name questions instead of 33%, and for 82% of reworded ones instead of 57% (106 paired items,
confirmed on 45 that were never used). Nobody has yet let the chatbot WRITE an answer to these questions, with either reranker. Three things
could still go wrong between a better ranking and a better answer: the 4B answer model may not use the passage it is given; it may be
distracted by the other passages the better ranking brings; and the switch may change something that worked (routing, scoping, the easy
questions). So the default was switched to gte (`src/retrieval/search.py`, 2026-12-01) on the retrieval evidence, and this experiment is the
safeguard: if the answers do not get better, or something gets worse, the default goes back.

## What is tested
Same chatbot, same answer model (Qwen3.5-4B, greedy, `max_new_tokens` 200), same prompt, same search; only the reranker differs.

| | before | after |
|---|---|---|
| reranker | bge-reranker-base (278M) | gte-reranker-modernbert-base (149M) |

* **Hard stage (the main test).** Each question goes through the chatbot's DETAIL pipeline: hybrid search (BM25 + dense, RRF, 30 + 30) →
  reranker → the top 4 chunks, each with one neighbour on each side → the 4B model (`k` 4, `window` 1, the shipped GPU settings).
  **The router is bypassed** (the route is forced to "detail"): this test is about the reranker, not about whether a vague question is sent to
  the detail route. How the router treats no-name questions is a separate question (the "ask back when unsure" step, not part of this work).
* **Regression stage.** The 40 chatbot cases of the Task 2 QA check (`task2/artifacts/qa_preservation/cases_40.jsonl`, a stratified subset of
  `e2e_small` covering all 21 question families), with the router in the loop, scored by `eval_e2e.py`'s own Scorer. On 2026-11-28 the chatbot
  with bge passed 38 of 40. This stage asks only: does the switch break anything that worked?

## Data
358 questions, each answered once with each reranker (716 answers):
* the **106 paired items** of the harder set, each in its three phrasings (original / reworded / no name) = 318 questions. 61 pairs are the ones
  gte was chosen on; 45 are the held-out pairs from paragraphs nobody had used. A pair counts only if it has all three versions and no writer
  flag, exactly as in the retrieval analysis;
* the **40 false-premise questions** (the question assumes something that does not happen in the story).

The order is a fixed shuffle (seed 42) and the two answers to one question are written one after the other, so a run that is cut short still
holds a balanced paired sample. Answers are appended to the file as they are made; a rerun skips what exists.

## How the answers are graded
No reference answers exist, only the gold paragraph each question was written from. The answers are graded by **Claude Sonnet subagents,
blind to the reranker** (`src/eval/claude_judge.py`):
* the judge sees the whole story (numbered paragraphs), the question, the answer, and which paragraph holds the answer (for a false-premise
  question: what the story says instead); it is never told there are two systems; items are shuffled with random ids;
* labels: `correct` (the key facts are right), `partly`, `wrong` (answers something else, contradicts the story, or describes another story),
  `not_found` (says it cannot find the answer). For false-premise questions: `corrects` / `not_found` / `accepts` (goes along with the false
  assumption). Plus a flag `unsupported` (states a specific fact the story does not support);
* if both rerankers produced the same text, it is graded once and both systems get the same grade;
* **second opinion:** a random 25% of the items (stratified by question type) is graded again by independent Claude Opus subagents who do not see
  the first grades. The rule needs 85% agreement on correct vs not correct.

## Alternatives considered
| Choice | Chosen | Not chosen, and why |
|---|---|---|
| Who grades | Claude, blind, second opinion on a sample | the local Qwen (grades its own answers, known to be lenient); word-overlap rules (cannot grade free-form answers; `eval_e2e.py` uses them only where a case lists exact facts) |
| Router | bypassed in the hard stage, in the loop in the regression stage | full path everywhere: a no-name question may be routed away from detail, which would hide the reranker effect behind a routing effect that has its own step |
| Questions | all 106 pairs + 40 false-premise, splits reported separately | the 45 held-out pairs only (about 40 min, but too few original questions to see a regression of a few points) |
| Reusing answers when two prompts are identical | no: every answer is generated | prompts are identical for only 31 of 358 questions (9%), so reuse saves ~4% of the work and adds a path to get wrong |
| Decoding | greedy, one answer per question, as shipped | several samples per question: more robust, but not how the chatbot runs and several times the cost |
| Context size | k 4, window ±1, the shipped GPU setting | the CPU setting (k 2): a Task 3 question, left for its own step |

## Prediction, made before the run from the saved scores
Rebuilding the prompt the chatbot would build (same loop as `Chatbot._detail`) from the saved reranker scores of both systems:

| | passage with the answer is IN THE PROMPT, bge | gte |
|---|---|---|
| original (106) | 96% | 96% |
| reworded (106) | 57% | 86% |
| no name (106) | 45% | 78% |
| reworded + no name (212) | 51% | 82% (gte only 69 of the 72 changed cases, bge only 3) |

So answers can gain up to about 30 points on the hard questions, if the 4B model uses the passage it is given; and nothing should change on
the original questions (the passage is in the prompt for both). The rule below asks for a third of that.

## Adoption rule (set before the run)
gte stays the default reranker **only if all three hold** (and the integrity checks pass):
1. **Claim.** On the reworded + no-name questions (212, both systems answered, both graded), the share of answers graded `correct` rises by
   **at least 10 points over bge, with exact McNemar p < 0.05** (two-sided, on the paired answers).
2. **Original questions.** On the 106 original questions the share of `correct` answers falls by **at most 5 points** (answer noise alone moves
   this by about ±3 points on 106 questions; a 2-point limit would trip by chance).
3. **Regression suite.** On the 40 cases gte passes **at least as many as bge minus 1**.

Integrity (if one fails the verdict is "not decided", and the cause is fixed first): at least 95% of the (system, question) pairs have an answer
without error; every answer has a grade; the second judge agrees on correct vs not correct for at least 85% of the sample; and the chatbot's
reranked top 5 equals the earlier retrieval experiment's (same top-1 and same five passages) for at least 95% of the questions of each system,
which shows that the switch loads the same model and ranks the same.

Outcomes. All hold → gte stays, the docs and CLAUDE.md say so. Claim fails → the default goes back to bge (`DEFAULT_RERANKER =
BASELINE_RERANKER` in `search.py`); the retrieval result stands but "does not carry to answers", and the reader or the prompt is what to look
at next. A safeguard fails → back to bge, and the failing cases are read before anything else.

## Also reported (not decision criteria)
Correct answers by phrasing with Wilson intervals; lenient accuracy (`correct` + `partly`); the 61 selection pairs vs the 45 held-out pairs
separately; the label mix per system; what the reader does with and without the right passage in the prompt (how much of the retrieval gain
becomes answer gain, how often it states unsupported facts or says "not found" when the passage is missing); the false-premise questions
(share that accept the false assumption); the regression cases that changed; the reranker's time and the whole answer's time on the T4, and the
peak VRAM of the whole process.

## Caveats known before the run
* The router is bypassed, so this does not show how often a real no-name question reaches the detail route.
* Claude grades Claude-written questions against passages Claude wrote questions from; a second Claude judge shares blind spots with the first.
  The sample agreement and the disagreement list are there to expose it, not to remove it.
* One GPU (Colab T4, fp16), one greedy answer per question. The gap between the 61 pairs gte was chosen on and the 45 held-out ones is reported,
  because a choice made on a set looks better on it than on new data.
* A no-name question can have a legitimate answer in another story; it is graded against the gold story, as in every retrieval test here.
* The regression stage has 40 cases: it can only catch a visible break, not a one-point drift.

## Files
* `src/eval/score_answers.py` (run), `src/eval/claude_judge.py` (grading), `src/eval/analyze_answers.py` (the rule); Colab notebook
  `notebooks/colab_answers.ipynb`, package `artifacts/colab/story-ai_colab_answers.zip`.
* Run on Kaggle (GPU T4 x2, Internet on, a background "Save & Run All" commit): `notebooks/kaggle_answers.ipynb` with the same package. One process
  on one GPU is the default (about 2 hours); `TWO_GPUS = True` runs two processes, one per GPU (`score_answers.py --shard K/N`, then
  `--merge-shards N`; tested on the stub only). The Kaggle test run (`SMOKE = True`, 2026-12-01) took 6 minutes and both rerankers passed 3 of 3
  regression cases; the real run was started the same night.
* Outputs in `artifacts/eval/answers/`: `answers.jsonl`, `regression_<system>.jsonl`, `answers_run_info.json`, `judge/` (batches, key, grades,
  agreement), `judgments.jsonl`, `answers_analysis.md` / `.json`.
* Tested before the run, on the laptop CPU with no answer model (`--llm stub`: real search, both rerankers, prompt building and gold-passage
  checks; only the answer text is faked): the smoke path (8 questions + the regression stage) end to end; a resume after the last line of two
  result files was cut in half (the broken lines are dropped, nothing is redone); the package run from a fresh unzip; the earlier retrieval
  experiment's top 5 reproduced by the new wiring for 5 of 6 (question, reranker) pairs, the sixth differing only by a swap at ranks 4–5
  (CPU fp32 against the GPU fp16 of the experiment).
* Tested on a fake 716-answer set built from the saved scores (real prompts, fake answers and grades): the grading export (685 items, ten even
  batches; 31 identical answers shared), the checker, the second-judge sample, the merge and the analysis, and the six ways the verdict must NOT
  be "keep" (no second judge, no gain, originals −8 points, regression −3 cases, 10% errors) — each gave the intended verdict.
* `tests/test_rerank_guard.py`: the fp16 → fp32 reload on NaN / inf scores, with fake models (34 unit tests pass).

## Result (Kaggle T4, 2026-12-01: one process on one GPU, 140 min, peak VRAM 11.44 GB, both rerankers in fp16 with no fallback to fp32)
Graded by 9 Claude Sonnet agents blind to the reranker (622 items: the 716 answers, 94 of which were the same text from both rerankers and were graded once) and, for a random 25% (157
items), by 3 independent Claude Opus agents. Full report: `artifacts/eval/answers/answers_analysis.md`.

**By the rule fixed before the run: NOT MET, because one safeguard failed by one case. The rule's outcome is to go back to bge-reranker-base.**

| Rule | Needed | Measured | Met |
|---|---|---|---|
| Claim: correct answers, reworded + no name (212) | ≥ +10 points, p < 0.05 | **+26.4 points (50% → 77%)**, gte only right for 62 questions, bge only for 6, p < 0.0001 | yes |
| Safeguard: original questions (106) | fall ≤ 5 points | +1.9 points (92% → 94%; 1 against 3) | yes |
| Safeguard: regression cases (40) | gte passes ≥ bge − 1 (at least 37) | **bge 38, gte 36** | **NO** |

Integrity, all met: 716 answers, none missing, no errors; every answer graded; the second grader agrees with the first on correct vs not correct for 96% of its 157 items (kappa 0.92; exact label
95%; the "unsupported" flag 99%); the chatbot's reranked top 5 equals the earlier retrieval experiment's for 356 of 358 questions with bge and 355 of 358 with gte (top-1 identical for all 358): the
switch loads the same models and ranks the same.

**The prediction held.** Before the run, from the saved scores: the right passage in the prompt for the hard questions 51% → 82% and for the original ones 96% → 96%. Measured: 51% → 82% and 96% → 96%.

| Answers judged correct | original | reworded | no name | reworded + no name |
|---|---|---|---|---|
| bge-reranker-base | 92% | 58% | 43% | 50% |
| gte-reranker-modernbert-base | 94% | 80% | 74% | **77%** |

The gain is the same on the 61 pairs the reranker was chosen on (48% → 75%, +27.0) and on the 45 held-out pairs (53% → 79%, +25.6), so it is not a selection effect.

**Where the gain comes from** (extra checks added after seeing the grades; not part of the rule):
* **Not "can't find" → correct, with no more wrong answers.** Over all 318 questions: wrong answers 17 against 17 (7.5% → 7.5% on the hard ones, 10 against 10 changed places, p = 1); "I can't find that" 87 → 28;
  correct 205 → 263. States unsupported facts 14.6% → 15.6% (p = 0.86).
* **It holds under the strictest reading** (correct AND no unsupported claim): 46% → 69% (+23.1 points, p < 0.0001); lenient (correct or partly): +26.9.
* **The reader is the same for both.** With the right passage in the prompt it is right 95% (bge) / 92% (gte) of the time; the difference is how often the passage is there (51% → 82% on the hard questions).
* **When the right passage is missing, the picture shifts:** with bge the reader says "can't find" 77% of the time and is wrong 15% (107 cases); with gte 43% and 36% (42 cases). The count of wrong answers is about
  the same (16 against 15), but each miss is now more often a confident wrong answer, because gte's passages look more relevant.
* False-premise questions (informational, 40): corrects 8 → 6, says "can't find" 31 → 33, accepts the false premise 1 → 1.
* Speed on the T4: reranker 220 → 425 ms (median), whole answer 9.2 → 9.9 s (median) and 16.7 → 20.3 s (p95); peak VRAM of the whole process 11.44 GB.

**The regression cases that changed (both failures are gte's; 2 against 0, exact McNemar p = 0.5, so statistically they could be chance):**
1. `gen_oos_5`, an out-of-scope question, "Who wrote these stories?": with bge the passages were unrelated and the model said "I can't find that in these stories" (pass); with gte it received passages from three stories
   and answered "the stories were written by Jack and O'Neal…, Thomas…, Mr. Johnson…", mistaking characters for authors (fail). This is the mechanism above: more relevant-looking passages can tempt the model to invent.
2. `hand_023`, a follow-up: "How many children do the Winstons have?" then "What are their names?": with bge the first answer came from the Winstons story, the chatbot kept that story, and the follow-up was answered
   from it (Emily and Daniel); with gte the final answer came from three other stories (other characters' names), so the story was lost (fail).
Two cases fail with both rerankers (`hand_001`, an over-refusal; `hand_015`, "Who is the Reaper?").

Note on the rule itself: "at least bge minus 1" on 40 cases is a tight limit. Two cases are 5 points, inside the noise of a suite this small; the rule was fixed before the run and is applied as written.

## Decision
**Rule's outcome: not met → go back to bge-reranker-base.** The claim passed by a wide margin and the failure was one case on a small suite, so the choice was the user's. Options: (A) follow the rule
and stop; (B) follow the rule now and run a larger regression check with a new rule fixed before it, and switch to gte for good if it passes; (C) keep gte, which overrides the rule.

**The user chose B (2026-12-01).** Done the same day: `DEFAULT_RERANKER` in `src/retrieval/search.py` is bge-reranker-base again (`DEFAULT_RERANKER = BASELINE_RERANKER`); gte is kept under its own name,
`GTE_RERANKER`, and `score_answers.py` names both models explicitly; the comments in `rerank.py`, `chatbot.py`, `app.py` and `eval_e2e.py` and the docs say bge is the default. The larger check is
`docs/task1_reranker_regression.md` (290 cases, rule and prediction written before the run); gte takes over for good only if it passes.

**Outcome of B (2026-12-01): the larger check met both rules, so gte is the default for good.** The 290 cases of the end-to-end suite were answered with both rerankers: bge 267, gte 267 (R1 needed at least 260),
and gte failed 7 of the 31 "not in these stories" cases against bge's 6 (R2 allowed +2). The two cases that had cost gte the first check came back (`gen_oos_5`, `hand_023`) but were offset by cases gte won;
flips: 3 each way. `DEFAULT_RERANKER = GTE_RERANKER` in `src/retrieval/search.py` again, and the comments and docs say so. Details: `docs/task1_reranker_regression.md`.
