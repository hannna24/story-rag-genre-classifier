# Task 1 — experiment: find the story first (story-level search)

Status: **run 2026-11-30; result: rejected (see "Result" at the end).** The design and the adoption rule below were fixed before the run.

## Why
The harder question set (`docs/task1_hard_questions.md`) showed where the search fails: without names the story of the best chunk is
right for only 51% of questions (84% on the old ones). The right story is in the top 5 chunks for 82% of no-name questions but the gold
passage for only 36%, and the reranker follows shared names and generic phrases. We already have what a story-level search needs:
999 summaries (written by Claude, used by Summarize mode).

## Idea
Two stages, like finding a page in a library: (1) pick the right **book** by ranking the 999 stories with their summaries plus the
chunk evidence we already have; (2) pick the **passage** by reranking only the chunks of the top few stories.

## Design (fixed before the run)
- **Story text** = the chunks' header form (`Title / Genre`) + the summary with its trailing citation tag removed. Documents are
  embedded bare with Qwen3-Embedding-0.6B; the question uses the same query vector as today's chunk search, so the primary adds no
  model call.
- **Story rankers:** `chunk` (today: a story's best reranked chunk), `summary_dense` (cosine to the summary vector),
  `summary_bm25` (BM25 over the summaries), `fused` = reciprocal rank fusion (k = 60) of the three. **Primary = fused.**
- **Passages:** all non-appendix chunks of the top K fused stories are scored by bge-reranker-base and ordered by that score.
  **Primary K = 3.** K = 1, 2, 5 are reported as a sensitivity check and are not candidates for adoption.
- **Data and metric:** the same 302 questions, the 61 paired items, recall@5 with the gold paragraph covered, exactly as the baseline.
  The baseline is recomputed in the same run and compared with the earlier run (integrity check).

## Adoption rule (set before the run)
Adopt the primary only if, on the 61 paired items, **no-name recall@5 rises by at least 10 points (exact McNemar p < 0.05) and
original recall@5 drops by at most 2 points.** Otherwise reject it and report the numbers.

## Also reported (not decision criteria)
story@1/3/5 of every ranker; recall@1/3; whether the gold passage is in the prompt under today's rule (top 4 chunks ± 1) and the CPU
rule (top 2 ± 1), with prompt size; passages reranked and latency per stage; whether a score gap can flag "not sure which story"
(the ask-back idea); false-premise questions: share that land in the named story.

## Alternatives considered
- Summary-only ranking, no chunk evidence: kept as one of the rankers, so its value is visible.
- Hedged lists (2 chunks of story 1 plus 1 each of stories 2 and 3): more knobs to tune on a small set; the K sweep covers the same trade-off.
- Query rewriting / HyDE: one extra LLM call per question (about 5 tokens/s on CPU), so too slow for Task 3.
- Index-time questions per chunk (doc2query / HyPE): a larger change; later if this is not enough.
- A summary-specific query instruction: a second query embedding per question; left out so the primary stays free at query time.

## Caveats known before the run
- Claude wrote both the questions and the summaries, so the match may look better than with real user wording (a shared style). The
  original questions are written by Qwen and act as the control for "nothing got worse", not for the gain. If the result is positive,
  a Qwen-written reworded set (`make_questions.py --paraphrase`) is the follow-up check.
- 61 items: intervals are about ± 12 points; only large differences are claimed.
- K stories means K × about 7 passages for the reranker instead of up to 60: faster, but if the right story is not in the top K nothing
  in the list is right, whereas today's list hedges across many stories. The K sweep shows this trade-off.

## Cost at deployment (estimate)
Summary vectors 999 × 1,024 in fp16 = 2 MB. Story ranking = one matrix product plus BM25 over 999 short texts (about 1 ms). The reranker
reads at most about 21 passages for K = 3 instead of 20 to 60.

## Files
`src/eval/score_story_level.py` (Colab run, keeps every score), `src/eval/analyze_story_level.py` (analysis, no model),
`notebooks/colab_story_level_search.ipynb`, results `artifacts/eval/hard_set/story_level_scores.jsonl` + `_info.json`,
analysis `artifacts/eval/hard_set/story_level_analysis.md`.

## Result (Colab T4, 302 questions in 210 s, 999 summaries embedded in 16 s, peak 1.92 GB)
**The rule says REJECT.** On the 61 paired items the primary (fused story ranking, K = 3) gave:
- no-name recall@5 **0.36 → 0.38**: +2 points (9 questions gained, 8 lost, p = 1.0). The rule needed +10 with p < 0.05.
- original recall@5 **0.98 → 0.85**: −13 points (8 lost, none gained, p = 0.008). The rule allowed −2.

Integrity: today's search, recomputed in this run, reproduces the earlier run exactly (302/302 identical reranked top 5, probability
difference 0.0000).

| story right at rank 1 / in the top 3 | today (chunks) | summary dense | summary BM25 | fused (primary) |
|---|---|---|---|---|
| original | 0.84 / 1.00 | 0.53 / 0.66 | 0.59 / 0.79 | 0.75 / 0.87 |
| reworded | 0.51 / 0.70 | 0.31 / 0.51 | 0.23 / 0.39 | 0.51 / 0.70 |
| no name | 0.51 / 0.75 | 0.49 / 0.61 | 0.43 / 0.51 | 0.61 / 0.72 |

| recall@5 of the gold passage | today | story-first K = 1 | K = 2 | **K = 3 (primary)** | K = 5 |
|---|---|---|---|---|---|
| original | 0.98 | 0.74 | 0.80 | **0.85** | 0.89 |
| reworded | 0.57 | 0.49 | 0.53 | **0.53** | 0.56 |
| no name | 0.36 | 0.49 | 0.43 | **0.38** | 0.33 |

What the numbers say:
1. The summaries carry some signal for no-name questions: the fused story ranking puts the right story first for 61% instead of 51%
   (14 questions gained, 8 lost, p = 0.29: not significant on 61 items).
2. Mixing three rankers with equal weight hurts the questions that already worked. For 8 original questions the right story left the top 3:
   the dense summary ranked it beyond 10 (a summary does not contain a paragraph's details), BM25 and the chunks ranked it first, and the
   fusion still pushed it down, because a story that is mid-ranked in all three lists beats one that is first in two and absent in the third.
3. Keeping only the top K stories throws away the hedge that today's list has across many stories.
4. The gold passage is in the prompt no more often than today: top 4 chunks ± 1 gives 95% / 56% / 52% today against 87% / 52% / 46% with K = 3.

**Exploratory (after the fact, so not decision criteria; any follow-up needs its own pre-registered test on new questions):**
- Commit to the top story (K = 1): no-name recall@5 0.36 → 0.49 (22 → 30 of 61, p = 0.18) but original 0.98 → 0.74 (p < 0.0001).
- Expand instead of filter (today's pool plus all chunks of the top 3 stories): the gold passage is among the candidates for 57 of 61
  no-name questions (46 today), yet recall@5 stays at 22 of 61. **With the right passage available, the reranker still ranks it in the
  top 5 for only about one no-name question in three, so the reranker, not candidate generation, is the bottleneck for hard questions.**
- When all three story rankers agree on the top story (19% of questions) it is right 35 of 35 times; when they disagree it is right for
  77% of original, 48% of reworded and 36% of no-name questions. A "not sure which story" signal for an ask-back step, with low coverage.
- False-premise questions: the named story ranks first for 28 of 40 (today 35 of 40).
- Cost: story ranking 1.2 ms; reranking 23 passages 171 ms against 54 passages 241 ms today.

**Decision: not adopted. Today's pipeline stays.** Recorded as rejected, like the window augmentation in Task 2.

## What it leads to
The exploratory finding puts the headroom in passage ranking: a candidate set that contains the answer for 93% of no-name questions
produces a top 5 that contains it for 36%. That led to a stronger-reranker test on saved candidate sets (`task1_reranker_test.md`: Qwen3-Reranker-0.6B,
bge-reranker-v2-m3, gte-reranker-modernbert-base; gte won). Two cautions at the time: Qwen3-Reranker-0.6B was 6 times slower than bge-reranker-base on a T4 (docs/task1_retrieval_eval.md),
so it would be a GPU-only choice that does not fit the CPU deployment of Task 3; and any tuned follow-up should be tested on the 70
paragraphs of the 170-question set that this work did not use, not on the 61 items used here.
