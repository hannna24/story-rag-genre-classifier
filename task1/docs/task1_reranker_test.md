# Task 1 — experiment: a stronger reranker on the saved candidates

Status: **run 2026-11-30; gte-reranker-modernbert-base passes the rule and was CONFIRMED on new questions 2026-12-01 (see "Confirmation
result" at the end).** The candidates, the data and the adoption rule were fixed before the run.

## Why
Two results point at the same place. On the harder questions the reranked top 5 contains the gold passage for only 36% of no-name and
57% of reworded questions (`docs/task1_hard_questions.md`). And when the story-level experiment gave the reranker a candidate set that
contains the gold passage for 93% of no-name questions, recall@5 stayed at 36% (`docs/task1_story_level_search.md`, exploratory). So the
limit is how the reranker orders the passages it is given. Reworded questions keep one name and are closer to real use, so they matter
as much as the no-name ones; a truly vague question cannot be answered by any reranker and is a separate feature (ask back when unsure).

## What is tested
Same questions, same candidates, a different scorer. For each question the candidate passages are exactly what bge-reranker-base reads
today (the pool of up to 60 chunks, saved in `story_level_scores.jsonl`). Three rerankers score them with the repository's own
`Reranker` class and its prompt/instruction, with no tuning:

| candidate | size | how it scores | licence | why it is here |
|---|---|---|---|---|
| Qwen3-Reranker-0.6B | 0.6B | an LLM answers yes/no, score = P(yes) | Apache 2.0 | same family as our embedder and LLM; tied with bge-base on the easy set, never tried on hard questions |
| bge-reranker-v2-m3 | 0.57B | cross-encoder | MIT | the common stronger step up from bge-reranker-base |
| gte-reranker-modernbert-base | 0.15B | cross-encoder | Apache 2.0 | smaller than today's reranker, so it could also help the CPU deployment |

Published comparisons disagree on which is best (BEIR numbers put jina-reranker-v3 first, Qwen3-Reranker-0.6B and bge-reranker-v2-m3
behind it in one setup and ahead in another), so the choice is made on our data.

Not tested, and why: jina-reranker-v3 (CC BY-NC licence, the same reason the project rejected jina-embeddings-v5); mxbai-rerank-v2 (needs its
own package and prompt format); Qwen3-Reranker-4B and above (too slow for any deployment here); LLM listwise reranking with the 4B model
(about 5 tokens/s on CPU).

## Data
The 61 paired items of the harder set (the same paragraph asked three ways), all 302 questions are scored. The baseline numbers are the
saved bge-reranker-base results, reproduced exactly by the previous run.

## Adoption rule (set before the run)
A candidate is adopted for Task 1 (GPU) only if, on the 61 paired items and on today's candidate pool:
- **hard questions (reworded + no-name pooled, 122 paired outcomes): recall@5 rises by at least 10 points over bge-reranker-base, with
  exact McNemar p < 0.0167** (0.05 divided by 3 candidates), **and**
- **original questions lose at most 2 points of recall@5.**

If several candidates pass, the larger pooled gain wins; a tie goes to the faster one. If one passes, it is confirmed on new questions
(the 70 paragraphs of the 170-question set not used so far) before it is final. Otherwise the experiment is recorded as rejected.

## Also reported (not decision criteria)
Per-phrasing recall@1/3/5 with intervals; whether the gold passage is in the prompt (top 4 chunks ± 1 and the CPU rule, top 2 ± 1) with
prompt size; the same candidates plus the chunks of the top-3 stories (exploratory ceiling); false-premise questions: can the score tell
them from answerable ones; the score-gap confidence gate; latency per passage and peak GPU memory.

## Caveats known before the run
- The reworded and no-name versions of one paragraph are not independent, so the pooled p-values are slightly optimistic; the
  10-point effect size and the corrected threshold are meant to compensate. Per-phrasing numbers are shown next to the pooled one.
- 61 items: intervals are about ± 12 points. The questions were written by Claude, not a person.
- Task 3 (CPU) is not decided here: bge-reranker-base costs 0.29 s per passage on the laptop and Qwen3-Reranker-0.6B was 6 times slower
  than it on a T4, so a candidate that wins here needs its own CPU measurement before it could enter the CPU deployment.

## Files
`src/eval/score_rerankers.py` (Colab run, keeps every score), `src/eval/analyze_rerankers.py` (analysis, no model),
`notebooks/colab_reranker_test.ipynb`, results `artifacts/eval/hard_set/reranker_scores_*.jsonl`,
analysis `artifacts/eval/hard_set/reranker_analysis.md`.

## Result (Colab T4, 302 questions × 3 rerankers in 1,220 s)
**By the rule fixed before the run, `gte-reranker-modernbert-base` wins. This is provisional until it is confirmed on new questions.**

| recall@5, 61 paired items, today's candidate pool | original | reworded | no name | hard pooled gain | p | original drop | verdict |
|---|---|---|---|---|---|---|---|
| bge-reranker-base (today) | 0.98 | 0.57 | 0.36 | | | | |
| bge-reranker-v2-m3 | 0.98 | 0.75 | 0.57 | +0.197 | < 0.0001 | 0 | passes |
| **gte-reranker-modernbert-base** | **0.98** | **0.77** | **0.74** | **+0.287** | < 0.0001 | 0 | **passes, largest gain: adopted** |
| Qwen3-Reranker-0.6B | 0.95 | 0.77 | 0.70 | +0.270 | < 0.0001 | 0.033 | fails: original questions lose 2 (limit 2 points = 1 question) |

Exact McNemar, today only / candidate only: gte no name 0 : 23 (p < 0.0001), reworded 1 : 13 (p = 0.002); bge-reranker-v2-m3 no name
0 : 13, reworded 1 : 12; Qwen3 no name 0 : 21, reworded 1 : 13; Qwen3 on the original questions 2 : 0 (p = 0.5).

**Checked:** the gains are not an artifact of ties. Scores were stored to 5 decimals, but no candidate scores 0.99999 or more, the top
candidate is never tied, and recall@5 is identical with ties broken in order, reversed or at random.

What it means for the answer (share of questions whose prompt contains the gold paragraph / median prompt tokens):

| rule | today | gte-reranker-modernbert-base |
|---|---|---|
| top 4 chunks ± 1 (GPU rule), original / reworded / no name | 95% / 56% / 52% (about 1,830–2,100 tokens) | 98% / 82% / 87% (1,730–2,000 tokens) |
| top 2 chunks ± 1 (CPU rule), original / reworded / no name | 90% / 46% / 36% (about 1,000–1,170 tokens) | 97% / 77% / 69% (900–1,080 tokens) |

Recall@1 also rises: original 0.72 → 0.92, reworded 0.26 → 0.67, no name 0.15 → 0.54. A better reranker lets the small CPU prompt
(k = 2) find the passage almost as often as the big GPU prompt did before.

Cost on the T4, reranker only, per 54-passage pool: today about 208 ms (earlier run); gte 442 ms (0.7 GB peak); bge-reranker-v2-m3 702 ms
(2.8 GB); Qwen3 1,992 ms (1.7 GB). The precision gte ran in is not recorded (the script reloads a model in fp32 if fp16 gives NaN; the
0.7 GB peak suggests fp32), so its T4 time may be pessimistic.

Other findings:
- **False-premise questions** are still not separable by a reranker score (AUROC against reworded and no-name questions 0.27 to 0.58 for
  every reranker): they need a check in the answer step.
- **The score-gap gate** is far more precise with two of the new rerankers: a gap of at least 2 logits is right for 93% / 100% (reworded /
  no name) with bge-reranker-v2-m3 and 94% / 97% with Qwen3, against 70% / 75% today, firing for about half the questions. gte's scores are
  compressed, so the same threshold almost never fires (8% / 0% / 0%); its threshold would have to be re-calibrated. A confidence signal for
  an ask-back step is better built on bge-reranker-v2-m3 or Qwen3 scores.
- **Exploratory:** with the extra candidates of the story-level run (the gold passage is a candidate for 93% of no-name questions) gte reaches
  recall@5 0.85 (no name) and 0.79 (reworded).

## Confirmation on new questions (rule written 2026-11-30, before the confirmation run)
The winner was chosen among three candidates on the same 61 items, so it is confirmed once on questions it has never seen: the 70
paragraphs of the 170-question set that were not used (items 101 to 170), turned into reworded and no-name questions by the same
method, the same agents' instructions and the same checks (answer in the paragraph, specific enough, one name or none). No
false-premise questions are needed for this check.

**Confirmed if, on the new paired items (all three versions, no writer flag):**
- reworded + no-name pooled recall@5 of gte-reranker-modernbert-base is at least 10 points above bge-reranker-base's, with exact
  McNemar p < 0.05 (one candidate, so no correction), **and**
- the original questions lose at most 2 points of recall@5.

Only today's search (keyword + dense + hybrid + bge-reranker-base) and gte are run, on the full candidate pool of today's search. If
the rule is not met, gte is not adopted and the first result is recorded as not confirmed. The size of the gain on the new items is
reported with its interval whatever the outcome.

**The confirmation set as built (2026-12-01).** 70 paragraphs from 69 stories (12 of those stories also appear in the first set, with
other paragraphs and other questions); 140 new questions were written (10 Sonnet agents' worth of the same instructions, 7 batches), the
script rejected none, the 3 Opus verifiers rejected 29 (17 reworded, 12 no-name). Kept: 70 original + 53 reworded + 58 no-name; 50 items
have all three versions, **45 after leaving out 5 items a writer flagged: these 45 are the confirmation population** (90 pooled hard
outcomes; the first set had 61 items and 122). Files: `artifacts/eval/questions_hard_heldout.jsonl`, `artifacts/eval/hard_set_heldout/`.

## Limits
- 61 items, a choice among three candidates on the same items (hence the corrected threshold), questions written and checked by Claude.
- This measures ranking only; the answers themselves are not evaluated yet.
- T4 latency only; nothing is measured on the CPU.

## Decision and what is open
- **Provisionally adopted for Task 1 (GPU): gte-reranker-modernbert-base.** Today's reranker stays until the confirmation below passes.
- **Confirmation (our rule):** build reworded and no-name questions for the 70 paragraphs of the 170-question set that were never used,
  and run today's search and the winner once on them. Expect the same direction; the effect is large, so about 50 paired items are enough.
- **Task 3 (CPU):** gte is smaller than today's reranker (149M against 278M parameters), so it could also be faster on the laptop, but
  that depends on a llama.cpp conversion and a CPU measurement that have not been done.

## Confirmation result (Colab T4, 181 questions in 89 s, 45 paired items never used before)
**Confirmed by the rule written before the run: gte-reranker-modernbert-base is adopted for Task 1 (GPU).**

| recall@5, 45 new paired items, today's candidate pool | original | reworded | no name | hard pooled gain | p | original change |
|---|---|---|---|---|---|---|
| bge-reranker-base (today) | 0.96 | 0.56 | 0.29 | | | |
| **gte-reranker-modernbert-base** | **0.98** | **0.89** | **0.67** | **+0.356** | < 0.0001 | +2.2 points (one more question) |

Exact McNemar, today only / gte only: reworded 0 : 15 (p = 0.0001), no name 0 : 17 (p < 0.0001), original 0 : 1. Recall@1: original
0.78 → 0.91, reworded 0.24 → 0.76, no name 0.09 → 0.42.

Is the gold paragraph in the prompt (today → gte): top 2 chunks ± 1 (the CPU rule) 93% / 51% / 36% → 96% / 84% / 71%; top 4 chunks ± 1
(the GPU rule) 98% / 69% / 44% → 96% / 93% / 76% (original / reworded / no name; the original questions lose one question at the
four-chunk rule and are unchanged at recall@5).

**Checks:** all 181 gold paragraphs are covered by a chunk; the keyword ranks of the 70 new original questions equal the earlier run (70 of
70, so the same index and code); recall@5 is identical with ties broken in order, reversed or at random (no saturated scores). The gain on
unseen questions (+35.6 points pooled) is larger than on the first 61 items (+28.7), which removes the worry that choosing among three
candidates on the same items had inflated the first number.

Cost on the T4, reranker only: 415 ms per 54-passage pool against about 210 ms for today's reranker in the same run (2 times slower; 0.7 GB
peak). As before, gte's scores are compressed, so a score-gap threshold of 2 logits almost never fires (it would need re-calibrating).

**Decision.** gte-reranker-modernbert-base is the Task 1 reranker. It was switched on as the default on 2026-12-01, switched back the same day because the answers check (`docs/task1_reranker_e2e.md`) found the gain real
(correct answers on the hard questions 50% → 77%) but its small regression safeguard failed by one case (bge 38, gte 36 of 40), and **switched on for good the same evening**: a larger regression check with a rule fixed beforehand
(`docs/task1_reranker_regression.md`, 290 cases) found no difference (267 against 267 passed) and met both its rules. `DEFAULT_RERANKER = GTE_RERANKER` in `src/retrieval/search.py`; the previous reranker is `BASELINE_RERANKER` and the scripts
behind the numbers above are pinned to it by name, so they still reproduce. Not yet done: measuring gte on the CPU for Task 3 (the user left it for later; the CPU chatbot uses bge as a Q8_0 GGUF).
