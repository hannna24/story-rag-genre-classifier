# Task 1 — a harder retrieval test (reworded, no-name, false-premise questions)

Built and run 2026-11-30. Code: `src/eval/claude_questions.py` (build), `src/eval/score_retrieval.py` (GPU run, keeps every score),
`src/eval/analyze_hard_set.py` (analysis, no model). Raw numbers: `artifacts/eval/hard_set/analysis.md` and `.json`.

## Why a harder test
The 170-question set flatters the search. 87% of its questions contain a character name of their story and the median question
shares half its content words with the gold paragraph, so recall@5 is already 0.95 and no improvement could show. A harder set
is the ruler for the next changes. It does not improve anything by itself.

## How the set was built
- **Paired design.** For 100 of the existing gold paragraphs (98 stories, 65 genres) Claude wrote two more questions about the
  same fact: **reworded** (different words, exactly one character name kept) and **no name** (different words, people described
  by role, no proper name at all). Plus **40 false-premise** questions: a real character and an event that never happens.
  The same paragraph asked three ways means a drop comes from the phrasing, not from a harder paragraph.
- **Writers:** 10 Claude Sonnet agents, 10 stories each, each reading the whole story. **Verifiers:** 5 Claude Opus agents that never
  saw the writers' output or notes. For every question they decided: is the answer in the gold paragraph, and is the question
  specific enough to point to one story; for false premises, is the premise really false.
- **Checks.** A script enforces the rules (one name or none, no run of four words copied from the story, one sentence, no title).
  240 questions written; 0 rejected by the script; **38 rejected by the verifiers** (25 reworded, 13 no-name); all 40 false premises
  confirmed false. Kept: 100 original + 75 reworded + 87 no-name + 40 false-premise.
- **Paired population: 61 items** with all three versions and no writer flag (73 complete triples, 12 of them flagged by a writer
  because the original question is not fully answered by its paragraph). All paired comparisons use these 61.
- **What changed from the original questions:** word overlap with the gold paragraph, median 0.50 → 0.00; questions with a proper
  name 87% → 100% (exactly one) for reworded and 0% for no-name.
- **A rule I applied afterwards.** My first merge enforced "specific enough" only for no-name questions; the verifiers had judged it
  for both. I applied it to reworded questions too (10 more rejected) before any retrieval had been run.

## The run
Colab, Tesla T4, 302 questions in 122 s, peak 1.84 GB. The Task 1 setting, unscoped: BM25 top 30 and Qwen3-Embedding-0.6B top 30,
fused by reciprocal rank (a pool of up to 60 chunks), all scored by bge-reranker-base. Every score is saved.
Per question (median): keyword 0.7 ms, dense 47 ms, hybrid 57 ms, rerank 208 ms.
**Integrity:** the gold paragraph is covered by a chunk for 262/262 questions; keyword ranks equal the earlier run for 99/100 original
questions, and the one difference is a tie between four identical chunks (that story repeats a paragraph word for word).

## Results (61 paired items, recall@5 with 95% intervals)
| phrasing | keyword | dense | hybrid | + reranker |
|---|---|---|---|---|
| original | 0.93 [0.84–0.97] | 0.79 [0.67–0.87] | 0.95 [0.86–0.98] | **0.98** [0.91–1.00] |
| reworded | 0.31 [0.21–0.44] | 0.51 [0.39–0.63] | 0.61 [0.48–0.72] | **0.57** [0.45–0.69] |
| no name | 0.23 [0.14–0.35] | 0.43 [0.31–0.55] | 0.39 [0.28–0.52] | **0.36** [0.25–0.49] |

Exact McNemar tests on the same paragraphs, reranked top 5: original vs reworded 25 : 0, original vs no name 38 : 0 (both p < 0.0001);
reworded vs no name 20 : 7 (p = 0.019). Hybrid vs reranked is not significant in any phrasing (p 0.50–0.75), and for no-name questions
dense search alone (0.43) is nominally better than the full pipeline (0.36, p = 0.42).

**Where the 39 no-name misses come from (reranked top 5):** 28 have chunks of the right story in the top 5 but not the gold passage
(18 of them with the gold passage in the pool, ranked below 5; 10 with it not in the pool), 9 have the right story in the pool but not
in the top 5, 2 never found the story.

**Does the system know which story it is?** The story of the top chunk is right for 84% of original questions but 51% of reworded and
no-name ones; the right story is in the top 3 for 70–75% of them.

**The confidence gate (gap between the best chunk and the best chunk of another story) does not carry over.**
On the old questions a gap of at least 2 (logit scale) fired for 75% of questions and was right 100% of the time. On reworded questions
it fires for 33% and is right 70% of the time, on no-name 39% and 75% (20–24 questions each). The reranker is confidently wrong.
I read six such cases: they are real retrieval errors, not ambiguous questions. The reranker follows shared names ("Alex", "Lucy",
"Elara") and generic phrases ("their investigation led them to"), while the gold passage matches the described event much better.

**What the model reads (offline estimate from the saved scores, not a measured answer).** Share of questions whose prompt contains the
gold paragraph / median prompt tokens:

| rule | original | reworded | no name |
|---|---|---|---|
| today, top 4 chunks ± 1 (GPU) | 95% / 1,829 | 56% / 2,092 | 52% / 2,099 |
| top 2 chunks ± 1 (CPU default) | 90% / 993 | 46% / 1,070 | 36% / 1,165 |
| story first, whole story if ≤ 1,500 tokens | 84% / 1,206 | 51% / 1,194 | 49% / 1,150 |
| gap ≥ 2: story first, else today | 95% / 1,311 | 56% / 1,951 | 54% / 1,749 |

Reading the whole top story does not help: the top story is wrong half the time. The CPU default (k = 2) loses 5 points on the old
questions and 10 to 16 points on the hard ones.

**False-premise questions.** Retrieval lands in the story the question names (top 1: 35/40, top 5: 39/40). The reranker's top score
for them (median 0.72) is higher than for answerable reworded (0.17) and no-name (0.06) questions: a score floor cannot refuse them
without refusing hard answerable questions first (AUROC 0.28 and 0.22 against 0.83 for the original questions). They need a check in
the answer step, which the end-to-end run has to measure.

## What this says
1. Names carry the search: recall@5 falls from 0.98 to 0.57 with the wording changed and to 0.36 with the names removed.
2. bge-reranker-base helps only when names are present. On hard questions it adds nothing over hybrid search.
3. The bottleneck is finding the story. Passage choice inside the right story is the second problem.
4. A confidence signal validated on the easy set is not valid on the hard one: this is the main reason to keep a harder set.

## Limits
- 61 paired items: intervals are about ± 12 points, so only large differences are claimed.
- Questions are written and checked by Claude, not by a person; a 20-question human read of `hard_set/set_report.md` was not done.
- No-name questions are long (median 30 words) because they need detail to point to one story.
- The stories are formulaic and some repeat paragraphs, so the gold paragraph can be matched by an identical one elsewhere (flagged items are
  left out of the paired set).
- One embedder, one reranker, one run: the reranker comparison is for bge-reranker-base only.

## What followed
1. **Story-level search from the 999 summaries we already have**, then choose the passage inside the
   chosen stories only. Run and rejected: no-name recall@5 0.36 → 0.38 (10 points needed), original 0.98 → 0.85 (`task1_story_level_search.md`).
2. **A stronger reranker on the saved pools** (Qwen3-Reranker-0.6B, bge-reranker-v2-m3, gte-reranker-modernbert-base): adopted. gte-reranker-modernbert-base lifts no-name recall@5 from 0.36 to 0.74 (`task1_reranker_test.md`).
A rule was set before each run: adopt only if recall@5 on the hard questions rises by at least 10 points (exact McNemar p < 0.05 for the story-level search, p < 0.017 for the three-reranker test) and the original
questions lose no more than 2 points.
