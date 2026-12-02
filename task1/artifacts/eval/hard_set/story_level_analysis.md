# Story-level search — results (analysis of the saved scores)

- Run: Tesla T4, 302 questions in 210 s, peak VRAM 1.92 GB; 999 summaries embedded in 16.0 s.
- Baseline reproduction (this run vs the earlier run): identical reranked top 5 for 302/302 questions; largest reranker-probability difference 0.0000
- Paired population: 61 items. Rule fixed before the run (docs/task1_story_level_search.md).

STORY-LEVEL SEARCH — 61 paired items

story right at rank 1 / in the top 3:
| phrasing | today (chunks) | summary dense | summary BM25 | fused |
|---|---|---|---|---|
| original | 0.84 / 1.00 | 0.53 / 0.66 | 0.59 / 0.79 | 0.75 / 0.87 |
| reworded | 0.51 / 0.70 | 0.31 / 0.51 | 0.23 / 0.39 | 0.51 / 0.70 |
| no name | 0.51 / 0.75 | 0.49 / 0.61 | 0.43 / 0.51 | 0.61 / 0.72 |

recall@5 of the gold passage:
| phrasing | today | story-first K=1 | K=2 | K=3 (primary) | K=5 |
|---|---|---|---|---|---|
| original | 0.98 | 0.74 | 0.80 | 0.85 | 0.89 |
| reworded | 0.57 | 0.49 | 0.53 | 0.53 | 0.56 |
| no name | 0.36 | 0.49 | 0.43 | 0.38 | 0.33 |

DECISION (rule fixed before the run): no-name recall@5 +0.02 (new only 9, today only 8, p = 1.0); original drop +0.131  ->  **REJECT**

## Tests (exact McNemar, paired items)

| comparison | only the first | only the second | p |
|---|---|---|---|
| original: fused vs chunk, story@1 | 10 | 5 | 0.3018 |
| original: fused vs chunk, story@3 | 8 | 0 | 0.0078 |
| reworded: fused vs chunk, story@1 | 11 | 11 | 1.0000 |
| reworded: fused vs chunk, story@3 | 9 | 9 | 1.0000 |
| no_name: fused vs chunk, story@1 | 8 | 14 | 0.2863 |
| no_name: fused vs chunk, story@3 | 11 | 9 | 0.8238 |
| original: today vs story-first K=3, recall@5 | 8 | 0 | 0.0078 |
| reworded: today vs story-first K=3, recall@5 | 4 | 1 | 0.3750 |
| no name: today vs story-first K=3, recall@5 | 8 | 9 | 1.0000 |

## Recall@1 / @3 / @5 with 95% intervals

| pipeline | phrasing | recall@1 | recall@3 | recall@5 |
|---|---|---|---|---|
| baseline | original | 0.72 [0.60-0.82] | 0.92 [0.82-0.96] | 0.98 [0.91-1.00] |
| baseline | reworded | 0.26 [0.17-0.38] | 0.46 [0.34-0.58] | 0.57 [0.45-0.69] |
| baseline | no name | 0.15 [0.08-0.26] | 0.28 [0.18-0.40] | 0.36 [0.25-0.49] |
| story-first K=1 | original | 0.62 [0.50-0.73] | 0.70 [0.58-0.80] | 0.74 [0.62-0.83] |
| story-first K=1 | reworded | 0.29 [0.20-0.42] | 0.41 [0.29-0.54] | 0.49 [0.37-0.61] |
| story-first K=1 | no name | 0.16 [0.09-0.28] | 0.41 [0.29-0.54] | 0.49 [0.37-0.61] |
| story-first K=2 | original | 0.64 [0.51-0.75] | 0.77 [0.65-0.86] | 0.80 [0.69-0.88] |
| story-first K=2 | reworded | 0.28 [0.18-0.40] | 0.44 [0.33-0.57] | 0.53 [0.40-0.65] |
| story-first K=2 | no name | 0.12 [0.06-0.22] | 0.33 [0.22-0.45] | 0.43 [0.31-0.55] |
| story-first K=3 | original | 0.67 [0.55-0.78] | 0.79 [0.67-0.87] | 0.85 [0.74-0.92] |
| story-first K=3 | reworded | 0.28 [0.18-0.40] | 0.43 [0.31-0.55] | 0.53 [0.40-0.65] |
| story-first K=3 | no name | 0.12 [0.06-0.22] | 0.29 [0.20-0.42] | 0.38 [0.27-0.50] |
| story-first K=5 | original | 0.70 [0.58-0.80] | 0.84 [0.72-0.91] | 0.89 [0.78-0.94] |
| story-first K=5 | reworded | 0.26 [0.17-0.38] | 0.44 [0.33-0.57] | 0.56 [0.43-0.68] |
| story-first K=5 | no name | 0.12 [0.06-0.22] | 0.26 [0.17-0.38] | 0.33 [0.22-0.45] |

## Is the gold passage in the prompt? (share / median tokens)

| rule | original | reworded | no name |
|---|---|---|---|
| baseline, top 4 ± 1 | 95% / 1829 | 56% / 2092 | 52% / 2099 |
| baseline, top 2 ± 1 | 90% / 993 | 46% / 1070 | 36% / 1165 |
| story-first K=1, top 4 ± 1 | 75% / 1274 | 48% / 1298 | 49% / 1295 |
| story-first K=1, top 2 ± 1 | 74% / 900 | 43% / 912 | 41% / 940 |
| story-first K=3, top 4 ± 1 | 87% / 1651 | 52% / 1804 | 46% / 1857 |
| story-first K=3, top 2 ± 1 | 80% / 969 | 44% / 1014 | 38% / 1026 |

## Can a score flag "not sure which story"? (for the ask-back idea)

AUROC for telling a right top story from a wrong one (0.5 = no signal); "agree" = the three rankers name the same top story.

| phrasing | top-1 right | summary cosine gap | fused gap | reranker gap (today) | rankers agree: share / precision |
|---|---|---|---|---|---|
| original | 0.75 | 0.671 | 0.617 | 0.606 | 30% / 100% (n=18) |
| reworded | 0.51 | 0.568 | 0.545 | 0.552 | 5% / 100% (n=3) |
| no name | 0.61 | 0.755 | 0.514 | 0.524 | 23% / 100% (n=14) |

## False-premise questions and cost

- Named story ranked first: story-level 28/40 (today 35/40); in the top 3: 37/40.
- Per question (median, T4): story ranking 1.2 ms, passage rerank 170.9 ms for 23 passages (K = 3); today's rerank 241.4 ms for 54 passages.
