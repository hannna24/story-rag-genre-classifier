# Harder question set — retrieval results (analysis of the saved scores)

- Run: Tesla T4 , torch 2.14.1+cu130, peak VRAM 1.84 GB, 302 questions in 122 s; embedder `sentence-transformers:Qwen/Qwen3-Embedding-0.6B`, reranker `cross-encoder:BAAI/bge-reranker-base`.
- Latency per question (median, T4): keyword 0.7 ms, dense 47.4 ms, hybrid 56.5 ms, rerank of the pool 207.7 ms (p95 272.4 ms).
- Questions: {'original': 100, 'reworded': 75, 'no_name': 87}. **Paired population: 61 items** that have all three versions and no writer flag (same paragraph, same fact; only the phrasing changes). "all" = every question that was run.

## 1. Recall@5 (the right chunk is in the top 5)

Paired items, 95% Wilson interval in brackets.

| phrasing | keyword | dense | hybrid | + reranker |
|---|---|---|---|---|
| original | 0.93 [0.84–0.97] | 0.79 [0.67–0.87] | 0.95 [0.86–0.98] | 0.98 [0.91–1.00] |
| reworded | 0.31 [0.21–0.44] | 0.51 [0.39–0.63] | 0.61 [0.48–0.72] | 0.57 [0.45–0.69] |
| no name | 0.23 [0.14–0.35] | 0.43 [0.31–0.55] | 0.39 [0.28–0.52] | 0.36 [0.25–0.49] |

All questions that were run (not the same items per phrasing, so only a cross-check):

| phrasing | n | keyword | dense | hybrid | + reranker |
|---|---|---|---|---|---|
| original | 100 | 0.88 | 0.78 | 0.92 | 0.98 |
| reworded | 75 | 0.33 | 0.55 | 0.57 | 0.57 |
| no name | 87 | 0.20 | 0.42 | 0.37 | 0.34 |

## 2. Are the differences real? (exact McNemar, paired items)

| comparison | only the first hits | only the second hits | p |
|---|---|---|---|
| rerank: original vs reworded | 25 | 0 | 0.0000 |
| rerank: original vs no name | 38 | 0 | 0.0000 |
| rerank: reworded vs no name | 20 | 7 | 0.0192 |
| original: hybrid vs reranked | 0 | 2 | 0.5000 |
| reworded: hybrid vs reranked | 6 | 4 | 0.7539 |
| no name: hybrid vs reranked | 6 | 4 | 0.7539 |
| no name: dense vs reranked | 9 | 5 | 0.4239 |
| reworded: dense vs reranked | 11 | 15 | 0.5572 |

## 3. Where the misses come from (reranked top 5, paired items)

| outcome | original | reworded | no name |
|---|---|---|---|
| hit | 60 | 35 | 22 |
| right story, gold passage ranked below 5 | 0 | 5 | 18 |
| right story, gold passage not in the pool | 1 | 6 | 10 |
| right story in the pool but not in the top 5 | 0 | 13 | 9 |
| right story not in the pool | 0 | 2 | 2 |

## 4. Does the system know which story the question is about?

Story chosen by the best single chunk (max) or by the sum of a story's three best chunk scores (sum3).

| phrasing | top-1 story, max | top-1, sum3 | right story in top 3 (max) | in top 5 (max) |
|---|---|---|---|---|
| original | 0.84 | 0.90 | 1.00 | 1.00 |
| reworded | 0.51 | 0.53 | 0.70 | 0.79 |
| no name | 0.51 | 0.51 | 0.75 | 0.82 |

## 5. Reranker score gap as a confidence gate

Gap = logit(best chunk) − logit(best chunk of another story). Precision = share of fired questions whose top story is right.

| phrasing | top-1 story right | AUROC of the gap | gap ≥ 1: fires / precision | ≥ 2 | ≥ 3 | ≥ 4 |
|---|---|---|---|---|---|---|
| original | 0.84 | 0.935 | 85% / 92% | 75% / 100% | 64% / 100% | 56% / 100% |
| reworded | 0.51 | 0.728 | 59% / 64% | 33% / 70% | 21% / 77% | 13% / 88% |
| no name | 0.51 | 0.698 | 56% / 65% | 39% / 75% | 16% / 70% | 12% / 86% |

## 6. What the LLM gets to read (offline estimate, not a measured answer)

Share of questions whose prompt contains the gold paragraph, and the median prompt size in tokens.

| rule | original: in prompt / tokens | reworded: in prompt / tokens | no name: in prompt / tokens |
|---|---|---|---|
| today: top 4 chunks ± 1 (Task 1) | 95% / 1829 | 56% / 2092 | 52% / 2099 |
| top 2 chunks ± 1 (CPU) | 90% / 993 | 46% / 1070 | 36% / 1165 |
| story first: 4 chunks of the top story ± 1 | 84% / 1220 | 46% / 1070 | 43% / 945 |
| story first, whole story if ≤ 1,500 tokens | 84% / 1206 | 51% / 1194 | 49% / 1150 |
| story first, whole story if ≤ 2,500 tokens | 84% / 1220 | 51% / 1207 | 51% / 1200 |
| gated (gap ≥ 2): story first + whole ≤ 1,500, else today | 95% / 1311 | 56% / 1951 | 54% / 1749 |

## 7. False-premise questions

- 40 questions. Retrieval lands in the story the question names: top-1 35/40, in the top 5 39/40.
- Median top reranker score: false premise 0.721, original 0.985, reworded 0.168, no name 0.063.
- AUROC of the top score for telling an answerable question from a false-premise one (0.5 = no separation): original 0.825, reworded 0.283, no name 0.22.
- AUROC of the score gap: original 0.7, reworded 0.424, no name 0.395.
