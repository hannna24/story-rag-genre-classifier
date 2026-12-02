# Reranker test — results (analysis of the saved scores)

- Run: Tesla T4, 89 s this run; gte-reranker-modernbert-base: load 10.7 s, peak VRAM 0.7 GB
- Paired population: 45 items. Rule fixed before the run (docs/task1_reranker_test.md).

RERANKER TEST — 45 paired items, today's candidate pool

recall@5 of the gold passage:
| reranker | original | reworded | no name | hard pooled gain | p | orig. drop | verdict |
|---|---|---|---|---|---|---|---|
| bge-reranker-base (today) | 0.96 | 0.56 | 0.29 | - | - | - | - |
| gte-reranker-modernbert-base | 0.98 | 0.89 | 0.67 | +0.356 | 0.0000 | -0.022 | **ADOPT** |

Rule (fixed before the run): pooled hard gain >= +0.10 with p < 0.0500, original drop <= 0.02. Winner: **gte-reranker-modernbert-base**.

## Recall@1 / @3 / @5 with 95% intervals (today's pool)

| reranker | phrasing | recall@1 | recall@3 | recall@5 |
|---|---|---|---|---|
| bge-reranker-base (today) | original | 0.78 [0.64-0.88] | 0.93 [0.82-0.98] | 0.96 [0.85-0.99] |
| bge-reranker-base (today) | reworded | 0.24 [0.14-0.39] | 0.47 [0.33-0.61] | 0.56 [0.41-0.69] |
| bge-reranker-base (today) | no name | 0.09 [0.04-0.21] | 0.22 [0.12-0.36] | 0.29 [0.18-0.43] |
| gte-reranker-modernbert-base | original | 0.91 [0.79-0.96] | 0.96 [0.85-0.99] | 0.98 [0.88-1.00] |
| gte-reranker-modernbert-base | reworded | 0.76 [0.61-0.86] | 0.89 [0.77-0.95] | 0.89 [0.77-0.95] |
| gte-reranker-modernbert-base | no name | 0.42 [0.29-0.57] | 0.60 [0.46-0.73] | 0.67 [0.52-0.79] |

## Each candidate against today's reranker, recall@5 (exact McNemar; today only / candidate only)

| candidate | phrasing | today only | candidate only | p |
|---|---|---|---|---|
| gte-reranker-modernbert-base | original | 0 | 1 | 1.0000 |
| gte-reranker-modernbert-base | reworded | 0 | 15 | 0.0001 |
| gte-reranker-modernbert-base | no name | 0 | 17 | 0.0000 |

## Is the gold passage in the prompt? (share / median tokens)

| reranker, rule | original | reworded | no name |
|---|---|---|---|
| bge-reranker-base (today), top 4 ± 1 | 98% / 1691 | 69% / 2005 | 44% / 1885 |
| bge-reranker-base (today), top 2 ± 1 | 93% / 949 | 51% / 1071 | 36% / 1021 |
| gte-reranker-modernbert-base, top 4 ± 1 | 96% / 1630 | 93% / 1874 | 76% / 1973 |
| gte-reranker-modernbert-base, top 2 ± 1 | 96% / 885 | 84% / 871 | 71% / 980 |

## The score-gap gate (gap >= 2 in logits): fires / precision of the top story

| reranker | original | reworded | no name |
|---|---|---|---|
| bge-reranker-base (today) | 82% / 100% | 42% / 100% | 33% / 67% |
| gte-reranker-modernbert-base | 9% / 100% | 0% / - | 0% / - |

## Cost on the T4 (reranker only)

| reranker | ms per passage | per 54-passage pool | peak VRAM GB |
|---|---|---|---|
| gte-reranker-modernbert-base | 7.69 | 415 | 0.7 |
