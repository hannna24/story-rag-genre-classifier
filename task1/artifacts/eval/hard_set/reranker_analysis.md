# Reranker test — results (analysis of the saved scores)

- Run: Tesla T4, 1220 s this run; Qwen3-Reranker-0.6B: load 18.0 s, peak VRAM 1.68 GB; bge-reranker-v2-m3: load 15.2 s, peak VRAM 2.79 GB; gte-reranker-modernbert-base: load 3.2 s, peak VRAM 0.7 GB
- Paired population: 61 items. Rule fixed before the run (docs/task1_reranker_test.md).

RERANKER TEST — 61 paired items, today's candidate pool

recall@5 of the gold passage:
| reranker | original | reworded | no name | hard pooled gain | p | orig. drop | verdict |
|---|---|---|---|---|---|---|---|
| bge-reranker-base (today) | 0.98 | 0.57 | 0.36 | - | - | - | - |
| bge-reranker-v2-m3 | 0.98 | 0.75 | 0.57 | +0.197 | 0.0000 | +0.000 | **ADOPT** |
| gte-reranker-modernbert-base | 0.98 | 0.77 | 0.74 | +0.287 | 0.0000 | +0.000 | **ADOPT** |
| Qwen3-Reranker-0.6B | 0.95 | 0.77 | 0.70 | +0.270 | 0.0000 | +0.033 | reject |

Rule (fixed before the run): pooled hard gain >= +0.10 with p < 0.0167, original drop <= 0.02. Winner: **gte-reranker-modernbert-base**.

## Recall@1 / @3 / @5 with 95% intervals (today's pool)

| reranker | phrasing | recall@1 | recall@3 | recall@5 |
|---|---|---|---|---|
| bge-reranker-base (today) | original | 0.72 [0.60-0.82] | 0.92 [0.82-0.96] | 0.98 [0.91-1.00] |
| bge-reranker-base (today) | reworded | 0.26 [0.17-0.38] | 0.46 [0.34-0.58] | 0.57 [0.45-0.69] |
| bge-reranker-base (today) | no name | 0.15 [0.08-0.26] | 0.28 [0.18-0.40] | 0.36 [0.25-0.49] |
| bge-reranker-v2-m3 | original | 0.97 [0.89-0.99] | 0.98 [0.91-1.00] | 0.98 [0.91-1.00] |
| bge-reranker-v2-m3 | reworded | 0.59 [0.47-0.70] | 0.74 [0.62-0.83] | 0.75 [0.63-0.84] |
| bge-reranker-v2-m3 | no name | 0.34 [0.24-0.47] | 0.51 [0.39-0.63] | 0.57 [0.45-0.69] |
| gte-reranker-modernbert-base | original | 0.92 [0.82-0.96] | 0.95 [0.86-0.98] | 0.98 [0.91-1.00] |
| gte-reranker-modernbert-base | reworded | 0.67 [0.55-0.78] | 0.74 [0.62-0.83] | 0.77 [0.65-0.86] |
| gte-reranker-modernbert-base | no name | 0.54 [0.42-0.66] | 0.69 [0.56-0.79] | 0.74 [0.62-0.83] |
| Qwen3-Reranker-0.6B | original | 0.80 [0.69-0.88] | 0.92 [0.82-0.96] | 0.95 [0.86-0.98] |
| Qwen3-Reranker-0.6B | reworded | 0.59 [0.47-0.70] | 0.72 [0.60-0.82] | 0.77 [0.65-0.86] |
| Qwen3-Reranker-0.6B | no name | 0.51 [0.39-0.63] | 0.67 [0.55-0.78] | 0.70 [0.58-0.80] |

## Each candidate against today's reranker, recall@5 (exact McNemar; today only / candidate only)

| candidate | phrasing | today only | candidate only | p |
|---|---|---|---|---|
| bge-reranker-v2-m3 | original | 0 | 0 | 1.0000 |
| bge-reranker-v2-m3 | reworded | 1 | 12 | 0.0034 |
| bge-reranker-v2-m3 | no name | 0 | 13 | 0.0002 |
| gte-reranker-modernbert-base | original | 0 | 0 | 1.0000 |
| gte-reranker-modernbert-base | reworded | 1 | 13 | 0.0018 |
| gte-reranker-modernbert-base | no name | 0 | 23 | 0.0000 |
| Qwen3-Reranker-0.6B | original | 2 | 0 | 0.5000 |
| Qwen3-Reranker-0.6B | reworded | 1 | 13 | 0.0018 |
| Qwen3-Reranker-0.6B | no name | 0 | 21 | 0.0000 |

## Is the gold passage in the prompt? (share / median tokens)

| reranker, rule | original | reworded | no name |
|---|---|---|---|
| bge-reranker-base (today), top 4 ± 1 | 95% / 1829 | 56% / 2092 | 52% / 2099 |
| bge-reranker-base (today), top 2 ± 1 | 90% / 993 | 46% / 1070 | 36% / 1165 |
| bge-reranker-v2-m3, top 4 ± 1 | 98% / 1780 | 82% / 1964 | 72% / 2020 |
| bge-reranker-v2-m3, top 2 ± 1 | 98% / 954 | 77% / 1042 | 61% / 1083 |
| gte-reranker-modernbert-base, top 4 ± 1 | 98% / 1727 | 82% / 2015 | 87% / 1997 |
| gte-reranker-modernbert-base, top 2 ± 1 | 97% / 902 | 77% / 1077 | 69% / 1078 |
| Qwen3-Reranker-0.6B, top 4 ± 1 | 97% / 1910 | 80% / 2040 | 77% / 2098 |
| Qwen3-Reranker-0.6B, top 2 ± 1 | 90% / 1052 | 72% / 1082 | 74% / 1132 |

## Exploratory: today's pool plus the story-level run's chunks (higher ceiling)

| reranker | phrasing | gold in candidates | recall@5 |
|---|---|---|---|
| bge-reranker-base (today) | original | 1.00 | 0.97 |
| bge-reranker-base (today) | reworded | 0.87 | 0.57 |
| bge-reranker-base (today) | no name | 0.93 | 0.36 |
| bge-reranker-v2-m3 | original | 1.00 | 1.00 |
| bge-reranker-v2-m3 | reworded | 0.87 | 0.77 |
| bge-reranker-v2-m3 | no name | 0.93 | 0.62 |
| gte-reranker-modernbert-base | original | 1.00 | 1.00 |
| gte-reranker-modernbert-base | reworded | 0.87 | 0.79 |
| gte-reranker-modernbert-base | no name | 0.93 | 0.85 |
| Qwen3-Reranker-0.6B | original | 1.00 | 0.95 |
| Qwen3-Reranker-0.6B | reworded | 0.87 | 0.79 |
| Qwen3-Reranker-0.6B | no name | 0.93 | 0.79 |

## False-premise questions: can the top score tell them from answerable ones? (AUROC, 0.5 = no)

| reranker | median top score, false premise | vs original | vs reworded | vs no name |
|---|---|---|---|---|
| bge-reranker-base (today) | 0.721 | 0.825 | 0.283 | 0.22 |
| bge-reranker-v2-m3 | 0.831 | 0.89 | 0.465 | 0.265 |
| gte-reranker-modernbert-base | 0.888 | 0.927 | 0.43 | 0.333 |
| Qwen3-Reranker-0.6B | 0.774 | 0.851 | 0.576 | 0.541 |

## The score-gap gate (gap >= 2 in logits): fires / precision of the top story

| reranker | original | reworded | no name |
|---|---|---|---|
| bge-reranker-base (today) | 75% / 100% | 33% / 70% | 39% / 75% |
| bge-reranker-v2-m3 | 82% / 100% | 49% / 93% | 48% / 100% |
| gte-reranker-modernbert-base | 8% / 100% | 0% / - | 0% / - |
| Qwen3-Reranker-0.6B | 67% / 100% | 56% / 94% | 54% / 97% |

## Cost on the T4 (reranker only)

| reranker | ms per passage | per 54-passage pool | peak VRAM GB |
|---|---|---|---|
| bge-reranker-v2-m3 | 13.0 | 702 | 2.79 |
| gte-reranker-modernbert-base | 8.18 | 442 | 0.7 |
| Qwen3-Reranker-0.6B | 36.88 | 1992 | 1.68 |
