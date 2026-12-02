# Story expansion and the adaptive search with the gte reranker — results

318 questions = 106 original + 106 reworded + 106 no-name phrasings of the same paragraphs (the paired items of the harder set). recall@5 = the right PASSAGE is among the first 5 chunks the reranker puts first. Design and rule: docs/task1_story_expansion.md.

## Integrity (all must hold, otherwise the run is void)

- every question scored: **yes** (318 of 318)
- the control reproduces the earlier gte run (re-scored pool, same top 5 for at least 95%): **OK** — 100% of 318 questions
- the adaptive search reproduces its earlier report (right story first / in the first five, within 1 point): **OK** — original 84% / 96% (earlier 84% / 96%), reworded 55% / 83% (earlier 55% / 83%), no name 53% / 76% (earlier 53% / 76%)
- **integrity: OK**

## Verdict by the rule fixed before the run

An arm beats T only if: recall@5 on the reworded + no-name questions is at least 5 points higher, exact McNemar p < 0.025, the original questions lose at most 2 points, and the gain is positive in both the selection and the held-out pairs.

- **E3: + best 3 stories** (primary) — **YES, it beats T**: reworded + no name, recall@5 76% → 82% (+5.7 points, p = 0.0118, arm only 16 / T only 4); original 98% → 99% (+0.9 points); gain in selection +7.4, held-out +3.3. Conditions: gain ok, p ok, original ok, both splits ok.
- **A5: + adaptive search's best 5 stories** (primary) — **NO**: reworded + no name, recall@5 76% → 80% (+3.3 points, p = 0.1185, arm only 11 / T only 4); original 98% → 99% (+0.9 points); gain in selection +4.9, held-out +1.1. Conditions: gain NO, p NO, original ok, both splits ok.
- A5 against E3 directly (the same four conditions, E3 as the base): **A5 does not beat E3** — reworded + no name 82% → 80% (-2.4 points, p = 0.125, A5 only 1 / E3 only 6).

**What the rule says goes forward: E3, story expansion**


## recall@5 (the decision measure)

| Arm | original | reworded | no name | reworded + no name |
|---|---|---|---|---|
| T: today (pool → gte) | 98% | 82% | 71% | 76% |
| E1: + all chunks of gte's best 1 story | 98% | 84% | 77% | 81% |
| E2: + best 2 stories | 98% | 84% | 77% | 81% |
| **E3: + best 3 stories** (primary) | 99% | 85% | 79% | 82% |
| E5: + best 5 stories | 99% | 87% | 77% | 82% |
| A3: + adaptive search's best 3 stories | 99% | 84% | 74% | 79% |
| **A5: + adaptive search's best 5 stories** (primary) | 99% | 86% | 74% | 80% |
| A10: + adaptive search's best 10 stories | 99% | 86% | 77% | 82% |
| E3 + A5 together | 99% | 86% | 79% | 83% |

## recall@1 / recall@3

| Arm | original | reworded | no name | reworded + no name |
|---|---|---|---|---|
| T: today (pool → gte) | 92% / 95% | 71% / 80% | 49% / 65% | 60% / 73% |
| E1: + all chunks of gte's best 1 story | 92% / 95% | 70% / 83% | 50% / 71% | 60% / 77% |
| E2: + best 2 stories | 92% / 95% | 70% / 83% | 50% / 68% | 60% / 75% |
| **E3: + best 3 stories** (primary) | 92% / 96% | 71% / 85% | 51% / 70% | 61% / 77% |
| E5: + best 5 stories | 92% / 96% | 72% / 86% | 51% / 71% | 61% / 78% |
| A3: + adaptive search's best 3 stories | 92% / 96% | 71% / 84% | 50% / 67% | 60% / 75% |
| **A5: + adaptive search's best 5 stories** (primary) | 92% / 96% | 72% / 86% | 50% / 67% | 61% / 76% |
| A10: + adaptive search's best 10 stories | 92% / 96% | 72% / 85% | 51% / 70% | 61% / 77% |
| E3 + A5 together | 92% / 96% | 72% / 85% | 51% / 71% | 61% / 78% |

## The right passage is among the candidates (coverage) — the ceiling of recall@5

| Arm | original | reworded | no name | reworded + no name |
|---|---|---|---|---|
| T: today (pool → gte) | 98% | 85% | 75% | 80% |
| E1: + all chunks of gte's best 1 story | 98% | 91% | 91% | 91% |
| E2: + best 2 stories | 98% | 91% | 92% | 91% |
| **E3: + best 3 stories** (primary) | 99% | 93% | 94% | 94% |
| E5: + best 5 stories | 99% | 95% | 96% | 96% |
| A3: + adaptive search's best 3 stories | 99% | 92% | 85% | 88% |
| **A5: + adaptive search's best 5 stories** (primary) | 99% | 93% | 85% | 89% |
| A10: + adaptive search's best 10 stories | 99% | 93% | 92% | 92% |
| E3 + A5 together | 99% | 94% | 94% | 94% |

## The right story first / among the first five stories of the ranking

| Arm | original | reworded | no name | reworded + no name |
|---|---|---|---|---|
| T: today (pool → gte) | 97% / 99% | 85% / 94% | 84% / 96% | 84% / 95% |
| E1: + all chunks of gte's best 1 story | 97% / 99% | 85% / 94% | 84% / 96% | 84% / 95% |
| E2: + best 2 stories | 97% / 99% | 85% / 94% | 86% / 96% | 85% / 95% |
| **E3: + best 3 stories** (primary) | 98% / 99% | 86% / 94% | 87% / 96% | 86% / 95% |
| E5: + best 5 stories | 98% / 99% | 87% / 94% | 87% / 96% | 87% / 95% |
| A3: + adaptive search's best 3 stories | 98% / 99% | 86% / 94% | 85% / 96% | 85% / 95% |
| **A5: + adaptive search's best 5 stories** (primary) | 98% / 99% | 87% / 94% | 85% / 95% | 86% / 95% |
| A10: + adaptive search's best 10 stories | 98% / 99% | 87% / 94% | 86% / 96% | 86% / 95% |
| E3 + A5 together | 98% / 99% | 87% / 94% | 87% / 95% | 87% / 95% |

## What the LLM would read: the right passage in the prompt (top 4 chunks ± 1 neighbour, the GPU rule) / median tokens

| Arm | original | reworded | no name | reworded + no name |
|---|---|---|---|---|
| T: today (pool → gte) | 97% / 1704 | 87% / 1916 | 82% / 1996 | 84% / 1945 |
| E1: + all chunks of gte's best 1 story | 97% / 1690 | 86% / 1878 | 81% / 1812 | 83% / 1852 |
| E2: + best 2 stories | 97% / 1684 | 86% / 1868 | 81% / 1796 | 83% / 1817 |
| **E3: + best 3 stories** (primary) | 98% / 1684 | 88% / 1875 | 81% / 1812 | 84% / 1828 |
| E5: + best 5 stories | 98% / 1684 | 90% / 1884 | 80% / 1817 | 85% / 1844 |
| A3: + adaptive search's best 3 stories | 98% / 1690 | 90% / 1884 | 81% / 1828 | 85% / 1872 |
| **A5: + adaptive search's best 5 stories** (primary) | 98% / 1684 | 90% / 1895 | 80% / 1828 | 85% / 1878 |
| A10: + adaptive search's best 10 stories | 98% / 1684 | 90% / 1916 | 81% / 1865 | 85% / 1895 |
| E3 + A5 together | 98% / 1684 | 89% / 1884 | 80% / 1819 | 84% / 1865 |

## The same with the CPU rule (top 2 chunks ± 1)

| Arm | original | reworded | no name | reworded + no name |
|---|---|---|---|---|
| T: today (pool → gte) | 96% / 892 | 80% / 928 | 70% / 1005 | 75% / 976 |
| E1: + all chunks of gte's best 1 story | 96% / 888 | 80% / 904 | 71% / 897 | 75% / 900 |
| E2: + best 2 stories | 96% / 888 | 80% / 908 | 73% / 917 | 76% / 912 |
| **E3: + best 3 stories** (primary) | 97% / 888 | 82% / 911 | 74% / 924 | 78% / 912 |
| E5: + best 5 stories | 97% / 888 | 84% / 914 | 75% / 930 | 79% / 918 |
| A3: + adaptive search's best 3 stories | 97% / 888 | 82% / 914 | 72% / 976 | 77% / 932 |
| **A5: + adaptive search's best 5 stories** (primary) | 97% / 888 | 83% / 912 | 72% / 976 | 77% / 930 |
| A10: + adaptive search's best 10 stories | 97% / 888 | 83% / 912 | 74% / 966 | 78% / 922 |
| E3 + A5 together | 97% / 888 | 83% / 912 | 75% / 930 | 79% / 915 |

## Chunks scored per question: extra beyond today's pool (median)

| Arm | original | reworded | no name | reworded + no name |
|---|---|---|---|---|
| T: today (pool → gte) | +0 | +0 | +0 | +0 |
| E1: + all chunks of gte's best 1 story | +1 | +3 | +4 | +4 |
| E2: + best 2 stories | +7 | +8 | +10 | +10 |
| **E3: + best 3 stories** (primary) | +14 | +16 | +16 | +16 |
| E5: + best 5 stories | +25 | +27 | +26 | +27 |
| A3: + adaptive search's best 3 stories | +13 | +15 | +15 | +15 |
| **A5: + adaptive search's best 5 stories** (primary) | +24 | +28 | +28 | +28 |
| A10: + adaptive search's best 10 stories | +58 | +63 | +60 | +62 |
| E3 + A5 together | +31 | +35 | +34 | +35 |

## Paired comparisons, recall@5 (exact McNemar; X only / base only)

| Comparison | questions | base → X | X only / base only | p |
|---|---|---|---|---|
| E3 vs T (reworded + no name) | 212 | 76% → 82% (+5.7) | 16 / 4 | 0.0118 |
| E3 vs T (original) | 106 | 98% → 99% (+0.9) | 1 / 0 | 1 |
| A5 vs T (reworded + no name) | 212 | 76% → 80% (+3.3) | 11 / 4 | 0.1185 |
| A5 vs T (original) | 106 | 98% → 99% (+0.9) | 1 / 0 | 1 |
| E3+A5 vs T (reworded + no name) | 212 | 76% → 83% (+6.1) | 17 / 4 | 0.0072 |
| E3+A5 vs T (original) | 106 | 98% → 99% (+0.9) | 1 / 0 | 1 |
| A5 vs E3 (reworded + no name) | 212 | 82% → 80% (-2.4) | 1 / 6 | 0.125 |
| A5 vs E3 (original) | 106 | 99% → 99% (+0.0) | 0 / 0 | 1 |
| E1 vs T (reworded + no name) | 212 | 76% → 81% (+4.2) | 11 / 2 | 0.0225 |
| E1 vs T (original) | 106 | 98% → 98% (+0.0) | 0 / 0 | 1 |
| E2 vs T (reworded + no name) | 212 | 76% → 81% (+4.2) | 11 / 2 | 0.0225 |
| E2 vs T (original) | 106 | 98% → 98% (+0.0) | 0 / 0 | 1 |
| E5 vs T (reworded + no name) | 212 | 76% → 82% (+5.7) | 16 / 4 | 0.0118 |
| E5 vs T (original) | 106 | 98% → 99% (+0.9) | 1 / 0 | 1 |
| A3 vs T (reworded + no name) | 212 | 76% → 79% (+2.4) | 9 / 4 | 0.2668 |
| A3 vs T (original) | 106 | 98% → 99% (+0.9) | 1 / 0 | 1 |
| A10 vs T (reworded + no name) | 212 | 76% → 82% (+5.2) | 15 / 4 | 0.0192 |
| A10 vs T (original) | 106 | 98% → 99% (+0.9) | 1 / 0 | 1 |

## The 61 selection pairs (where gte was chosen) and the 45 held-out pairs: recall@5 on reworded + no name

| Arm | selection | held-out |
|---|---|---|
| T: today (pool → gte) | 75% | 78% |
| E1: + all chunks of gte's best 1 story | 81% | 80% |
| E2: + best 2 stories | 81% | 80% |
| **E3: + best 3 stories** (primary) | 83% | 81% |
| E5: + best 5 stories | 83% | 81% |
| A3: + adaptive search's best 3 stories | 79% | 79% |
| **A5: + adaptive search's best 5 stories** (primary) | 80% | 79% |
| A10: + adaptive search's best 10 stories | 83% | 80% |
| E3 + A5 together | 84% | 81% |

## Cost (this machine; not part of the rule)

- gte on today's pool (median 55 chunks): 404 ms per question; on the extra chunks of the largest setting scored here (E5 ∪ A10): 529 ms.
- extra chunks per arm: see the table above. On the CPU deployment every passage costs about 0.3–0.4 s (bge Q8_0 in llama.cpp; gte is not measured there), so E3's median +16 would add roughly 5–6 s.
- the adaptive search trusted BM25 (dense weight < 1) for: original 61%, reworded 13%, no name 14% of the questions.
