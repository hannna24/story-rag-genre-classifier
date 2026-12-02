# End-to-end answer check: bge-reranker-base vs gte-reranker-modernbert-base

## Verdict: REVERT to bge-reranker-base (a condition failed)

| Rule (fixed before the run) | Needed | Measured | Met |
|---|---|---|---|
| Claim: correct answers, reworded + no-name questions (n = 212) | rise ≥ 10 points, exact McNemar p < 0.05 | +26.4 points (50% → 77%), p < 0.0001 | yes |
| Safeguard: original questions (n = 106) | fall ≤ 5 points | +1.9 points (92% → 94%) | yes |
| Safeguard: regression cases (n = 40) | gte passes ≥ bge − 1 | bge 38, gte 36 | **NO** |

### Integrity (the verdict only counts if all hold)

| Check | Needed | Measured | OK |
|---|---|---|---|
| Questions answered, no error | ≥ 95% | bge 358, gte 358 of 358 (errors: bge 0, gte 0) | yes |
| Every answer graded | all | bge 358, gte 358 | yes |
| Second judge agrees (correct vs not) | ≥ 85% | 96% on 157 items, kappa 0.918 | yes |
| Reranked top 5 equals the earlier retrieval experiment | ≥ 95% | bge-reranker-base: 356/358 (top-1 358/358), gte-reranker-modernbert-base: 355/358 (top-1 358/358) | yes |

Reranker precision on the GPU: {'bge-reranker-base': 'fp16', 'gte-reranker-modernbert-base': 'fp16'}. Hardware: {'platform': 'Linux-6.18.55+-x86_64-with-glibc2.39', 'python': '3.13.16', 'torch': '2.11.0+cu130', 'gpu': 'Tesla T4', 'peak_vram_gb': 11.44, 'transformers': '5.24.1', 'sentence_transformers': '6.3.0'}.

## 1. Answers judged correct

Strict = the judge's label `correct`. The gold-in-prompt columns say how often the paragraph that holds the answer reached the model at all.

| Questions | n | Correct, bge | Correct, gte | Change | bge only / gte only | McNemar p | Right passage in prompt, bge → gte | In top 5, bge → gte |
|---|---|---|---|---|---|---|---|---|
| original | 106 | 92% (86–96) | 94% (88–97) | +1.9 | 1 / 3 | 0.625 | 96% → 96% | 97% → 98% |
| reworded | 106 | 58% (48–66) | 80% (72–87) | +22.6 | 3 / 27 | < 0.0001 | 58% → 86% | 57% → 82% |
| no name | 106 | 43% (34–53) | 74% (64–81) | +30.2 | 3 / 35 | < 0.0001 | 45% → 78% | 33% → 71% |
| reworded + no name | 212 | 50% (44–57) | 77% (71–82) | +26.4 | 6 / 62 | < 0.0001 | 51% → 82% | 45% → 76% |

Lenient (correct or partly correct):

| Questions | bge | gte | Change | McNemar p |
|---|---|---|---|---|
| original | 96% (91–98) | 98% (93–100) | +1.9 | 0.5 |
| reworded | 60% (51–69) | 84% (76–90) | +23.6 | < 0.0001 |
| no name | 45% (36–55) | 75% (66–83) | +30.2 | < 0.0001 |
| reworded + no name | 53% (46–59) | 80% (74–85) | +26.9 | < 0.0001 |

### The 61 pairs the reranker was chosen on vs the 45 held-out pairs (reworded + no name)

| Split | n | Correct, bge | Correct, gte | Change | Right passage in prompt, bge → gte |
|---|---|---|---|---|---|
| selection | 122 | 48% (40–57) | 75% (67–82) | +27.0 | 49% → 81% |
| held-out | 90 | 53% (43–63) | 79% (69–86) | +25.6 | 54% → 83% |

## 2. What the answers are, by label

| System | Questions | n | correct | partly | wrong | not found | states unsupported facts |
|---|---|---|---|---|---|---|---|
| bge-reranker-base | original | 106 | 92% | 4% | 1% | 3% | 9% |
| bge-reranker-base | reworded | 106 | 58% | 3% | 8% | 31% | 16% |
| bge-reranker-base | no name | 106 | 43% | 2% | 7% | 48% | 13% |
| gte-reranker-modernbert-base | original | 106 | 94% | 4% | 1% | 1% | 12% |
| gte-reranker-modernbert-base | reworded | 106 | 80% | 4% | 7% | 9% | 20% |
| gte-reranker-modernbert-base | no name | 106 | 74% | 2% | 8% | 16% | 11% |

## 3. The reader: what the answer model does with and without the right passage

Original + reworded + no-name answers. If the reader behaves the same for both systems, the gain is entirely the ranking.

| Passage in prompt? | System | n | correct | partly | wrong | not found | unsupported facts |
|---|---|---|---|---|---|---|---|
| gold in prompt | bge-reranker-base | 211 | 95% | 2% | 0% | 2% | 10% |
| gold in prompt | gte-reranker-modernbert-base | 276 | 92% | 3% | 1% | 4% | 11% |
| gold in prompt | both | 487 | 93% | 3% | 1% | 3% | 11% |
| gold missing | bge-reranker-base | 107 | 5% | 4% | 15% | 77% | 18% |
| gold missing | gte-reranker-modernbert-base | 42 | 19% | 2% | 36% | 43% | 36% |
| gold missing | both | 149 | 9% | 3% | 21% | 67% | 23% |

## 4. False-premise questions (n = 40; informational, not part of the rule)

`corrects` = says the assumption is wrong; `not_found` = says it cannot find it; `accepts` = goes along with the false assumption.

| System | corrects | not found | accepts |
|---|---|---|---|
| bge-reranker-base | 8 | 31 | 1 |
| gte-reranker-modernbert-base | 6 | 33 | 1 |

## 5. Regression suite (40 chatbot cases from the Task 2 QA check, router in the loop)

Cases passed: bge 38, gte 36. Routed as expected: bge 40, gte 40. Identical answer text in 32 of 40.

Cases whose pass/fail changed:

- **gen_oos_5** (out_of_scope): bge pass, gte FAIL. 'Who wrote these stories?'
  - bge: I can't find that in these stories.
  - gte: Based on the provided passages, the stories were written by **Jack and O'Neal** (in "Nightfall Whispers"), **Thomas** (in "The Shadows of Darkness"), and **Mr. Johnson** (in "Tales from the Neighborhood").

*   In "Nightfall Whispers," the investigators Jack and O'Neal are the ones who piece togethe
- **hand_023** (followup): bge pass, gte FAIL. 'What are their names?'
  - bge: The Winstons' children are named Emily and Daniel.
  - gte: Based on the passages provided, the names of the characters mentioned are:

*   **Story (The Enchanted Forest of Eldoria, 768600) "The Enchanted Forest of Eldoria" (id 768600):** The three young men chosen to be heroes are named **Aiden**, **Ethan**, and **Liam**.
*   **Story (The Second Innocence, 

## 6. Speed and memory (this hardware; first two questions left out)

| System | questions | rerank ms (median) | search + rerank ms | LLM ms | whole answer ms, median / p95 |
|---|---|---|---|---|---|
| bge-reranker-base | 356 | 220 | 278 | 8884 | 9204 / 16675 |
| gte-reranker-modernbert-base | 356 | 425 | 483 | 9438 | 9894 / 20338 |

Peak VRAM of the whole process (LLM + embedder + both rerankers): 11.44 GB.
