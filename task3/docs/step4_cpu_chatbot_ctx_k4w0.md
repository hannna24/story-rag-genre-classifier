# Task 3 · step 5c — answer-context test: 4 passages, no neighbours (21 detail cases)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 96%, at end: AC 99%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 4 chunks, window ± 0; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 21 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 27.9 s, chatbot (index + embedder + reranker) 1.4 s; warm-up question 120.3 s; wall time 1009 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 81% | 83% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 83% | 75% |
| Latency median / p95 (s) | 37.9 / 68.8 | 14.3 / 30.3 |

Same route as GPU: 12/21; identical answer text: 1/21 (not expected to be identical: different weights precision and kernels).

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 21 | 37.9 | 68.8 | 70.2 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 23 | 645.4 | 76% | 27870 |
| rerank | 23 | 102.8 | 12% | 3077 |
| LLM router | 23 | 93.9 | 11% | 4038 |
| embed_query | 29 | 9.4 | 1% | 353 |
| everything else (SQLite, BM25, fusion, prompt building) | | 2.6 | 0% | |

- LLM router calls: prompt tokens median 870 (of which from cache 843), generated median 14; prefill 1006 ms, decode 2687 ms (medians)

- LLM answer calls: prompt tokens median 1055 (of which from cache 208), generated median 66; prefill 17728 ms, decode 12345 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 7.98 | 8.79 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **9.13** | **9.82** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_001 | hard_negative | detail | False | The passages state that the grandfather passed down "many tales" of the forest to Thorn, b |
| hand_002 | hard_negative | detail | None | In the year 2250, the crew of the Galaxy Explorer finds the rift while traversing the far  |
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |
| hand_023 | followup | detail | True | The names mentioned in the passages are Ezekiel and Lily from "The Labyrinth of Thoughts"  |
