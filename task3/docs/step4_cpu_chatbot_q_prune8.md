# Task 3 · quiet-laptop test — sentence pruning, best 8 sentences (21 detail cases)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 21 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 11.9 s, chatbot (index + embedder + reranker) 1.4 s; warm-up question 121.2 s; wall time 816 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 76% | 83% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 83% | 75% |
| Latency median / p95 (s) | 30.6 / 50.7 | 14.3 / 30.3 |

Same route as GPU: 12/21; identical answer text: 2/21 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 18.1 s, p95 25.9 s over 21 streamed cases; total latency median 30.6 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 21 | 30.6 | 50.7 | 54.6 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 23 | 485.0 | 72% | 18718 |
| LLM router | 23 | 95.9 | 14% | 4092 |
| rerank | 23 | 87.1 | 13% | 3056 |
| embed_query | 29 | 8.8 | 1% | 298 |
| everything else (SQLite, BM25, fusion, prompt building) | | 0.7 | 0% | |

- LLM router calls: prompt tokens median 870 (of which from cache 843), generated median 14; prefill 1062 ms, decode 3012 ms (medians)

- LLM answer calls: prompt tokens median 649 (of which from cache 208), generated median 40; prefill 10197 ms, decode 7808 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 4.84 | 2.63 |
| embed | 0.74 | 0.46 |
| rerank | 0.3 | 0.24 |
| app | 0.1 | 0.34 |
| **total** | **5.98** | **3.67** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_001 | hard_negative | detail | False | The passages state that the grandfather passed down "many tales" of the forest to Thorn, b |
| hand_002 | hard_negative | detail | None | In the year 2250, the crew of the Galaxy Explorer finds the rift in the Galactic Frontier  |
| hand_015 | regression | detail | False | In the story "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary |
| hand_020 | followup | detail | True | The passages provided do not contain the answer to why Thorn's grandfather did something s |
| hand_023 | followup | detail | True | In "Sands' Timeless Odyssey" (id 313009), the names mentioned are Jabir, Layla, and Malik. |
