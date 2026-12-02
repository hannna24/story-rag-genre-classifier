# Task 3 · n-gram speculative decoding, first test on a busy laptop — without guessing (21 detail cases)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 21 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 38.5 s, chatbot (index + embedder + reranker) 1.3 s; warm-up question 207.9 s; wall time 1254 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 86% | 83% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 83% | 75% |
| Latency median / p95 (s) | 41.9 / 73.9 | 14.3 / 30.3 |

Same route as GPU: 12/21; identical answer text: 2/21 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 33.1 s, p95 43.0 s over 21 streamed cases; total latency median 41.9 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 21 | 41.9 | 73.9 | 80.3 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 23 | 753.7 | 75% | 29915 |
| rerank | 23 | 131.0 | 13% | 3903 |
| LLM router | 23 | 102.9 | 10% | 4513 |
| embed_query | 29 | 10.6 | 1% | 370 |
| everything else (SQLite, BM25, fusion, prompt building) | | 3.3 | 0% | |

- LLM router calls: prompt tokens median 870 (of which from cache 843), generated median 14; prefill 1132 ms, decode 3491 ms (medians)

- LLM answer calls: prompt tokens median 1029 (of which from cache 208), generated median 44; prefill 21324 ms, decode 10423 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 4.77 | 2.62 |
| embed | 0.74 | 0.46 |
| rerank | 0.28 | 0.24 |
| app | 0.09 | 0.33 |
| **total** | **5.88** | **3.65** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |
| hand_023 | followup | detail | True | In "The Labyrinth of Thoughts," the characters are Ezekiel and Lily. In "Sands' Timeless O |
| gen_open_l0099 | detail_open | detail | True | In "The Chronicles of the Golden Phoenix" (id 241613), the group overcame dangerous enviro |
