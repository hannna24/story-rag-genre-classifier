# Task 3 · quiet-laptop re-test — n-gram guessing ahead, n 4 / m 8 (21 detail cases)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 21 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 13.9 s, chatbot (index + embedder + reranker) 1.1 s; warm-up question 127.6 s; wall time 1218 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 86% | 83% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 83% | 75% |
| Latency median / p95 (s) | 43.4 / 103.5 | 14.3 / 30.3 |

Same route as GPU: 12/21; identical answer text: 2/21 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 33.6 s, p95 47.3 s over 21 streamed cases; total latency median 43.4 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 21 | 43.4 | 103.5 | 112.1 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 23 | 788.3 | 74% | 33759 |
| rerank | 23 | 143.8 | 13% | 3796 |
| LLM router | 23 | 124.7 | 12% | 5423 |
| embed_query | 29 | 11.4 | 1% | 395 |
| everything else (SQLite, BM25, fusion, prompt building) | | 2.9 | 0% | |

- LLM router calls: prompt tokens median 870 (of which from cache 843), generated median 14; prefill 1246 ms, decode 4132 ms (medians)

- LLM answer calls: prompt tokens median 1029 (of which from cache 208), generated median 44; prefill 23156 ms, decode 9789 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 4.95 | 2.73 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **6.10** | **3.76** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |
| hand_023 | followup | detail | True | In "The Labyrinth of Thoughts," the characters are Ezekiel and Lily. In "Sands' Timeless O |
| gen_open_l0099 | detail_open | detail | True | In "The Chronicles of the Golden Phoenix" (id 241613), the group overcame dangerous enviro |
