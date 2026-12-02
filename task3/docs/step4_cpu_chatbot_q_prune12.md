# Task 3 · quiet-laptop test — sentence pruning, best 12 sentences (21 detail cases)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 21 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 4.7 s, chatbot (index + embedder + reranker) 0.8 s; warm-up question 128.5 s; wall time 998 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 81% | 83% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 83% | 75% |
| Latency median / p95 (s) | 40.8 / 65.5 | 14.3 / 30.3 |

Same route as GPU: 12/21; identical answer text: 1/21 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 24.5 s, p95 40.8 s over 21 streamed cases; total latency median 40.8 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 21 | 40.8 | 65.5 | 78.4 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 23 | 612.0 | 71% | 26022 |
| rerank | 23 | 123.1 | 14% | 4156 |
| LLM router | 23 | 111.1 | 13% | 4642 |
| embed_query | 29 | 10.6 | 1% | 357 |
| everything else (SQLite, BM25, fusion, prompt building) | | 3.1 | 0% | |

- LLM router calls: prompt tokens median 870 (of which from cache 843), generated median 14; prefill 1122 ms, decode 3608 ms (medians)

- LLM answer calls: prompt tokens median 748 (of which from cache 208), generated median 44; prefill 14215 ms, decode 10938 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 4.84 | 2.63 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.34 |
| **total** | **5.99** | **3.67** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_001 | hard_negative | detail | False | The passages state that the grandfather passed down "many tales" of the forest to Thorn, b |
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader kn |
| hand_023 | followup | detail | True | In "Sands' Timeless Odyssey" (id 313009), the names mentioned are Jabir, Layla, and Malik. |
| gen_open_l0099 | detail_open | detail | True | In "The Chronicles of the Golden Phoenix" (id 241613), the group overcame dangerous enviro |
