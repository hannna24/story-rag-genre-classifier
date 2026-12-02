# Task 3 · step 4 — chatbot on CPU, baseline (no latency optimizations yet)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 8 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 24.1 s, chatbot (index + embedder + reranker) 2.3 s; warm-up question 126.5 s; wall time 528 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 88% | 50% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 67% | 50% |
| Latency median / p95 (s) | 45.5 / 67.7 | 14.3 / 29.0 |

Same route as GPU: 4/8; identical answer text: 1/8 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 29.0 s, p95 45.9 s over 8 streamed cases; total latency median 45.5 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 8 | 45.5 | 67.7 | 67.7 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 8 | 277.4 | 75% | 36048 |
| rerank | 8 | 51.3 | 14% | 5496 |
| LLM router | 8 | 36.3 | 10% | 4552 |
| embed_query | 11 | 4.4 | 1% | 360 |
| everything else (SQLite, BM25, fusion, prompt building) | | 0.8 | 0% | |

- LLM router calls: prompt tokens median 869 (of which from cache 843), generated median 12; prefill 1209 ms, decode 3006 ms (medians)

- LLM answer calls: prompt tokens median 956 (of which from cache 208), generated median 63; prefill 16317 ms, decode 15043 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 4.97 | 2.75 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **6.12** | **3.78** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |
