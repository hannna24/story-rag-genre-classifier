# Task 3 · step 4 — chatbot on CPU, baseline (no latency optimizations yet)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 8 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 30.0 s, chatbot (index + embedder + reranker) 1.2 s; warm-up question 136.2 s; wall time 513 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 88% | 50% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 67% | 50% |
| Latency median / p95 (s) | 39.3 / 61.4 | 14.3 / 29.0 |

Same route as GPU: 4/8; identical answer text: 1/8 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 31.2 s, p95 38.4 s over 8 streamed cases; total latency median 39.3 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 8 | 39.3 | 61.4 | 61.4 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 8 | 247.0 | 73% | 27374 |
| rerank | 8 | 56.5 | 17% | 7856 |
| LLM router | 8 | 32.2 | 9% | 3768 |
| embed_query | 11 | 3.6 | 1% | 323 |
| everything else (SQLite, BM25, fusion, prompt building) | | 1.3 | 0% | |

- LLM router calls: prompt tokens median 869 (of which from cache 843), generated median 12; prefill 1147 ms, decode 3026 ms (medians)

- LLM answer calls: prompt tokens median 956 (of which from cache 208), generated median 63; prefill 17757 ms, decode 12001 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 6.85 | 5.35 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **8.00** | **6.38** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |
