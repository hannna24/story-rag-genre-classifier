# Task 3 · step 4 — chatbot on CPU, baseline (no latency optimizations yet)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 8 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 38.3 s, chatbot (index + embedder + reranker) 1.4 s; warm-up question 123.6 s; wall time 467 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 88% | 50% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 67% | 50% |
| Latency median / p95 (s) | 34.5 / 52.2 | 14.3 / 29.0 |

Same route as GPU: 4/8; identical answer text: 1/8 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 26.6 s, p95 34.4 s over 8 streamed cases; total latency median 34.5 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 8 | 34.5 | 52.2 | 52.2 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 8 | 221.9 | 74% | 25193 |
| rerank | 8 | 45.3 | 15% | 6826 |
| LLM router | 8 | 28.5 | 10% | 3165 |
| embed_query | 11 | 3.2 | 1% | 278 |
| everything else (SQLite, BM25, fusion, prompt building) | | 0.5 | 0% | |

- LLM router calls: prompt tokens median 869 (of which from cache 843), generated median 12; prefill 982 ms, decode 2300 ms (medians)

- LLM answer calls: prompt tokens median 956 (of which from cache 208), generated median 63; prefill 15751 ms, decode 11080 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 4.76 | 2.63 |
| embed | 0.74 | 0.46 |
| rerank | 0.28 | 0.24 |
| app | 0.09 | 0.33 |
| **total** | **5.87** | **3.66** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |
