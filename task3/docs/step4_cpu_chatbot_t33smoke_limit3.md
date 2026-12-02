# Task 3 · step 4 — chatbot on CPU, baseline (no latency optimizations yet)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 3 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 69.0 s, chatbot (index + embedder + reranker) 1.2 s; warm-up question 160.0 s; wall time 382 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 100% | 50% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 100% | 100% |
| Latency median / p95 (s) | 49.6 / 55.3 | 14.1 / 14.2 |

Same route as GPU: 2/3; identical answer text: 1/3 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 37.8 s, p95 38.0 s over 3 streamed cases; total latency median 49.6 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 3 | 49.6 | 55.3 | 55.3 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 3 | 91.4 | 62% | 31817 |
| rerank | 3 | 28.5 | 19% | 11839 |
| LLM router | 3 | 24.2 | 16% | 4794 |
| embed_query | 4 | 2.2 | 2% | 725 |
| everything else (SQLite, BM25, fusion, prompt building) | | 1.0 | 1% | |

- LLM router calls: prompt tokens median 874 (of which from cache 843), generated median 12; prefill 1708 ms, decode 3659 ms (medians)

- LLM answer calls: prompt tokens median 896 (of which from cache 208), generated median 40; prefill 17407 ms, decode 11842 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 4.01 | 2.73 |
| embed | 0.74 | 0.46 |
| rerank | 0.3 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **5.15** | **3.76** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

