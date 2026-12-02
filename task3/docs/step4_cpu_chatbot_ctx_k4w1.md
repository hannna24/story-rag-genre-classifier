# Task 3 · step 5c — answer-context test: 4 passages + neighbours (21 detail cases)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 73%, at end: AC 96%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 4 chunks, window ± 1; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 21 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 12.4 s, chatbot (index + embedder + reranker) 0.9 s; warm-up question 177.2 s; wall time 1333 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 81% | 83% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 83% | 75% |
| Latency median / p95 (s) | 47.8 / 92.5 | 14.3 / 30.3 |

Same route as GPU: 12/21; identical answer text: 1/21 (not expected to be identical: different weights precision and kernels).

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 21 | 47.8 | 92.5 | 177.4 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 23 | 917.2 | 81% | 35715 |
| rerank | 23 | 109.9 | 10% | 3524 |
| LLM router | 23 | 96.6 | 8% | 3950 |
| embed_query | 29 | 10.7 | 1% | 369 |
| everything else (SQLite, BM25, fusion, prompt building) | | 3.5 | 0% | |

- LLM router calls: prompt tokens median 870 (of which from cache 843), generated median 14; prefill 1078 ms, decode 2821 ms (medians)

- LLM answer calls: prompt tokens median 1345 (of which from cache 208), generated median 61; prefill 25600 ms, decode 12238 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 8.25 | 9.17 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **9.40** | **10.20** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_001 | hard_negative | detail | False | The grandfather told Thorn many tales of brave heroes and fearsome beasts, but the specifi |
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |
| hand_023 | followup | detail | True | In "The Labyrinth of Thoughts," the characters are Ezekiel and Lily. In "Sands' Timeless O |
| gen_open_l0099 | detail_open | detail | True | In "The Chronicles of the Golden Phoenix" (id 241613), the group overcame dangerous enviro |
