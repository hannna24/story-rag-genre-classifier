# Task 3 · step 5c — answer-context test: 2 passages, no neighbours (21 detail cases)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 0; LLM slots 2; cases `task3\artifacts\chatbot\cases_detail21.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 21 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 30.0 s, chatbot (index + embedder + reranker) 1.1 s; warm-up question 118.2 s; wall time 801 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 76% | 83% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 83% | 75% |
| Latency median / p95 (s) | 29.1 / 43.4 | 14.3 / 30.3 |

Same route as GPU: 12/21; identical answer text: 2/21 (not expected to be identical: different weights precision and kernels).

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 21 | 29.1 | 43.4 | 49.0 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 23 | 441.4 | 68% | 17059 |
| rerank | 23 | 100.5 | 16% | 3060 |
| LLM router | 23 | 93.4 | 14% | 3674 |
| embed_query | 29 | 10.0 | 2% | 357 |
| everything else (SQLite, BM25, fusion, prompt building) | | 2.2 | 0% | |

- LLM router calls: prompt tokens median 870 (of which from cache 843), generated median 14; prefill 1006 ms, decode 2500 ms (medians)

- LLM answer calls: prompt tokens median 687 (of which from cache 208), generated median 42; prefill 10673 ms, decode 7938 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 7.95 | 8.07 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **9.10** | **9.10** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| hand_002 | hard_negative | detail | None | In the year 2250, the crew of the Galaxy Explorer finds the rift, but the provided passage |
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |
| hand_019 | casual | detail | None | In "The Chronicles of the Cosmic Rift" (id 457580), Captain John "Jack" Reynolds leads the |
| hand_023 | followup | detail | True | The names are Jabir and Layla. This is from "Sands' Timeless Odyssey" (id 313009, Historic |
| gen_open_l0099 | detail_open | detail | True | The passages provided do not contain specific details about how the group of three overcam |
