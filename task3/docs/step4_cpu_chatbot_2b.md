# Task 3 · the 2B model as the chatbot (40 cases, final settings, no genre adapter)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 83%, at end: AC 93%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task2\artifacts\qa_preservation\cases_40.jsonl`
- LLM `Qwen3.5-2B-Q4_K_M.gguf`
- 40 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 37.0 s, chatbot (index + embedder + reranker) 1.3 s; warm-up question 52.9 s; wall time 524 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 75% | 95% |
| Route correct | 88% | 100% |
| Answer correct (where scored) | 81% | 96% |
| Latency median / p95 (s) | 3.4 / 34.2 | 5.0 / 29.0 |

Same route as GPU: 34/40; identical answer text: 17/40 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 16.0 s, p95 21.5 s over 15 streamed cases; total latency median 3.4 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 13 | 21.8 | 42.1 | 49.8 |
| story | 3 | 14.8 | 19.9 | 19.9 |
| theme | 2 | 2.8 | 3.1 | 3.1 |
| clarify | 1 | 2.2 | 2.2 | 2.2 |
| metadata | 21 | 1.9 | 4.0 | 6.0 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 17 | 233.6 | 55% | 12566 |
| LLM router | 42 | 99.2 | 23% | 1904 |
| rerank | 15 | 85.8 | 20% | 7145 |
| embed_query | 19 | 7.2 | 2% | 342 |
| everything else (SQLite, BM25, fusion, prompt building) | | 2.6 | 1% | |

- LLM router calls: prompt tokens median 866 (of which from cache 843), generated median 17; prefill 411 ms, decode 1507 ms (medians)

- LLM answer calls: prompt tokens median 1125 (of which from cache 208), generated median 53; prefill 8287 ms, decode 4915 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 2.02 | 1.17 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **3.17** | **2.20** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| gen_amb_Thomas_0 | ambiguous_name | detail | True | Based on the provided passages, the answer depends on which story you are referring to, as |
| gen_amb_Thomas_3 | ambiguous_name | detail | True | Thomas's story is that of a former special forces soldier who led the settlement of New Ho |
| db037 | clarify | metadata | True | The collection has 999 stories across 99 genres. |
| gen_open_l0099 | detail_open | metadata | True | The collection has 999 stories across 99 genres. |
| gen_scoped_769020_0 | detail_scoped | story | True | In the story, The Chameleon is defeated by a battle of wits and physical strength between  |
| hand_023 | followup | detail | True | Based on the passages provided, the names of the characters are:  *   **Ezekiel** and **Li |
| hand_004 | hard_negative | detail | True | In the story (The Chronicles of the Cosmic Rift, 457580), Amelia Hart is the lead scientis |
| hand_001 | hard_negative | detail | False | The grandfather told Thorn many tales of the forest, including stories of brave heroes and |
| gen_oos_5 | out_of_scope | metadata | True | The collection has 999 stories across 99 genres. |
| hand_015 | regression | detail | False | In the story "The Vengeance of the Frontier," the Reaper is the notorious bandit Rufus "Th |
