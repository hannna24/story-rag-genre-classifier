# Task 3 — chatbot on CPU, FINAL configuration (all step-5 optimizations: answer context C, rerank depth 20, server memory M2, streaming)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 100%, at end: AC 100%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- Answer context: k = 2 chunks, window ± 1; LLM slots 2; cases `task2\artifacts\qa_preservation\cases_40.jsonl`
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 40 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 43.1 s, chatbot (index + embedder + reranker) 1.4 s; warm-up question 170.4 s; wall time 922 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 90% | 95% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 93% | 96% |
| Latency median / p95 (s) | 4.6 / 61.9 | 5.0 / 29.0 |

Same route as GPU: 38/40; identical answer text: 25/40 (not expected to be identical: different weights precision and kernels).

**Time to first token** (streamed answers, last turn, question in → first word out): median 25.5 s, p95 33.7 s over 15 streamed cases; total latency median 4.6 s.

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 14 | 35.3 | 68.9 | 70.6 |
| story | 1 | 20.2 | 20.2 | 20.2 |
| clarify | 4 | 3.8 | 5.2 | 5.2 |
| metadata | 18 | 3.8 | 5.8 | 6.8 |
| theme | 3 | 2.8 | 3.1 | 3.1 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 17 | 456.7 | 65% | 26391 |
| LLM router | 42 | 163.0 | 23% | 3744 |
| rerank | 16 | 71.1 | 10% | 3042 |
| embed_query | 23 | 7.6 | 1% | 343 |
| everything else (SQLite, BM25, fusion, prompt building) | | 3.5 | 1% | |

- LLM router calls: prompt tokens median 866 (of which from cache 843), generated median 16; prefill 915 ms, decode 2832 ms (medians)

- LLM answer calls: prompt tokens median 1029 (of which from cache 208), generated median 50; prefill 16435 ms, decode 8983 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 4.57 | 2.63 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **5.72** | **3.66** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| gen_open_l0099 | detail_open | detail | True | In "The Chronicles of the Golden Phoenix" (id 241613), the group overcame dangerous enviro |
| hand_023 | followup | detail | True | In "The Labyrinth of Thoughts," the characters are Ezekiel and Lily. In "Sands' Timeless O |
| gen_oos_5 | out_of_scope | theme | True | The closest stories I have:   Shadow Whispers Unveiled (494607, Psychological Horror)   Th |
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |

## Final vs baseline (step 4b), same 40 cases, same laptop, AC power
| | baseline (4b) | final | GPU |
|---|---|---|---|
| pass | 90% | 90% | 95% |
| detail median / p95 / max | 47.8 / 94.1 / 134.9 s | **35.3 / 68.9 / 70.6 s** | — |
| detail: time until the user sees text (median / p95) | 47.8 / 94.1 s | **25.5 / 33.7 s** (streamed, 15 cases with an answer call) | — |
| metadata / clarify / theme median | 4.0 / 3.4 / 3.2 s | 3.8 / 3.8 / 2.8 s | — |
| all cases median / p95 | 4.6 / 92.8 s | 4.6 / **61.9 s** | 5.0 / 29.0 s |
| answer prompt (median tokens, from cache) | 1,384 (0) | 1,029 (208) | — |
| RAM, private (all processes) | 6.45 GB | **3.66 GB** | — |

- Quality unchanged: same 90% pass, the same 4 failures as the baseline (3 CPU-only: two routing decisions
  of the 4-bit model, one answer that adds a second story; hand_015 fails on GPU too).
- Detail answers −26% median, −27% p95, worst case halved; the user sees text after a median 25.5 s
  instead of 47.8 s (−47%). Memory −43%.
- Remaining time per detail question: router ~3.7 s, query embedding 0.3 s, rerank 3.0 s, answer
  prefill 16.4 s, answer decode 9.0 s (medians). Prefill of a ~1,000-token prompt on a 4B model is now
  the floor on this CPU (~40 tok/s).
- Fast routes (metadata, clarify, theme) take ~3–4 s, almost all of it the LLM router; in the UI,
  Lookup mode answers the same requests in 0.03–10 ms (step 5f).
- Warm-up after a cold start: 170 s (weights read from disk) — the deployment must warm up before
  serving.
