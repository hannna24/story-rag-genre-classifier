# Task 3 · step 4 — chatbot on CPU, baseline (no latency optimizations yet)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; power at start: AC 35%, at end: AC 59%
- Three llama-servers: LLM 8 threads; embedder Q8_0 4 threads; reranker Q8_0 8 threads, top 20 of the hybrid list; torch imported in the app: False
- LLM `Qwen3.5-4B-Q4_K_M.gguf` + genre adapter at scale 0 (`genre-lora-qlora3ep-epoch3-f16.gguf`)
- 40 cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)
- Load: server 58.9 s, chatbot (index + embedder + reranker) 1.2 s; warm-up question 164.9 s; wall time 1140 s

## Quality — CPU vs GPU on the same cases

| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |
|---|---|---|
| Pass | 90% | 95% |
| Route correct | 100% | 100% |
| Answer correct (where scored) | 93% | 96% |
| Latency median / p95 (s) | 4.6 / 92.8 | 5.0 / 29.0 |

Same route as GPU: 38/40; identical answer text: 24/40 (not expected to be identical: different weights precision and kernels).

## Latency by route (seconds)

| route | n | median | p95 | max |
|---|---|---|---|---|
| detail | 14 | 47.8 | 94.1 | 134.9 |
| story | 1 | 24.0 | 24.0 | 24.0 |
| metadata | 18 | 4.0 | 6.0 | 6.0 |
| clarify | 4 | 3.4 | 4.9 | 4.9 |
| theme | 3 | 3.2 | 3.2 | 3.2 |

## Where the time goes (sum over all cases)

| component | calls | total s | share | median ms per call |
|---|---|---|---|---|
| LLM answer | 17 | 661.1 | 73% | 38070 |
| LLM router | 42 | 164.4 | 18% | 3820 |
| rerank | 16 | 74.2 | 8% | 3306 |
| embed_query | 23 | 7.8 | 1% | 342 |
| everything else (SQLite, BM25, fusion, prompt building) | | 3.1 | 0% | |

- LLM router calls: prompt tokens median 866 (of which from cache 843), generated median 16; prefill 933 ms, decode 2845 ms (medians)

- LLM answer calls: prompt tokens median 1384 (of which from cache 0), generated median 56; prefill 26902 ms, decode 10574 ms (medians)

## Memory

| process | peak working set GB | private GB |
|---|---|---|
| llm | 7.41 | 5.42 |
| embed | 0.74 | 0.46 |
| rerank | 0.31 | 0.24 |
| app | 0.1 | 0.33 |
| **total** | **8.56** | **6.45** |

Peak working set counts the memory-mapped GGUF weights that were touched; private = memory only this process holds (weights mapped from the file are shared / evictable, not private).

## Failed cases

| qid | family | routed | GPU passed | answer (start) |
|---|---|---|---|---|
| gen_open_l0099 | detail_open | detail | True | In "The Chronicles of the Golden Phoenix" (id 241613), the group overcame dangerous enviro |
| hand_023 | followup | detail | True | In "The Labyrinth of Thoughts," the characters are Ezekiel and Lily. In "Sands' Timeless O |
| gen_oos_5 | out_of_scope | theme | True | The closest stories I have:   Shadow Whispers Unveiled (494607, Psychological Horror)   Th |
| hand_015 | regression | detail | False | In "Stars of the Outer Frontier," the Reaper is a notorious pirate and mercenary leader wh |

## What this tells us (written after the run)
- **It fits and runs at normal speed now**: torch is out of the app, the four processes peak at 8.6 GB working set / 6.5 GB private (vs > 15 GB demand before the step-5a fix), LLM decode ~4.5 tok/s, prefill ~45 tok/s. On AC power the whole run.
- **Quality ≈ GPU**: routes 100% correct (as GPU), pass 90% vs 95% = 2 cases of 40, within the noise of 40 cases. The 3 CPU-only failures: (1) `gen_open_l0099` — right story and right answer first, then a second similar story appended, which the scorer reads as hedging; (2) `hand_023` — follow-up "What are their names?" lost the Winstons story and answered about three other stories (router/context resolution differs); (3) `gen_oos_5` "Who wrote these stories?" — routed to theme search instead of the refusal the GPU gave. Two of three are router decisions of the 4-bit model; `hand_015` fails on GPU too.
- **Fast routes are fast**: metadata median 4.0 s, clarify 3.4 s, theme 3.2 s — almost all of it the LLM router call (3.8 s: 866-token prompt of which 843 come from the prompt cache; ~16 generated tokens ≈ 2.8 s decode).
- **Detail questions are slow: median 48 s, p95 94 s, max 135 s.** 73% of all time is the answer call: a 1,384-token prompt (k = 4 hits, each with ± 1 neighbour) that cannot be cached → prefill 27 s; then ~56 tokens of answer ≈ 10.6 s decode. Rerank (top 20) 3.3 s and query embedding 0.34 s are minor.
- **Memory**: the LLM server holds 5.4 GB private, more than the 4.5 GB total of step 1 — the recurrent-state checkpoints every 256 tokens (`--checkpoint-min-step 256`, chosen in step 3 to reuse the classifier's system prompt) are the likely cost; to be tuned.
- Warm-up 165 s: the first requests after start read the GGUF weights from disk (cold file cache) — a deployment must warm up before taking traffic.
