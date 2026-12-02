# Task 3 · step 5a — embedder and reranker moved to llama.cpp (memory fix)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM; small servers 4 threads each; 5 retrieval questions (questions_llm_clean); wall time 1342 s
- torch path = sentence-transformers fp32 on CPU (the step-4 baseline); llama.cpp path = Q8_0 GGUF in llama-server

## Same answers?

- Query vectors, cosine(llama.cpp Q8_0, torch fp32): median **0.9992**, min 0.9991 (5 questions)
- Reranker scores on identical candidate pools: Spearman median **0.9988**, min 0.998; same top passage 3/3 queries
- Gold chunk at the same rank after hybrid → rerank: 5/5 questions

## Retrieval quality and latency (ms per question)

| backend · mode | recall@1 | recall@5 | recall@10 | MRR@10 | median ms | p95 ms |
|---|---|---|---|---|---|---|
| torch fp32 · dense | 0.400 | 0.600 | 0.800 | 0.525 | 2320 | 2329 |
| llama.cpp Q8_0 · dense | 0.400 | 0.600 | 0.800 | 0.525 | 1033 | 1053 |
| torch fp32 · hybrid → rerank (deployed) | 0.800 | 1.000 | 1.000 | 0.900 | 68935 | 71545 |
| llama.cpp Q8_0 · hybrid → rerank (deployed) | 0.800 | 1.000 | 1.000 | 0.900 | 77603 | 80056 |

Query embedding alone: torch 2390.6 ms, llama.cpp 1084.4 ms per query.

## Memory

- App process with the llama.cpp path (no torch imported: True): private 0.58 GB, working set 0.14 GB
- Embedder server: private 0.46 GB, peak working set 0.74 GB; reranker server: private 0.24 GB, peak working set 0.32 GB
- Loading the torch fp32 embedder + reranker into the app process adds **4.32 GB** private memory (process then 4.94 GB private)

