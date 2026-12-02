# Task 3 — deployment plan (recommended; not deployed)

Written 2026-12-02. **Status of every statement:** *measured* = from a run in `task3/docs/`; *estimate* = arithmetic on measured numbers; *recommended* = not built or tested. Nothing here is deployed: the repository has no container image, no load test and no health-check service. Everything was measured on one 4-core laptop, one request at a time.

## 1. What is deployed per machine (a "replica")

| Process | Model / role | Threads | Port | RAM (private) | Disk |
|---|---|---|---|---|---|
| LLM server | Qwen3.5-4B Q4_K_M + genre adapter (scale 0 = chat, 1 = classify), 2 slots, 6,144 tokens per slot | 8 | 8092 | 2.63 GB | 2.55 GB + 65 MB |
| Embedder server | Qwen3-Embedding-0.6B Q8_0 (`--embedding --pooling last`) | 4 | 8094 | 0.46 GB | 639 MB |
| Reranker server | bge-reranker-base Q8_0 (`--reranking`), top 20 passages | 8 | 8095 | 0.24 GB | 297 MB |
| App | Gradio UI, router, search (BM25 + 8,036 exact vectors), SQLite, summary cache; no PyTorch | – | UI port | 0.33 GB | 65 MB index + 0.66 MB summaries |
| **Total** | | | | **3.66 GB** (peak working set 5.72 GB) | ~3.6 GB |

Settings that must not change (each was measured, `step5c`, `step5e`): `--cache-ram 0 --ctx-checkpoints 8` (LLM RAM 5.35 → 2.63 GB), `--parallel 2` (keeps the answer prompt prefix cached), k = 2 passages with ±1 neighbours, rerank depth 20. Runtime: official llama.cpp **b12845** (pinned).

**Minimum box (estimate):** 4 cores, 8 GB RAM, 5 GB disk. The 8 GB is not slack: the first chatbot run on the laptop (app with PyTorch + VS Code open, 1.1–1.5 GB free) pushed the model out of RAM and prefill fell from 40 to 6–13 tok/s (`step4`, measured). Keep at least 2 GB of RAM free.

## 2. Request paths and what each costs (measured, `step4_cpu_chatbot_final.md`, `step5f`, `step6`)

| Path | Models used | Time |
|---|---|---|
| Lookup (id, title, genre) | none | 0.03–10 ms |
| Summarize | none (999 saved summaries) | 0.6 s |
| Chat: metadata, clarify, theme | router only | 3–4 s |
| Chat: detail question | router, embedder, reranker, LLM | median 35.3 s, p95 68.9 s; first words 25.5 s |
| Classify a story | LLM + adapter | median 34.2 s, p95 58.7 s, max 96.2 s (flash fiction 6.5 s) |

## 3. Capacity and what scales first

- **One replica, one request at a time (estimate):** 3,600 s ÷ 35.3 s ≈ **100 detail questions an hour**; classification 3,600 ÷ 34.2 ≈ 105 stories an hour. Lookups and saved summaries cost almost nothing, so a typical mix (many lookups, some chat) serves more users than the detail number suggests.
- **Two slots do not double throughput (estimate, untested).** Both slots share the same 4 cores; the second slot only keeps the router and answer prefixes cached. With two simultaneous detail questions we expect each to take about twice as long.
- **What limits a request:** reading the prompt (16.4 s) and writing the answer (9.0 s) are 25 of 35 s. Reading scales with threads (llama-bench: 20 / 34 / 35 / 46 tok/s at 1 / 2 / 4 / 8 threads); writing does not (4.4 / 5.7 / 4.8 / 4.9 tok/s): it is limited by memory bandwidth (`step1`).
- **So scale in this order (recommended):**
  1. **More replicas** behind a load balancer: linear, no code change, each replica is independent (the summary cache and the index are read-only files, copied to every box).
  2. **Sticky routing per user** so follow-ups reach the replica that already holds the cached router and answer prefixes (the benefit is untested).
  3. **A CPU with more cores and more memory channels:** more cores shorten the reading half; more bandwidth shortens the writing half. No other machine has been measured: the laptop is the worst case.
  4. **A GPU is not needed** for the chatbot at this load; Task 1 already runs on one T4 (11.34 GB with the adapter) if latency requirements tighten.
- **Classification is a batch job (recommended):** at 34 s a story, a queue with a worker per replica fits better than an interactive call. The adapter is loaded per request, so the same LLM server serves both without a second model.

## 4. Reliability

| Concern | Built or measured | Recommended, not built |
|---|---|---|
| Readiness | Each server answers `/health`; the benchmark script waits for all three before sending questions (`wait_ready`) | The load balancer must send traffic only after that; warm-up is **165–170 s** from a cold file cache |
| Process failure | Three separate processes: an embedder crash does not take the LLM down | Restart policy per process (systemd, Windows service or container); request timeouts, because the first load needed a longer timeout (300 s was too short) |
| Fixed tasks without a model | Lookup and Summarize work with the LLM down | Show them as available when only the LLM is unhealthy |
| Memory pressure | Failure seen once (swapping, prefill 7 tok/s) | Alert on free RAM below 2 GB |
| Reproducibility | llama.cpp b12845 and model files pinned; conversion steps and commands recorded in `task3/docs/`; 71 unit tests | Container image with the binary, the GGUF files and their hashes |

## 5. Maintainability and monitoring

- One `llm.py` interface (`hf:` for the GPU, `llamacpp:` for the CPU): Task 1 logic did not change for the CPU port.
- Every optimization is a flag or one file, each with a script that reproduces its number (`task3/src/`, table in the Task 3 questions deck, slide 16).
- The benchmark already records router, embed, rerank, prompt-reading and writing times per request. **Recommended:** expose them as p50/p95 per route, plus free RAM and queue length.
- Updating the model means redoing three checks: the 40-case chatbot run, the 99-story classifier run and the memory check. The adapter is tied to the 4B base: a different base needs retraining.
- The Claude-written summaries are static: a new story needs one new summary (the summary cache falls back to live generation by the 4B, 35–144 s, if a row is missing).

## 6. What is not known (say it plainly)

1. **Concurrency was never measured.** Every run was sequential. The user capacity above is arithmetic, not a load test. First next step: send 2 and 3 simultaneous detail questions and record p95.
2. **One machine.** A 4-core laptop at 1.3 GHz base is the worst case for a server, but no server CPU was measured, so a faster time cannot be claimed.
3. **Timing noise.** Identical runs differ by 6–15% (two reference runs on 2026-12-01: median 41.0 s and 35.5 s); a slow phase once made reranking 3–4× slower. We therefore report medians, p95 and the run-to-run spread, and treat differences under about 15% as noise.
4. **The CPU reranker is the older bge** (Q8_0). Task 1's GPU default is now gte-reranker-modernbert-base; converting it to llama.cpp is untested.
5. **Quality cost:** 90% of the 40 chatbot cases pass on the CPU against 95% on the GPU (2 cases, within noise on 40 cases); the classifier gives the same answer as the GPU for 94 of 99 stories (accuracy 0.768 against 0.747, 99 stories).

## 7. Short answers for the interview

- **"How would you deploy it?"** Replicas of the same three-server stack behind a load balancer, readiness after a 170 s warm-up, one summary cache and one index copied to each box. A plan: it is not deployed, and we say so.
- **"How many users per machine?"** About 100 detail questions an hour per replica, one at a time (estimate); most requests are cheaper. We did not load-test it.
- **"Why is a detail question 35 seconds?"** 16 s reading the prompt, 9 s writing, 4 s router, 3 s reranking, on a 4-core laptop. Both the reading and writing speeds follow from the hardware (derivation in the Task 3 questions deck, slide 15).
- **"What would you change with more time or hardware?"** First the concurrency test, then a server CPU, then reusing stored passage states, then converting the gte reranker.
- **"Did every optimization help?"** No. Kept: 4-bit model, 8-bit helpers, rerank top 20, two passages, streaming, memory settings, Lookup/Summarize, saved summaries. Tested and not used: 2B model, sentence pruning, n-gram decoding (twice), skipping the reranker. Reasons are in `step4_cpu_chatbot_2b.md`, `step4_cpu_chatbot_q_*.md`, `step7`, `step8`.
