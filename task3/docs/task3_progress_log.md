# Task 3 — CPU deployment: progress log (2026-11-29 → 2026-12-02)

What was done from the start of Task 3, in order: the goal of each step, what happened, what went
wrong and how it was fixed, the measured results, and what was decided. Every number comes from a
run whose report is linked; nothing here is estimated unless marked *estimate*.

**Machine for all measurements:** laptop, Intel Core i7-1065G7 (4 cores / 8 threads, 1.3 GHz base),
15.8 GB RAM, Windows 11, no GPU used. llama.cpp release **b12845** (official Windows CPU build).

---

## Summary

| | Start of Task 3 (first working CPU run) | Now |
|---|---|---|
| Detail question, time until the user sees text (median) | 47.8 s (full answer at once) | **26.5 s** (streamed first word) |
| Detail question, total (median / p95) | 47.8 / 94.1 s | 33.6–36.4 / ~59 s |
| ID / genre / title request | ~4 s (LLM router) | **0.03–10 ms** (Lookup mode, no model) |
| Story summary | 35–144 s (live 4B) | **0.6 s** (all 999 written once, offline, by Claude) |
| RAM, whole system (private) | > 10 GB demanded → laptop out of memory | **≈ 3.7 GB** |
| Chatbot quality (40 cases) | GPU 95% pass | CPU 90% pass (2 cases of 40; routes 100% correct) |
| Genre classifier accuracy (99 test stories) | GPU 0.747 | CPU **0.768** (94/99 identical predictions) |
| Genre classification time | — | 34 s per story (median) |

Main optimizations applied: 4-bit quantization (Q4_K_M) of the LLM, 8-bit (Q8_0) embedder and
reranker, everything served by llama.cpp (no torch at runtime), one LLM for both tasks with the genre
adapter switched per request, prompt-prefix caching, reranking only the top 20 candidates, a smaller
answer context, streaming, a smaller server memory footprint, and two no-router UI modes (Lookup,
Summarize) with 999 summaries written once, offline.

Tested and **not adopted**: the 2B model as the chatbot, sentence-level context pruning, n-gram speculative
decoding (twice, the second time on a quiet laptop) and skipping the reranker when the search is sure.
The deployment plan for production is written down but **not deployed** (see the sections after step 5f).

---

## Step 1 — Can Qwen3.5-4B run on this CPU at all? (smoke test)

**Goal.** Measure the two speeds that decide every later latency: prompt reading (prefill) and answer
writing (decode), per thread count.

**What we did.** Chose llama.cpp as the runtime: the Python wrapper (llama-cpp-python) had no Windows
build confirmed for the new Qwen3.5 architecture, while the official llama.cpp binaries support it — and
a separate model server (`llama-server`, HTTP) is the deployment shape we want anyway. No official Qwen
GGUF exists, so we used unsloth's `Qwen3.5-4B-Q4_K_M.gguf` (2.55 GB). Script
`task3/src/1_cpu_smoke_test.py`.

**Results** ([step1_cpu_smoke_test.md](step1_cpu_smoke_test.md)):

| threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| prefill tok/s (512-token prompt) | 19.9 | 34.4 | 35.0 | 45.7 |
| decode tok/s | 4.4 | 5.7 | 4.8 | 4.9 |

- Loads in 5 s; peak RAM 4.5 GB; correct grounded answer to a real story question.
- **Decode is stuck at ~5 tok/s whatever the thread count**: each token reads all 2.55 GB of weights, so
  memory bandwidth is the limit. Only a smaller model or fewer bits per weight speed it up.
- **Prompt caching works**: sending the same 299-token prompt again reused 295 tokens (16.4 s → 9.8 s).
- *Estimates at that point*: ~40 s per genre classification, ~45–60 s per detail question → the rest
  of Task 3 is about cutting tokens.

## Step 2 — Which model and which quantization?

**Goal.** Compare the 4B with the 2B fallback, and Q4_K_M with Q4_0 (llama.cpp repacks Q4_0 for faster
kernels). Speed with llama-bench; quality with perplexity on the Task 2 test stories plus the same 5
grounded questions for every model. Script `task3/src/2_compare_models.py`.

**Results at 4 threads** ([step2_compare_models.md](step2_compare_models.md)):

| model | prefill tok/s | decode tok/s | perplexity ↓ | peak RAM |
|---|---|---|---|---|
| 4B Q4_K_M | 43.3 | 4.6 | **3.30** | 4.9 GB |
| 4B Q4_0 | 30.4 | 6.1 | 3.34 | 5.0 GB |
| 2B Q4_K_M | **116.6** | **13.0** | 4.17 | 2.2 GB |
| 2B Q4_0 | 69.0 | 11.5 | 4.30 | 2.3 GB |

**Decisions.**
- Q4_0 rejected: faster decode but ~30% slower prefill, so every real request was slower.
- 2B is ~2.6× faster but clearly weaker (perplexity +26%), and the genre adapter was trained on the 4B.
  **User: 4B only.**
- **User: no pruning, no distillation** for now. Pruning: llama.cpp has no sparse kernels, and structured
  pruning needs retraining (including the adapter). Distillation of the classifier into a small model was
  discussed as a fast path (milliseconds instead of ~35 s) and set aside. Focus: quantization + inference
  optimizations.

## Step 3 — The genre classifier on CPU (same model as the chatbot)

**Goal.** Run the Task 2 classifier (QLoRA adapter, run 2, epoch 3) on CPU with the same prompt and
decoding as on the GPU, and show it is still accurate.

**What we did.**
- Converted the PEFT adapter to GGUF with llama.cpp's `convert_lora_to_gguf.py` (separate venv with CPU
  torch; 20 s; 65 MB; all 248/248 weight pairs; architecture `qwen35`).
- **One server for both tasks**: base model + adapter loaded with `--lora-init-without-apply` (scale 0 =
  the plain chatbot model); each classification request switches the adapter on for itself
  (`"lora": [{"id": 0, "scale": 1}]`). No second model in RAM.
- Output constrained to the 99 genre names with a GBNF grammar (the GPU used a token trie).
- Qwen3.5 has a recurrent (DeltaNet) state, so a cached prefix can only be reused from a saved
  checkpoint → `--checkpoint-min-step 256`, which lets the 403-token instruction + genre list be reused
  across stories.
- **User decisions:** no validation sweep over input lengths — use the full story; evaluate on **99
  test stories (one per genre)**, paired with the GPU predictions for the same stories, instead of all
  200; run on the laptop, not Kaggle.

**Results** ([step3_cpu_classify_per_genre.md](step3_cpu_classify_per_genre.md), 59 min):

| same 99 stories | CPU (Q4_K_M + adapter) | GPU (bf16 + adapter) |
|---|---|---|
| accuracy | **0.768** | 0.747 |
| macro F1 | 0.710 | 0.689 |

- **94/99 identical predictions**; only-CPU-right 2, only-GPU-right 0 (the 2-point gap is noise). The 5
  disagreements are near-neighbour genres.
- Prompt token counts equal to the GPU's for 99/99 stories → the prompt is provably the same.
- **Latency: median 34.2 s per story** (p95 58.7, max 96.2 for a 4.1K-token story; flash fiction 6.5 s).
  98% of it is reading the story (~40 tok/s); the label itself takes ~0.6 s.
- Peak RAM 7.69 GB (later explained, see step 5e).
- The adapter survives three different bases (trained on NF4, evaluated on bf16, deployed on Q4_K_M).

## Step 4 — The chatbot on CPU: first attempts failed

**Goal.** Run the Task 1 chatbot unchanged on CPU (LLM through `llama-server`; embedder and reranker on
CPU torch as before) on the same 40 cases as the Task 2 QA check, and compare with the GPU.

**What we did.** Added a `llamacpp:<url>` backend to `src/chatbot/llm.py` (same `generate()`
interface; chatbot code unchanged). Benchmark `task3/src/4_cpu_chatbot.py`, timing each stage.

**What went wrong.**
1. The model server **timed out while loading** (> 300 s; it normally loads in 5–10 s). Only ~4 GB of
   RAM was free; started by hand it loaded in ~40 s. Fix: longer timeout.
2. The 3-question check then passed (6–10 s per question), but the **full run crawled**: prefill 6–9
   tok/s (normal 40), decode 2.5 tok/s (normal 5), free RAM 1.1 GB. Stopped.
3. The user closed Chrome and Edge (8.6 GB free) and it was restarted — **still ~4× too slow** (prefill
   ~11, decode 2.9 tok/s, 1.5 GB free). Process memory showed why: **the chatbot process held 4.9 GB
   private** (fp32 embedder + reranker + torch), VS Code 4.1 GB, the LLM server ~2.8 GB + its 2.5 GB
   weights file, which Windows kept evicting and re-reading from disk. Stopped again; the 7 finished
   cases (all passed) are kept as evidence (`task3/artifacts/chatbot/results_baseline_memstarved_7.jsonl`).

**Decision (user):** stop, fix memory first, then measure.

## Step 5a — Memory fix: embedder and reranker into llama.cpp

**What we did.** Served the two small models the same way as the LLM, as 8-bit GGUF in their own
`llama-server`s, so the app process needs no torch:
- embedder: the official `Qwen3-Embedding-0.6B-Q8_0.gguf` (639 MB);
- reranker: `bge-reranker-base` converted by us to Q8_0 (297 MB; the conversion first failed for a
  missing `protobuf` package, fixed by installing it).
- Code: `SearchIndex(embedder="llamacpp:<url>")`, `Reranker("llamacpp:<url>")`, `Chatbot(embedder=…)` —
  additive; the GPU path is unchanged. Check script `task3/src/5_check_retrieval_backends.py`.

**Results** (5 questions — the planned 170 was impossible, see below; `task3/artifacts/retrieval_backends/check_n5.md`):

| | torch fp32 | llama.cpp Q8_0 |
|---|---|---|
| RAM for embedder + reranker | **4.32 GB** | **1.28 GB** |
| query vectors | reference | cosine **0.9992** |
| reranker scores | reference | Spearman **0.9988**; same top passage 3/3 |
| gold passage at the same rank | reference | 5/5 |

- ~3 GB saved with no measurable quality loss.
- **New problem found: reranking took ~70–80 s per question** (both backends): it read up to 60 candidate
  passages of ~300 tokens. Larger server batches did not help (60 / 20 / 10 passages: 61–77 / 23 /
  10–14 s). The number of passages was the only lever.

## Step 5b — How many passages must the reranker read?

**What we did.** Rerank only the top N of the hybrid search list (N = 0 means no reranker). Each
question's top 30 was scored once and every N evaluated offline from the saved scores. Script
`task3/src/5b_rerank_depth.py`. **User: cut from 170 to 85 questions** (about half the time; N settings
are compared on the same questions, so the comparison stays sound).

**Results** ([step5b_rerank_depth.md](step5b_rerank_depth.md)):

| N | 0 | 5 | 10 | 15 | **20** | 30 |
|---|---|---|---|---|---|---|
| recall@5 | 0.894 | 0.894 | 0.929 | 0.941 | **0.953** | 0.976 |
| rerank time per question (steady state) | 0 | 1.4 s | 2.9 s | 4.3 s | **5.8 s** | 8.7 s |

**Problem found:** for the first 36 questions reranking was 3–4× slower, then dropped and stayed at
0.29 s per passage with nothing changed in the code. The laptop's power state (battery / power limit) or a
background job is the likely cause → from then on: measure on AC power and record the power state.
The 1 s/passage and 1 s query-embedding figures of step 5a were probably inflated the same way.

**Decision (user): N = 20** (recall@5 within 2.3 points of N = 30, ~3 s faster).

## Step 4b — The chatbot baseline, measured properly

Same 40 cases, now 3 llama-servers (LLM; embedder; reranker with N = 20), no torch in the app, AC
power ([step4_cpu_chatbot_baseline.md](step4_cpu_chatbot_baseline.md), 19 min):

| | CPU | GPU |
|---|---|---|
| pass | 90% | 95% |
| routes correct | 100% | 100% |
| latency median / p95 | 4.6 / 92.8 s | 5.0 / 29.0 s |

- By route: **detail median 47.8 s** (p95 94.1, max 134.9); metadata 4.0 s; clarify 3.4 s; theme 3.2 s.
- Where the time went: **answer generation 73%** (1,384-token prompt read from scratch → 26.9 s, then
  ~56 tokens → 10.6 s), LLM router 18% (3.8 s per call; 843 of its 866 prompt tokens cached), rerank 8%
  (3.3 s), query embedding 1% (0.34 s).
- The 3 cases only the CPU failed: a follow-up lost its story (hand_023), "Who wrote these stories?"
  routed to theme search instead of a refusal (gen_oos_5), and a correct answer that appended a second
  story (gen_open_l0099). Two of three are routing decisions of the 4-bit model; 2 cases of 40 is within
  the noise.
- RAM: 6.45 GB private in total (LLM server 5.42 GB — later fixed, step 5e). First requests after a
  cold start take long (warm-up 165 s): a deployment must warm up before taking traffic.

## Step 5c — How much text goes into the answer prompt?

**What we did.** Varied `k` (passages given to the model) and `window` (neighbour passages added on
each side), on the 21 detail-only cases of the end-to-end set. Also gave the router and the answer call
their own server slot (`-np 2`), so the answer's 194-token system prompt stays cached (it was being
evicted by every router call). Report: [step5c_answer_context.md](step5c_answer_context.md).

| setting | pass /21 | facts found | median | p95 | prompt tokens |
|---|---|---|---|---|---|
| A: k 4, ± 1 (Task 1 default) | 17 | 0.9 | 47.8 s | 92.5 s | 1,345 |
| B: k 4, no neighbours | 17 | 0.8 | 37.9 s | 68.8 s | 1,055 |
| **C: k 2, ± 1** | **18** | 0.8 | **33.6 s** | **58.4 s** | 1,029 |
| D: k 2, no neighbours | 16 | 0.6 | 29.1 s | 43.4 s | 687 |

**Decision (user): C is the CPU default** (−30% median, −37% p95, no pass loss). D loses facts: without
neighbours the sentence holding the answer is often cut off. The Task 1 GPU default (k 4) is unchanged.

## Step 5d — Streaming

**What we did.** `LlamaServerLLM.generate(..., on_token=)` sends the same request with streaming and
passes each piece on; `Chatbot.on_token` gives it to a UI. Answer logic unchanged. **User: test
streaming alone, no speculative decoding yet.** Report: [step5d_streaming.md](step5d_streaming.md).

| 21 detail cases, setting C | not streamed | streamed |
|---|---|---|
| pass | 18/21 | 18/21 |
| identical answer text | — | **21/21** |
| time until the user sees text (median / p95) | 33.6 / 58.4 s | **26.5 / 39.3 s** |

- Gain limited because answers are short (~44 tokens ≈ 8 s). Before the first word: router 3.8 s +
  retrieval 4.8 s (rerank 4.3) + reading the prompt 14.7 s.
- Speculative decoding would only shorten the ~8 s after the first word.
- **New problem:** the LLM server's private memory rose to 9.11 GB.

## Step 5e — LLM-server memory

**Cause found:** llama-server keeps, by default, a **prompt cache in RAM of up to 8 GB** (`--cache-ram
8192`) plus up to 32 state checkpoints per slot. Tested on 8 detail cases
([step5e_llm_memory.md](step5e_llm_memory.md)):

| setting | LLM private | LLM peak working set | pass | first word (median) |
|---|---|---|---|---|
| defaults | 5.35 GB | 6.85 GB | 7/8 | 31.2 s |
| M1: `--cache-ram 0` | 2.75 GB | 4.97 GB | 7/8 | 29.0 s |
| **M2: M1 + `--ctx-checkpoints 8`, 6,144 ctx/slot** | **2.63 GB** | **4.76 GB** | 7/8 | 26.6 s |

- The prompt reuse that matters (843 router tokens, 208 answer tokens) comes from each slot's own
  checkpoints and was identical in all three → nothing lost.
- **Decision: M2 is the deployment setting.** Whole system ≈ **3.7 GB private** (LLM 2.63 + embedder
  0.46 + reranker 0.24 + app 0.33).

## Step 5f — UI modes instead of routing everything through the LLM

**Question from the user:** replace the LLM router with a mode selector in the UI, to save the router
call. **Discussed:** removing the router from Chat would break what it does besides choosing a route —
pulling an id or title out of the question to scope the search, asking which story when a name is
ambiguous ("What happens to Thomas?" → 117 stories), resolving follow-ups, refusing out-of-scope
questions — and the brief's own example questions are natural language. Gain in Chat would be only
~3.8 s of ~26.5 s.

**Decision (user, 2026-11-30):**
- **Chat (default)** = the Task 1 pipeline, unchanged, LLM router included. Router left as is.
- **Lookup** = SQLite only (id / genre / title): no LLM, embedder, vector search or reranker.
- **Summarize** = story from SQLite → Task 1's own whole-story LLM call → cached in SQLite; generated on
  the first request (not precomputed).

**What we built.** `src/chatbot/modes.py` (Lookup, Summarize, `SummaryCache` in
`artifacts/cache/summaries.db`), a mode selector in `src/chatbot/app.py`, word-by-word streaming in the
UI (`stream_answer`: worker thread + token queue; the final cleaned text replaces the streamed one),
and the CPU flags in the app (`--embedder --rerank-depth --k --window --summary-cache`). Lookup handles
a missing id (523), the leaked-prompt record (308506), the two shared titles, partial genres
("Romance") and no match. **29 unit tests pass**; the UI builds on Gradio 6.32 (not yet watched live
against the servers).

**Timed** ([step5f_modes_timing.md](step5f_modes_timing.md)):
- **Lookup: 0.03–0.13 ms** for ids, **3–10 ms** for genres and titles; no model loaded.
- **Summarize:**

| story | tokens | first word | first request | repeat |
|---|---|---|---|---|
| flash fiction (median) | 194 | 15.9 s | 35.3 s | **0.0 s** |
| full story (median) | 1,220 | 40.4 s | 70.7 s | 0.0 s |
| long | 2,125 | 66.5 s | 89.9 s | 0.0 s |
| longest | 3,630 | 111.8 s | 144.2 s | 0.0 s |

- A first summary is slow (the model reads the whole story); every repeat is instant. Precomputing
  all 999 would take ~21 h on this laptop or ~1–2 h on a GPU (option for later). One cosmetic issue
  inherited from Task 1: one summary ends with its citation twice.

---

## Step 6 — Summaries written once, offline

**Why:** a live summary by the 4B took 35–144 s on the CPU, and the stories never change.
**What:** Claude (Sonnet agents) wrote a 3–5 sentence summary for each of the 999 stories, in 50 batches of 20,
using only the story text; they are stored in `artifacts/cache/summaries.db` with the label
`precomputed:Claude` and looked up before any live generation. A live summary by the 4B is written only if one is
missing. **Audit:** 30 random stories read by 3 independent reviewers: 26 faithful, 4 minor slips, 0 major; the 4 errors
were fixed and re-imported. **Result:** Summarize takes 0.6 s (was 35–144 s); the whole cache is 0.66 MB.
Report: [step6_offline_summaries.md](step6_offline_summaries.md). Adopted.

## Enhancement tests (2026-11-30 → 2026-12-01)

Each idea was tested on the same cases and judged on pass rate and time. The timings below were taken on a quiet
laptop (AC power, sleep off, nothing else open); the normal setup was run twice as a control and the two runs differ
by about 7%, so smaller differences are noise.

**The 2B model as the chatbot** — [step4_cpu_chatbot_2b.md](step4_cpu_chatbot_2b.md). The same 40 cases and settings;
only the answer model changed (the genre adapter was trained on the 4B, so it was not loaded). Pass 75% (4B 90%),
correct route 88% (100%), detail question median / p95 21.8 / 42.1 s (35.3 / 68.9 s), first text 16.0 s (25.5 s),
private memory 2.2 GB (3.7 GB). The router sent 5 of 40 questions the wrong way. **Not used: the 4B stays.**

**Speculative decoding (n-gram, no draft model)** — [first test](step4_cpu_chatbot_t33_ngram.md) (busy laptop, no gain) and
the quiet re-test ([run 1](step4_cpu_chatbot_q_base.md), [run 2](step4_cpu_chatbot_q_base2.md),
[n 4 / m 8](step4_cpu_chatbot_q_ng48.md), [n 3 / m 6](step4_cpu_chatbot_q_ng36.md); script `task3/src/run_quiet_batch.sh`).
Writing speed 4.97 and 5.32 tokens/s without guessing (the two controls), 4.69 and 5.76 with it; 18 of 21 passed in every run.
The best result is inside the 7% gap between the controls. Probable reason (not tested): the answers are short and use
new words, so few guesses are right. Only two settings were tried. **Not adopted.**

**Skipping the reranker when the search is sure (offline)** — [step7_rerank_skip.md](step7_rerank_skip.md), 86 questions with
the saved reranker scores. Best rule: skip 21% of the time, recall@5 0.953 → 0.930, about 1.2–1.6 s saved per question
(an estimate). **Not adopted; kept as an option.**

**Sentence-level context pruning** — offline [step8_prune_context.md](step8_prune_context.md), then the real model on 21 detail
cases ([top 8](step4_cpu_chatbot_q_prune8.md), [top 12](step4_cpu_chatbot_q_prune12.md)). Each sentence is scored by the
summed IDF of the question's content words it contains (no model, no extra server); the best 8 or 12 sentences plus the
neighbour on each side are kept, inside the reranker's top 2 passages. Pass 18 of 21 today (two runs), 17 with 12 sentences,
16 with 8; prompt reading 17.3 s → 14.2 s / 10.2 s; median total 41.0 and 35.5 s → 40.8 s / 30.6 s. Saves up to about 7 s but
loses 2 correct answers. **Not adopted; the code (`src/chatbot/prune.py`, flag `--prune-top`) stays, off by default.**

**Not done:** a distilled router or classifier (it needs GPU training; a TF-IDF reference scored 0.65 on validation against
0.75 for the adapter, so a small replacement would also lose accuracy) and a per-story state cache for follow-up questions
(not run). Weight and layer pruning were skipped: llama.cpp has no sparse kernels and layer pruning needs retraining with a
new adapter.

## Deployment plan (recommended, not deployed)

Written in [deployment_plan.md](deployment_plan.md): one machine runs three llama.cpp servers and the app (3.66 GB of RAM,
170 s warm-up); more users are served by more machines behind a load balancer. About 100 detail questions an hour per
machine is **arithmetic** (3,600 s ÷ 35.3 s), not a load test. Not measured: several users at once, any machine other than
this laptop. The repository has no container image, health-check service or load test.

## Problems and fixes

| problem | cause | fix |
|---|---|---|
| no Python binding for Qwen3.5 on Windows | llama-cpp-python wheels lag the new architecture | official llama.cpp binaries + `llama-server` over HTTP |
| LoRA had to run on CPU next to the chatbot | — | adapter → GGUF; loaded at scale 0, switched on per request (one model, both tasks) |
| cached prompt prefix not reused | Qwen3.5's recurrent state can only resume from a saved checkpoint | `--checkpoint-min-step 256` |
| chatbot benchmark crawled, server load timed out | laptop out of RAM: fp32 torch embedder + reranker (4.3 GB) + IDE + LLM | embedder and reranker as Q8_0 GGUF in llama.cpp; no torch in the app |
| reranker conversion failed | missing `protobuf` | installed it in the conversion venv |
| reranking 60–80 s per question | 60 passages × ~300 tokens through a cross-encoder | rerank only the hybrid top 20 |
| timings 3–4× slower for part of a run | laptop power / background state | measure on AC power, record power state, discard warm-up |
| answer system prompt never cached | router call evicted it from the single server slot | 2 server slots |
| answer prompt too long (1,384 tokens) | 4 passages each with neighbours | 2 passages with neighbours |
| LLM server memory up to 9.1 GB | llama-server's default 8 GB host prompt cache + 32 checkpoints/slot | `--cache-ram 0 --ctx-checkpoints 8`, 6,144 ctx/slot |
| ~4 s router call even for an id or title | every Chat question goes through the LLM router | Lookup and Summarize modes (router kept in Chat) |
| summaries cost 35–144 s each on the first request | the 4B reads the whole story | SQLite cache, then all 999 written once offline (step 6) |
| speed differences of a few percent looked like gains | identical runs differ by about 7%; a busy laptop and one laptop sleep spoiled earlier runs | AC power, sleep off, nothing else open, the normal setup run twice as a control |

## Decisions (who, when)

| date | decision | by |
|---|---|---|
| 11-29 | runtime: llama.cpp b12845, `llama-server` | proposed, accepted |
| 11-29 | quantization Q4_K_M (Q4_0 rejected on measurement) | measurement |
| 11-29 | **4B only** (no 2B) — the 2B was tested later, see below | user |
| 11-29 | **no pruning, no distillation** for now | user |
| 11-29 | classifier: full story, no length sweep; **99 test stories** (1 per genre), laptop | user |
| 11-29 | **fix memory first**, then measure the chatbot | user |
| 11-29 | rerank test on **85** questions instead of 170 | user |
| 11-29 | **rerank depth N = 20** | user |
| 11-30 | **answer context C** (k 2, ± 1) as the CPU default | user |
| 11-30 | streaming first, **no speculative decoding yet** | user |
| 11-30 | server memory setting **M2** | proposed, accepted |
| 11-30 | **UI modes Chat / Lookup / Summarize; LLM router kept in Chat**; summaries generated on first request and cached | user |
| 11-30 | router left as is (no grammar / shorter-JSON changes) | user |
| 11-30 | summaries written once, offline, by Claude (not by the deployed 4B) | user |
| 11-30 | 2B tested on the 40 cases; **4B stays** | measurement |
| 11-30 | distilled router / classifier **not planned** (needs GPU training) | user |
| 11-30 | skipping the reranker: **not adopted**, kept as an option | proposed, accepted |
| 11-30, 12-01 | n-gram speculative decoding **not adopted** (re-tested on a quiet laptop) | measurement |
| 12-01 | sentence-level pruning **not adopted**, off by default | measurement |
| 12-02 | deployment plan: recommended, **not deployed**; no load test | proposed, accepted |

## Final benchmark — every setting combined

Same 40 cases as step 4b, setting C, rerank depth 20, server memory M2, streaming, AC power
([step4_cpu_chatbot_final.md](step4_cpu_chatbot_final.md), 15 min):

| | baseline (4b) | **final** | GPU |
|---|---|---|---|
| pass | 90% | **90%** | 95% |
| detail median / p95 / max | 47.8 / 94.1 / 134.9 s | **35.3 / 68.9 / 70.6 s** | — |
| detail: time until text appears (median / p95) | 47.8 / 94.1 s | **25.5 / 33.7 s** | — |
| metadata / clarify / theme median | 4.0 / 3.4 / 3.2 s | 3.8 / 3.8 / 2.8 s | — |
| all cases median / p95 | 4.6 / 92.8 s | 4.6 / 61.9 s | 5.0 / 29.0 s |
| RAM, private (all processes) | 6.45 GB | **3.66 GB** | — |

- Quality unchanged (same 4 failed cases as the baseline).
- A detail question now spends: router 3.7 s, query embedding 0.3 s, rerank 3.0 s, reading the
  ~1,000-token prompt 16.4 s, writing the answer 9.0 s (medians). Reading the prompt is the floor for a
  4B model on this CPU (~40 tok/s).

**Classifier re-check with M2** (5 stories, [step3_cpu_classify_per_genre_limit5_m2.md](step3_cpu_classify_per_genre_limit5_m2.md)):
peak working set **4.45 GB** (was 7.69 GB with the default settings); predictions identical to step 3
and to the GPU for 5/5; latency unchanged (~30 s per full story).

## Still to do

1. ~~Final 40-case benchmark~~ — done (above).
2. ~~Classifier RAM re-check with M2~~ — done (above).
3. ~~Watch the UI stream live against the three servers~~ — done.
4. ~~Deployment plan and the Task 3 write-up~~ — written ([deployment_plan.md](deployment_plan.md), the Word documentation and the slides); the plan is not deployed.
5. Open: a load test with several users at once, a run on a server CPU, converting the gte reranker for llama.cpp
   (the CPU chatbot still uses bge), a cheaper router, reusing stored passage states (per-story cache), a shorter classifier input.

## Files

| what | where |
|---|---|
| scripts | `task3/src/1_cpu_smoke_test.py`, `2_compare_models.py`, `3_cpu_classify.py`, `4_cpu_chatbot.py`, `5_check_retrieval_backends.py`, `5b_rerank_depth.py`, `6_time_modes.py`, `7_rerank_skip.py`, `8_prune_context.py`, `run_quiet_batch.sh` |
| reports | `task3/docs/step1_…` to `step8_…`, `step4_cpu_chatbot_*.md` (one per run), `deployment_plan.md` (linked above) |
| raw results | `task3/artifacts/` (predictions, per-case results, server logs) |
| changed Task 1 code (additive; GPU behaviour unchanged) | `src/chatbot/llm.py` (llamacpp backend, streaming), `src/retrieval/search.py` (embedder override, rerank depth), `src/retrieval/rerank.py` (llamacpp reranker), `src/chatbot/chatbot.py` (embedder / rerank_depth / on_token), `src/chatbot/app.py` (modes, streaming, CPU flags) |
| new code | `src/chatbot/modes.py`, `src/chatbot/prune.py` (off by default), `src/chatbot/claude_summaries.py`, `tests/test_modes.py` |
| models (gitignored) | `task3/models/` — Qwen3.5-4B Q4_K_M (+ Q4_0, 2B variants from step 2), genre LoRA GGUF, Qwen3-Embedding-0.6B Q8_0, bge-reranker-base Q8_0 |
| runtime (gitignored) | `task3/runtime/llama-b12845/` (binaries), `task3/runtime/src-b12845/` (conversion scripts), `task3/.venv-convert/` |
