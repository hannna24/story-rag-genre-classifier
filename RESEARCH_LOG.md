# Research log

What was explored and tried for each task, what the evidence said, and why the final approach was chosen. Every
experiment after the first baseline had its **adoption rule written down before the run**, so a result could not be
read in its favour afterwards. Each row links to the full report with the numbers, method and caveats.

**Contents:** [Task 1](#task-1--rag-chatbot) · [Task 2](#task-2--genre-classifier) ·
[Task 3](#task-3--cpu-deployment) · [Lessons](#lessons-across-the-three-tasks)

---

## Task 1 — RAG chatbot

### What was explored
| # | Question | Options tried | Evidence | Decision | Report |
|---|---|---|---|---|---|
| 1 | What is in the data? | full audit before any modelling | 999 valid stories (id 308506 is a leaked generation prompt); **99 genres, not 100**; IDs are random (ID 523 does not exist); 2 duplicate titles; 9 truncated stories; 2 stories with alternative-ending appendices | the index and the chatbot handle each case explicitly | [dataset report](task1/docs/task1_dataset_report.md) |
| 2 | How to chunk? | greedy packing (cut when full) vs **topic-shift** (cut at the biggest topic change); fixed-size and LLM-guided chunking considered | whole paragraphs, ~256 tokens, overlap ≤ 48; topic-shift puts 46.7% of sharp shifts on a boundary vs 30.2%; recall@5 equal (hybrid 0.910 vs 0.910) | **topic-shift**, with no claim that it helps retrieval | [chunking decisions](task1/docs/task1_chunking_decisions.md), [report](task1/docs/task1_chunking_report.md) |
| 3 | Which models? | LLMs: Qwen3.5-4B / 9B / 2B, Gemma 4 E4B, Phi-4-mini, Llama 3.2 3B, SmolLM3-3B; embedders: Qwen3-Embedding-0.6B, EmbeddingGemma, bge-small, MiniLM, others | 9B ~19 GB leaves no room in 24 GB; MiniLM's 256-token limit is below our chunks; 4B strongest at its size | **Qwen3.5-4B** (thinking off) + **Qwen3-Embedding-0.6B** | [model selection](task1/docs/model_selection.md) |
| 4 | Which search? | keyword (BM25), dense, hybrid (RRF) | recall@5 on 170 questions: 0.876 / 0.765 / **0.894** | **hybrid**; proper names make BM25 essential in these formulaic stories | [retrieval eval](task1/docs/task1_retrieval_eval.md) |
| 5 | Add a reranker? | none, Qwen3-Reranker-0.6B, bge-reranker-base | recall@5 0.894 / 0.947 / **0.953**; 76 / 1,913 / 306 ms | **bge** (Qwen3 as accurate but 6× slower) | [retrieval eval](task1/docs/task1_retrieval_eval.md) |
| 6 | Wider candidate pool? | 30 + 30 / 50 + 50 / 100 + 100 per search | recall@5 0.894 / 0.882 / 0.888 | keep **30 + 30** | [retrieval eval](task1/docs/task1_retrieval_eval.md) |
| 7 | How to route questions? | rule router vs LLM router (JSON, every extracted id / title / name checked in SQLite) | LLM handles paraphrased and follow-up questions that the rules miss | **LLM router only**; the rule router is kept as the evaluation baseline | [chatbot](task1/docs/task1_chatbot.md) |
| 8 | Story cards (LLM summary per story) for theme search? | generate with Qwen3.5-4B on a T4 | 8 stories took 8.6 min (~16 h for 999: the T4 has no bf16) | paused; theme search uses whole-story vectors | [chatbot](task1/docs/task1_chatbot.md) |
| 9 | Are the eval questions too easy? | new set: reworded and no-name versions of the same questions, plus 40 false-premise ones | recall@5 with bge: 0.98 original → **0.57 reworded → 0.36 no-name** | the real weakness found; drove the next experiments | [hard questions](task1/docs/task1_hard_questions.md) |
| 10 | Find the story first, then the passage? | rank the 999 stories, rerank only the top-3 stories' chunks | no-name 0.36 → 0.38 (rule needed +10), original 0.98 → 0.85 | **rejected**; showed the gold passage is among the candidates 93% of the time, so **the reranker is the bottleneck** | [story-level search](task1/docs/task1_story_level_search.md) |
| 11 | A stronger reranker? | Qwen3-Reranker-0.6B, bge-reranker-v2-m3, **gte-reranker-modernbert-base** | gte: reworded 0.57 → 0.77, no-name 0.36 → 0.74 (p < 0.0001), original unchanged; **confirmed on 45 new paired items** (no-name 0.29 → 0.67) | gte passes the retrieval rule | [reranker test](task1/docs/task1_reranker_test.md) |
| 12 | Does better retrieval give better answers? | full chatbot with bge vs gte, answers graded blind | correct answers on hard questions **50% → 77%**, wrong answers 17 vs 17; but regression cases 36 vs 38 of 40 (rule needed 37) | rule missed by one case → back to bge for a few hours, until a larger check on 290 cases (next row) | [answers check](task1/docs/task1_reranker_e2e.md) |
| 13 | Is the regression real? | 290 regression cases, both rerankers, scored by the cases' own checks | **267 vs 267**; no-answer cases 7 vs 6 failures (allowed +2) | **gte becomes the reranker** | [regression check](task1/docs/task1_reranker_regression.md) |
| 14 | An adaptive weighted fusion search (no reranker)? | tested on our questions | story hit@1 on hard questions 54% vs 84% for our pipeline | **rejected** | [adaptive fusion](task1/docs/task1_adaptive_fusion.md) |
| 15 | Give the reranker more passages (story expansion)? | add all chunks of gte's best 3 stories | recall@5 on hard questions 76% → 82% (passes), but the passage in the LLM's prompt stays 84% → 84% | **passes the retrieval rule, not adopted** (no gain where it matters) | [story expansion](task1/docs/task1_story_expansion.md) |

### Why the final approach
Route every question with the LLM and check what it extracts against SQLite (ID / title / genre questions never
touch vectors). Search detail questions with hybrid BM25 + dense, rerank with **gte**, then give the LLM the best
chunks with ± 1 neighbour. Hybrid search was chosen because names matter. gte was chosen because, on the hard
questions, it was the single change that moved both retrieval (+29 points) and correct answers (+26 points), without
losing any regression cases. The ideas that changed how candidates are found (story-first search, adaptive weighting, story expansion) were rejected or not adopted by their own rules. Result: 267 of
290 end-to-end cases pass. Peak VRAM is 11.49 GB for the chatbot as shipped and 11.34 GB with the Task 2 adapter loaded, of the 24 GB budget.
Overview: [task1_overview.md](task1/docs/task1_overview.md).

---

## Task 2 — genre classifier

### What was explored
| # | Question | Options tried | Evidence | Decision |
|---|---|---|---|---|
| 1 | One model or two? | a separate small classifier vs **an adapter on the Task 1 LLM** | the brief prefers one model; the adapter adds 130 MB | **one base + LoRA adapter** |
| 2 | How to protect Task 1? | full fine-tuning, merged LoRA, rehearsal with QA data, **adapter switched off for chat** | adapter loaded and off: logit difference **0.0**, 40 / 40 answers word-for-word identical | **adapter off for chat** (proven by measurement, not assumed) |
| 3 | Classifier form? | LoRA + linear head (first choice) vs **generative** (the model writes the label) | generative shares one prompt and decoder with zero-shot, so before/after differs only in the weights | **generative**, decoding constrained to the 99 names |
| 4 | Fine-tuning method? | LoRA on a bf16 base vs **QLoRA** (4-bit base) | T4 has no bf16 and 15.6 GB; 4-bit leaves room for full stories (≤ 4,068 tokens) | **QLoRA** r 16 |
| 5 | Baseline? | zero-shot with the same prompt; TF-IDF + logistic regression | validation: zero-shot 0.41, TF-IDF 0.65 (top 3 0.86, 2 ms per story; 5-fold cross-validation 0.54 ± 0.03); test: zero-shot 0.420 | reference points |
| 6 | Faster attention kernels? | flash-linear-attention | 6.50 vs 6.11 s/story on T4 (no gain) | not used |
| 7 | How many epochs? | 1 / 2 / 3, validation scored after each | validation 0.610 / 0.720 / **0.750**; epoch 3 adds 3 points, inside the noise of a 100-story validation set | **epoch 3**; **test 0.715** (95% interval 0.65 to 0.77), macro F1 0.686 |
| 8 | Paragraph-window augmentation? | +790 windows of ~768 tokens | validation 0.760 (rule ≥ 0.77); informational test 0.675 | **not adopted** |
| 9 | Train on generated stories? | +333 stories written from the dataset's own prompt | best validation 0.770 (rule ≥ 0.80) | **rejected** |
| 10 | Score all 99 genres, calibrate, average models? | 4 models | best 0.770 (rule ≥ 0.80) | **rejected**; the right genre is in the top 3 for ~90% of stories |
| 11 | How sure is 0.715, and what limits it? | confidence intervals; error analysis | most errors are between overlapping labels (Comedy / Satire → Humor, Technological Thriller → Techno-Thriller) | the ceiling is the label set, not the model |

### Why the final approach
A generative QLoRA adapter on the same Qwen3.5-4B that Task 1 uses. It is switched on only to classify, so Task 1 is
measurably untouched. Both tasks together peak at 11.34 GB on one T4. Accuracy rose from 0.420 to 0.715. All three
later ideas fell short of rules fixed in advance, and the error analysis shows why: the remaining errors are mostly
between near-synonym labels. Full report: [task2_report.md](task2/docs/task2_report.md).

---

## Task 3 — CPU deployment

### What was explored
| # | Question | Options tried | Evidence | Decision | Report |
|---|---|---|---|---|---|
| 1 | Runtime? | llama-cpp-python vs **llama.cpp `llama-server`** | Python wheels not confirmed for the Qwen3.5 architecture; HTTP server = the deployment shape | **llama-server** (b12845, CPU build) | [smoke test](task3/docs/step1_cpu_smoke_test.md) |
| 2 | Which quantization / model size? | 4B Q4_K_M, 4B Q4_0, 2B Q4_K_M, 2B Q4_0 | prefill / decode 43 / 4.6, 30 / 6.1, 117 / 13.0, 69 / 11.5 tok/s; perplexity 3.30 / 3.34 / 4.17 / 4.30 | Q4_0 rejected (slower prefill); 2B left to the QA test | [compare models](task3/docs/step2_compare_models.md) |
| 3 | 2B for the chatbot? | 40 cases | 75% pass vs 90% for 4B; 21.8 vs 35.3 s | **4B kept** | [2B run](task3/docs/step4_cpu_chatbot_2b.md) |
| 4 | Classifier on CPU? | adapter converted to GGUF, one server for both tasks (adapter scale 0 for chat) | accuracy 0.768 vs GPU 0.747 on the same 99 stories, 94 / 99 identical; median 34 s | adopted | [classify](task3/docs/step3_cpu_classify_per_genre.md) |
| 5 | Laptop ran out of RAM | torch embedder + reranker vs **llama.cpp Q8_0 servers** | cosine 0.9992, rerank Spearman 0.9988; app memory 4.32 → 1.28 GB | **llama.cpp for all three models** | [progress log](task3/docs/task3_progress_log.md) |
| 6 | Rerank fewer candidates? | depth 0 / 5 / 10 / 15 / 20 / 30 | recall@5 0.894 → 0.953 at 20 (~5.8 s) | **depth 20** | [rerank depth](task3/docs/step5b_rerank_depth.md) |
| 7 | Smaller answer prompt? | top 4 or 2 chunks, with or without neighbours | top 2 ± 1: 18 / 21 pass (best), median 47.8 → 33.6 s | **top 2 ± 1** on CPU | [answer context](task3/docs/step5c_answer_context.md) |
| 8 | Streaming? | streamed vs not | answers identical 21 / 21; first words at 26.5 s vs full answer 33.6 s | adopted | [streaming](task3/docs/step5d_streaming.md) |
| 9 | Server memory? | default vs `--cache-ram 0` (+ fewer checkpoints) | LLM private memory 5.35 → 2.63 GB, same pass rate | adopted; whole system ≈ 3.7 GB | [memory](task3/docs/step5e_llm_memory.md) |
| 10 | No-LLM routes for exact lookups | Lookup mode (SQLite only) | 0.03–10 ms | adopted | [modes timing](task3/docs/step5f_modes_timing.md) |
| 11 | Summaries are slow (35–144 s) | write all 999 once offline, audit 30 | summary 0.6 s; audit 26 faithful / 4 minor / 0 major | adopted | [offline summaries](task3/docs/step6_offline_summaries.md) |
| 12 | Speculative decoding (n-gram, no draft model)? | two settings, re-tested on a quiet laptop | decode 4.69–5.76 vs 4.97–5.32 tok/s (within noise) | **not adopted** | [quiet re-test](task3/docs/step4_cpu_chatbot_q_ng36.md), [progress log](task3/docs/task3_progress_log.md) |
| 13 | Skip the reranker when hybrid is confident? | margin rules, offline | best rule saves ~1.6 s for −2 points recall@5 | **not adopted** | [rerank skip](task3/docs/step7_rerank_skip.md) |
| 14 | Prune the context to the best sentences? | top-12 / top-8 sentences | saves up to ~7 s but loses 1–2 of 21 questions | **not adopted** | [prune context](task3/docs/step8_prune_context.md), [top 8 on 21 cases](task3/docs/step4_cpu_chatbot_q_prune8.md) |
| 15 | Weight pruning, distillation | considered | no sparse kernels in llama.cpp; both need GPU retraining incl. the adapter | skipped; distillation not planned (a TF-IDF reference scored 0.65 against the adapter's 0.75) | [progress log](task3/docs/task3_progress_log.md) |
| 16 | How would it be deployed in production? | one machine vs copies of the three-server stack behind a load balancer | about 100 detail questions an hour per machine is arithmetic (3,600 s ÷ 35.3 s); no load test; only one laptop measured | **recommended plan, not deployed** | [deployment plan](task3/docs/deployment_plan.md) |

### Why the final approach
One `llama-server` runs the 4B Q4_K_M with the genre adapter, next to Q8_0 servers for the embedder and the
reranker. Accuracy was kept wherever an option traded it for speed. The 2B, pruning and reranker skipping were
rejected for that reason. The speed came from options that keep the answer the same or measurably as good:
- rerank depth 20
- a 2-chunk prompt
- prompt caching
- streaming
- no-LLM lookups
- offline summaries

Result: 90% of the 40 cases pass (GPU 95%). A detail question has a median of 35.3 s (47.8 s before), with first words
after 25.5 s. The whole system uses ≈ 3.7 GB of RAM. Full log:
[task3_progress_log.md](task3/docs/task3_progress_log.md).

---

## Lessons across the three tasks
- **Fix the rule before the run.** Nine ideas across the three tasks looked promising and were rejected or not adopted
  under rules written in advance. One
  (story expansion) passed its retrieval rule and was still not adopted, because it did not help the answers.
- **Make the test hard enough to show a difference.** The 170 original questions said retrieval was solved (0.953).
  The reworded and no-name questions showed it was not (0.36). Those questions found the real bottleneck, the
  reranker.
- **A safeguard needs enough cases.** On 40 cases, gte looked worse by 2. On 290 cases it was equal (267 vs 267).
- **Measure instead of assuming.** Two examples: Task 1 being preserved under the Task 2 adapter (a logit difference of
  0.0), and the VRAM (11.34 / 11.49 GB measured, not estimated).
