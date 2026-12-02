# Task 1 — Retrieval evaluation (step 7)

Measured 2026-11-26 on Colab, Tesla T4 (15 GB), torch + transformers + sentence-transformers current on that date.
Scripts: `src/eval/make_questions.py`, `src/eval/eval_retrieval.py`, `src/eval/diagnose_dense.py`, `src/retrieval/search.py`, `src/retrieval/rerank.py`.
Indexes: `artifacts/index_shift` (7,037 chunks), `artifacts/index_greedy` (6,643 chunks), both embedded with Qwen3-Embedding-0.6B (1024-d, fp16).

## How retrieval is scored
- **Questions.** Qwen3.5-4B (thinking off) read 200 paragraphs (seed 42, stratified over full story / flash fiction and opening / middle / closing) and wrote one question per paragraph (`artifacts/eval/questions_llm.jsonl`). 30 of the 200 outputs were statements, not questions; they are removed in `questions_llm_clean.jsonl` (170 questions). The generator now drops these itself.
- **Hit.** A retrieved chunk is correct when it is from the right story **and its paragraph range covers the question's gold paragraph**. Questions point at a paragraph, not a chunk id, so shift and greedy chunks — which cut the same stories differently — are scored against the same answer key.
- **recall@5** = share of questions with a correct chunk in the top 5 (the chatbot reads the top few). One question = 0.005 on 200, 0.006 on 170; differences of 1–2 questions are noise.

## Results

### 1. Chunk set and search mode — 200 questions (`questions_llm.jsonl`)
| Search | Shift recall@5 | Greedy recall@5 | Median latency (T4) |
|---|---|---|---|
| Keyword (BM25) | 0.895 | 0.885 | 1.5 ms |
| Dense (Qwen3-Embedding-0.6B) | 0.785 | 0.785 | 74 ms |
| **Hybrid (RRF, 30 + 30)** | **0.910** | **0.910** | 75 ms |

- **Shift vs greedy: a tie.** 0–2 questions apart in every mode. Topic-shift cut placement (46.7% vs 30.2% of sharp shifts on a boundary, step 2) does not translate into better retrieval here. Shift stays the default (already built, no loss); the write-up must not claim it helps.
- **Keyword beats dense.** The stories share their phrasing; proper names are what separate them, and BM25 matches names exactly. Dense still adds something: hybrid > keyword.
- Dense latency is almost all query embedding (one 0.6B forward pass); on CPU this is the part to watch (Task 3).

### 2. Why dense ranks low — `diagnose_dense.py`, 170 clean questions, shift
| Check | Result | Reading |
|---|---|---|
| Spread | different-story chunks mean cosine 0.346, same-story 0.651, separation 0.305 | the space is not collapsed |
| Rank curve | recall @1 0.494 · @5 0.765 · @10 0.841 · @20 0.894 · @50 0.953 · @100 0.965 | the right chunk is **found** (95% in top 50) but **ranked low**; 6 of 170 never found |
| Query instruction | recall@5 0.765 with it, 0.747 without | keep the instruction |
| Header | chunk vector vs its body 0.923, vs its header 0.491 | the Title/Genre header does not dominate |

No bug: the model is used correctly. The problem is ranking, which is what a reranker fixes.
(The diagnosis report file was not kept; these numbers are from its printed output.)

### 3. Fixing the ranking — 170 clean questions, shift
| Mode | recall@5 | MRR@10 | Median latency (T4) |
|---|---|---|---|
| Keyword | 0.876 | 0.757 | 1 ms |
| Hybrid, 30 + 30 candidates | 0.894 | 0.768 | 76 ms |
| Hybrid, 50 + 50 | 0.882 | 0.766 | 74 ms |
| Hybrid, 100 + 100 | 0.888 | 0.765 | 75 ms |
| Hybrid 30 + 30 → Qwen3-Reranker-0.6B | 0.947 | 0.827 | 1,913 ms |
| **Hybrid 30 + 30 → bge-reranker-base** | **0.953** | **0.828** | **306 ms** |

- **A wider fusion pool does not help** (−1 to −2 questions): RRF only sees ranks, so a chunk dense ranks 40th adds ~1/100 to its score and stays out of the top 5.
- **A reranker does**: +10 questions (0.894 → 0.953). The cross-encoder reads question and passage together instead of comparing two separately made vectors.
- **bge-reranker-base chosen over Qwen3-Reranker-0.6B**: equal accuracy (1 question apart), 6× faster, half the parameters (278M vs 600M). Reranker input is `embed_text` (title / genre / section header + chunk), ~56 candidates per question.
- **CPU cost:** 306 ms on a T4 for ~56 passages is several times slower on a CPU; the CPU latency and a smaller pool are measured in Task 3.

### 4. Lexical vs paraphrased questions (keyword only, shift)
| Split | Questions | Keyword recall@5 |
|---|---|---|
| Lexical (question reuses the paragraph's words) | 158 | 0.899 |
| Paraphrased | 12 | 0.583 |

Keyword search collapses when the wording changes — the reason dense vectors stay in the pipeline. 12 questions is far too few to quote a number (one question = 8 points); reworded and no-name versions of the same questions were tested later (`task1_hard_questions.md`: keyword recall@5 0.93 original, 0.31 reworded, 0.23 no name on 61 paired items).

## GPU measurements (evidence for the 24 GB budget)
| Component | Measured on T4 |
|---|---|
| Qwen3-Embedding-0.6B, fp16, embedding 7,037 chunks (batch 32) + 999 whole stories (batch 2) | peak **1.51 GB**; 139 s chunks + 161 s stories |
| Qwen3.5-4B, bf16 weights (incl. vision encoder) | **~9.3 GB** (8 long stories per batch did not fit in 15 GB; 4 with automatic splitting did) |
| Qwen3.5-4B story cards (step 5) | 8 stories in 8.6 min → ~16 h for 999 on a T4 (no native bf16, no fast DeltaNet kernels). Paused; not redone (Claude wrote the 999 summaries instead, see `task1_overview.md`) |
| Whole stories through the embedder at batch 32 | out of memory on 15 GB → batch 2 |
| **Full chatbot** — Qwen3.5-4B bf16 + Qwen3-Embedding-0.6B + bge-reranker-base, 4 questions of ~2k prompt tokens (Kaggle, 2× T4, model split across both) | peak **8.03 + 3.64 = 11.68 GB**; LLM 7.5–20 s per answer, search + rerank 0.1–0.3 s (first call 11.6 s incl. model load) |

**JAX caveat.** `bm25s` imports JAX when it is installed (Colab, Kaggle) and JAX reserves ~75% of GPU 0. That caused every unexplained out-of-memory above ("14 GB in use, 3 GB by PyTorch"). `search.py` and `6_build_indexes.py` now pin JAX to the CPU before importing bm25s.

## Decisions
1. Chatbot retrieval for detail questions: **hybrid (BM25 + Qwen3-Embedding, RRF, 30 + 30) → bge-reranker-base**, top 5 to the LLM. (The decision at the time of these 170 questions. Since 2026-12-01 the reranker is gte-reranker-modernbert-base and the LLM reads the best 4 chunks ± 1 neighbour; see `task1_reranker_test.md`.)
2. Chunk set: **shift** (tie with greedy on retrieval; kept as built).
3. Fusion pool: **30 per method** (wider measured, no gain).
4. Measured later: reworded and no-name questions (`task1_hard_questions.md`) and the CPU latency of embedder and reranker (Task 3). Not done: story cards (see the overview).
