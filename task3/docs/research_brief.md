# Research brief — making a story RAG chatbot + genre classifier fast on a laptop CPU

A self-contained summary of the project, the data, what has been built, what is measured, and where
the time still goes — written to guide further research (Google, papers, GitHub issues). Each
bottleneck ends with search terms.

---

## 1. The assignment

A technical assessment with three tasks on one dataset:

1. **RAG chatbot** that answers any question about any of the stories (plot, characters, setting,
   themes, story id, title, genre), only from the story text.
2. **Genre classifier** (99 classes), preferably the **same LLM** as the chatbot, without degrading
   the chatbot's answers (needs before/after evidence).
3. **CPU deployment with low latency**: both tasks on CPU, measured latency, deployment plan, and a
   discussion of optimizations (quantization, pruning, distillation, inference tricks), accuracy vs
   speed, and the theoretical speed limit.

Constraint for tasks 1 + 2 on GPU: ≤ 24 GB VRAM together.

## 2. The dataset

`FareedKhan/1k_stories_100_genre` (Hugging Face): 1,000 rows, columns id / title / genre / story.
LLM-generated short stories.

- **999 real stories** — one row (id 308506) is the leaked generation prompt, not a story.
- **99 genres, not 100** (one genre appears in two slots: "Historical Adventure" has 20 stories, every
  other genre 10). Many genres are near-synonyms (Comedy / Satire / Humor; Family Drama / Domestic
  Fiction; Technological Thriller / Techno-Thriller; Space Opera / Space Exploration …).
- Two populations: rows 0–899 are full stories (median ~1,190 tokens, max ~3,670); rows 900–999 are
  flash fiction (125–285 tokens).
- Formulaic style (same structure, heroes / villains / twist ending); **proper names are what tell
  stories apart** — keyword search (BM25) matters as much as embeddings.
- Ids are random numbers (1,328–998,783), not row numbers. Two titles are shared by two different
  stories. 9 stories end mid-sentence; 2 stories append alternative endings.

## 3. The system as built

**Models**
- LLM: **Qwen3.5-4B** (2026, hybrid architecture: Gated DeltaNet linear-attention layers + some full
  attention layers; Apache 2.0). Thinking mode off. On CPU: GGUF **Q4_K_M** (2.55 GB) in llama.cpp.
- Genre classifier: a **QLoRA adapter** (r 16) on the same Qwen3.5-4B; the model writes the genre
  name, decoding constrained to the 99 labels. Test accuracy 0.715 (GPU, 200 stories), zero-shot 0.42.
- Embedder: **Qwen3-Embedding-0.6B** (on CPU: Q8_0 GGUF). Reranker: **bge-reranker-base** (278M,
  XLM-RoBERTa cross-encoder; on CPU: Q8_0 GGUF).

**Index**: 7,037 chunks (~256 tokens, paragraph-aligned, never cutting a sentence, 1–2 sentence
overlap; title / genre / section header embedded with each chunk), story-level vectors, SQLite metadata
+ named entities, BM25 index.

**Chatbot pipeline (Chat mode)**
1. **LLM router** (one LLM call, JSON out): decides metadata / clarify / story / theme / detail, extracts
   ids, titles, genre, names; everything it extracts is checked against SQLite.
2. Detail questions: hybrid search (BM25 top 30 + dense top 30, reciprocal rank fusion) → **rerank the
   top 20** with the cross-encoder → take the top 2 chunks + 1 neighbour chunk each side → LLM answer
   (max 200 tokens, streamed).
3. Other routes: SQLite answers (metadata), clarification (ambiguous names), story vectors (themes),
   whole story to the LLM (summaries).

**UI modes (Task 3)**: Chat (pipeline above), **Lookup** (SQLite only, no model: id / genre / title),
**Summarize** (story from SQLite → LLM → summary cached in SQLite).

**CPU serving**: three `llama-server` processes (LLM; embedder; reranker), Python app (no torch) on
top; the LLM server has 2 slots (router and answer keep their own cached prompt prefix), the genre
adapter loaded at scale 0 and switched on per classification request; host prompt cache off
(`--cache-ram 0`), 8 state checkpoints per slot, 6,144-token context per slot.

## 4. Hardware and measurement method

- Laptop: **Intel Core i7-1065G7** (Ice Lake, 4 cores / 8 threads, 1.3 GHz base, AVX-512 incl. VNNI,
  no AMX), **15.8 GB RAM** (LPDDR4x), Windows 11. llama.cpp b12845, official Windows CPU build.
- One request at a time; warm-up first; median and p95; AC power recorded (a battery / power-limit phase
  made one run 3–4× slower).
- Quality: 40 end-to-end chatbot cases with automatic scoring (route, answer, key facts, refusals);
  170 retrieval questions (recall@k, MRR); 99 / 200 test stories for the classifier.

## 5. Where we are (measured)

| | value |
|---|---|
| LLM prefill (reading the prompt) | ~40 tok/s (8 threads); 20 tok/s at 1 thread |
| LLM decode (writing) | ~5 tok/s, flat from 2 to 8 threads (memory-bandwidth bound) |
| Qwen3.5-2B Q4_K_M, for comparison | prefill 117 tok/s, decode 13 tok/s, but perplexity 4.17 vs 3.30 |
| Chatbot pass rate (40 cases) | CPU 90% vs GPU 95% (routes 100% both) |
| Detail question, median / p95 total | 35.3 / 68.9 s |
| Detail question, time to first word (streamed) | 25.5 s median / 33.7 s p95 |
| — of which | router 3.7 s · query embedding 0.3 s · rerank 3.0 s · answer prefill 16.4 s (≈1,030-token prompt, 208 cached) · decode 9.0 s (~50 tokens) |
| Metadata / clarify / theme questions | 3–4 s (almost all the router call) |
| Lookup mode | 0.03–10 ms |
| Summarize, first request | 35 s (194-token story) … 144 s (3,630-token story); cached repeats 0 s |
| Genre classification | 34 s median per story (prefill of ~1,700 tokens); accuracy CPU 0.768 vs GPU 0.747 on the same 99 stories, 94/99 identical |
| Retrieval recall@5 (85 questions) | no reranker 0.894 · rerank top 10 0.929 · top 20 0.953 · top 30 0.976 |
| Reranker cost | ~0.29 s per ~300-token passage |
| RAM, whole system | ~3.7 GB private (was > 10 GB before the fixes) |
| Cold start | ~170 s until the first requests are fast (weights paged in from disk) |

Already done: Q4_K_M quantization (Q4_0 tested: slower prefill), Q8_0 embedder / reranker in llama.cpp,
one model for both tasks, prefix caching with checkpoints, rerank depth 20, smaller answer context,
streaming, memory flags, Lookup / Summarize modes with a summary cache.
Decided not to do (for now): smaller LLM (2B), pruning, distillation, removing the LLM router from Chat.

---

## 6. Open problems — with search terms

### P1. Prompt reading (prefill) is the biggest cost — ~40 tok/s for a 4B model on a 4-core CPU
Hits the answer (16 s), the classifier (34 s per story), and summaries (up to 112 s).
Prefill is compute-bound (≈ 2 × parameters FLOPs per token), so it needs faster matrix kernels, fewer
tokens, or reusing already-computed prompt states.
- *Faster CPU kernels:* llama.cpp AVX-512 VNNI kernels, CPU repacking ("CPU_REPACK", Q4_0_8_8), T-MAC
  (lookup-table low-bit GEMM), Intel AMX (only newer Xeons), OpenVINO GenAI, ONNX Runtime GenAI,
  IPEX-LLM, llamafile tinyBLAS.
  Search: `llama.cpp prompt processing speed AVX512 VNNI`, `T-MAC low-bit LLM CPU lookup table`,
  `OpenVINO Qwen3.5 GGUF CPU`, `llamafile tinyBLAS prefill CPU`, `IPEX-LLM CPU Qwen`.
- *Fewer prompt tokens:* prompt / context compression for RAG.
  Search: `LLMLingua`, `LongLLMLingua RAG compression`, `RECOMP compress retrieved documents`,
  `selective context`, `extractive context compression RAG sentence selection`.
- *Reuse precomputed states of the passages / stories* (each story or chunk is fixed, so its processed
  state could be computed once and stored). Our model's recurrent (DeltaNet) layers make this harder than
  for plain transformers.
  Search: `TurboRAG precomputed KV cache chunks`, `CacheBlend RAG KV cache reuse`, `RAGCache`,
  `prompt cache modular attention reuse`, `KV cache reuse hybrid linear attention model`,
  `llama.cpp save load slot state`, `Gated DeltaNet state caching`.
- *Classifier-specific:* read only part of the story; early exit; classify from hidden states in one
  pass instead of generating.
  Search: `LLM text classification truncation first tokens accuracy`, `early exit LLM classification`,
  `LLM hidden state linear probe classification`, `label scoring single forward pass constrained decoding`.

### P2. Writing (decode) is bandwidth-bound — ~5 tok/s
Every generated token reads the whole 2.55 GB model. Answers are short (~50 tokens ≈ 9 s), but it
adds up, and the router writes ~16 tokens (≈ 2.8 s) every question.
Theoretical limit: tokens/s ≤ memory bandwidth ÷ bytes read per token.
- *Speculative decoding* (a cheap guess, verified in one pass). RAG answers copy words from the
  retrieved passages, so **prompt-lookup / n-gram drafting** (no draft model) looks promising; Qwen3.5
  also has multi-token-prediction (MTP) variants.
  Search: `prompt lookup decoding`, `REST retrieval-based speculative decoding`, `lookahead decoding`,
  `EAGLE speculative decoding CPU`, `llama.cpp speculative decoding draft model CPU speedup`,
  `llama.cpp ngram speculative`, `Qwen3.5 MTP multi-token prediction llama.cpp`.
- *Fewer bits per weight* (less to read per token): 3-bit / 2-bit / ternary, quality trade-off.
  Search: `IQ3_XXS IQ4_XS quality vs Q4_K_M`, `llama.cpp quantization perplexity KL divergence comparison`,
  `BitNet b1.58 CPU inference`, `QTIP / AQLM 2-bit CPU`.
- *Memory bandwidth facts:* Search: `LLM decode memory bandwidth bound roofline CPU`,
  `tokens per second memory bandwidth formula`.

### P3. The LLM router costs ~3.7 s on every Chat question
It is one extra LLM call (866-token prompt, 843 cached; ~16 output tokens). It also does useful work
(scoping by id / title, ambiguity, follow-ups, refusals), so it was kept.
- *Cheaper routing:* small trained intent classifier or embedding similarity router; constrained /
  shorter JSON output; merge routing and answering into one call.
  Search: `semantic router embeddings intent classification RAG`, `query routing RAG small classifier`,
  `adaptive RAG query complexity classifier`, `GBNF JSON grammar llama.cpp structured output speed`,
  `single-call routing and answering LLM`.

### P4. Reranking costs ~0.29 s per passage (cross-encoder, 278M)
Top 20 → 5.8 s; recall@5 0.953 (top 30: 0.976; none: 0.894).
- *Cheaper rerankers or late interaction:* smaller cross-encoders, ColBERT-style late interaction
  (passage token vectors precomputed, only the query is encoded at run time), distilled rerankers,
  ONNX / OpenVINO int8 BERT on CPU, token pruning of passages.
  Search: `ColBERTv2 PLAID CPU latency`, `late interaction reranking precomputed`,
  `FlashRank CPU reranker`, `ms-marco-MiniLM-L-6 cross-encoder speed accuracy`,
  `jina-reranker tiny turbo`, `bge-reranker-v2-m3 vs bge-reranker-base`,
  `cross-encoder distillation small reranker`, `OpenVINO BERT int8 CPU latency`.
- *Rerank less often:* skip the reranker when the hybrid top result is confident.
  Search: `adaptive reranking confidence threshold`, `query performance prediction skip reranking`.

### P5. Cold start ~170 s
The first requests read the model weights from disk (memory-mapped file).
Search: `llama.cpp mlock warmup`, `mmap vs load into RAM llama.cpp`, `Windows large pages llama.cpp`.

### P6. Quality cost of 4-bit on routing
2 of 3 CPU-only failures were routing decisions (a follow-up lost its story; "Who wrote these
stories?" not refused). Small sample (40 cases).
Search: `quantization effect on instruction following JSON`, `importance matrix imatrix quantization
quality`, `Q4_K_M vs Q5_K_M vs Q6_K quality small models`.

### P7. Serving / scaling on CPU (for the deployment plan)
One request at a time today. Questions: how many parallel users per CPU box, thread allocation across
three servers, batching on CPU, NUMA.
Search: `llama.cpp server parallel slots continuous batching CPU throughput`,
`CPU LLM serving throughput vs latency threads`, `llama.cpp thread pinning NUMA`,
`deploy llama.cpp docker production health check`.

### P8. Things set aside for now (in case the research says they pay off)
- Smaller LLM (Qwen3.5-2B: 2.6× faster, weaker; the genre adapter would need retraining).
- Pruning / distillation (structured pruning needs retraining; a distilled small genre classifier could
  answer in milliseconds).
- Precomputing all 999 summaries (~1–2 h on a GPU) so Summarize never calls the LLM.
Search: `Minitron pruning distillation small LLM`, `Sheared LLaMA structured pruning`,
`distill LLM classifier into small encoder`, `knowledge distillation text classification few examples`.

---

## 7. Useful framing questions for the research
1. What is the fastest CPU runtime for a Qwen3.5 (Gated DeltaNet hybrid) GGUF today, for *prefill*?
2. Can precomputed states for fixed passages be reused with a hybrid linear-attention model?
3. Does prompt-lookup / n-gram speculative decoding speed up short extractive RAG answers on CPU?
4. Which reranker gives the best recall@5 per millisecond on CPU, for ~300-token passages?
5. How much of the 1,030-token answer prompt can be removed (compression / sentence selection) without
   losing facts?
6. What is the realistic floor: memory bandwidth of this laptop ÷ 2.55 GB per token for decode, and
   FLOPs ÷ achievable GFLOPS for prefill?
