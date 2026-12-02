# Model selection — Task 1 (chatbot), Task 2 (genre classifier), Task 3 (CPU)

Decided 2026-11-26 from published benchmarks, model cards and the budget; the memory and speed of the chosen models
were then measured (VRAM section below; CPU in Task 3). Numbers still marked *estimate* are for models that were
never run.

## Decision
| Role | Model | Mode |
|---|---|---|
| Answer LLM and router (Task 1) | **Qwen/Qwen3.5-4B** | thinking off: `enable_thinking=False` in the chat template |
| Genre classifier (Task 2) | same Qwen3.5-4B base + a generative QLoRA adapter (writes the genre name, constrained to the 99 labels) | adapter on for classification only, so QA runs on the untouched base |
| Embedding (chunks, whole stories, queries) | **Qwen/Qwen3-Embedding-0.6B** | 1024-d (Matryoshka: can truncate to 512/256); instruction prefix on queries only |
| Reranker | **Alibaba-NLP/gte-reranker-modernbert-base** (bge-reranker-base until 2026-12-01) | chosen by measurement, not on paper: `task1_retrieval_eval.md`, `task1_reranker_test.md`, `task1_reranker_e2e.md`, `task1_reranker_regression.md` |
| Challengers actually measured | Qwen3.5-2B: on the CPU (Task 3), 75% of the 40 chatbot cases pass against 90% for the 4B, 1.6× faster | the embedding challengers below were not run: only Qwen3-Embedding-0.6B was measured |

## Requirements and how this choice meets them
| Requirement | How |
|---|---|
| Task 1 + Task 2 ≤ 24 GB VRAM | one 4B base shared by both tasks; **measured peak 11.34 GB on one T4** for the whole chatbot with the Task 2 adapter loaded (table below) |
| Task 2 must not degrade Task 1 | QA never runs through the adapter — no shared weights change. Measured in Task 2: adapter loaded and switched off → logits differ by 0.0, 40 / 40 answers word-for-word identical |
| Whole story must fit the LLM | longest cleaned story = 3,668 tokens; Qwen3.5-4B context = 262K |
| Chunks must never be truncated by the embedder | longest chunk input = 327 Qwen3 tokens (verified, `3_verify_chunks.py`) vs 32K limit |
| CPU deployment (Task 3) | community GGUF builds run in llama.cpp; Q4_K_M measured at 5.6–8.6 tok/s decode on older CPUs (i7-8559U / Xeon E5); Qwen3.5-2B is the drop-in fast fallback (same tokenizer and template) |
| Licence | both Apache 2.0 |

## LLM candidates
| Model | Size | Licence | Context | Verdict |
|---|---|---|---|---|
| **Qwen3.5-4B** | 4B language model + vision encoder (~5B weights) | Apache 2.0 | 262K | **chosen** — strongest model at its size (Artificial Analysis index 27, ahead of all other sub-10B models except Qwen3.5-9B); hybrid Gated DeltaNet (only 8 of 32 layers keep a KV cache) |
| Qwen3.5-9B | 9B | Apache 2.0 | 262K | best quality, but ~19 GB in bf16 leaves no room for Task 2 + embedder in 24 GB; 3.1 tok/s on the same old CPU |
| Qwen3.5-2B | 2B | Apache 2.0 | 262K | fallback if 4B misses the CPU latency target; measured on the CPU (Task 3): faster (detail question 21.8 vs 35.3 s) but 75% vs 90% of the 40 cases pass and 88% vs 100% correct routes → not adopted |
| Gemma 4 E4B | 8B total / 4.5B effective | Apache 2.0 | 128K | strong alternative; per-layer embedding tables mean all ~8B weights load in standard runtimes (*estimate*: ~16 GB bf16) |
| Phi-4-mini, Llama 3.2 3B, SmolLM3-3B | 3–3.8B | MIT / Llama / Apache | 128K | previous generation, below Qwen3.5-4B |

## Embedding candidates
| Model | Size | Licence | Max tokens | English retrieval (MTEB v2) | Verdict |
|---|---|---|---|---|---|
| **Qwen3-Embedding-0.6B** | 0.6B | Apache 2.0 | 32K | 0.618 (overall 70.47) | **chosen** — best proven small model; chunks verified with its tokenizer |
| opensearch-neural-embed-v1 | 598M | Apache 2.0 | 8K | 0.631 | challenger: best small retrieval score, but only 46% zero-shot tasks, English-only, released Nov 2026; same tokenizer (initialised from Qwen3-Embedding-0.6B) |
| EmbeddingGemma-300M (v1) | 0.3B | Gemma terms | 2K | 0.557 (overall 69.67) | lighter CPU option; chunks not yet verified with its tokenizer |
| EmbeddingGemma 2 | 270M text core | Apache 2.0 | 8K | 0.513 | rejected: weaker text retrieval than v1 (it adds image/audio) |
| bge-small-en-v1.5 | 33M | MIT | 512 | — | CPU speed baseline; chunks verified |
| all-MiniLM-L6-v2 | 23M | Apache 2.0 | 256 | 0.429 | rejected: our chunks exceed its 256-token limit |
| jina-embeddings-v5-text-small | 677M | CC BY-NC 4.0 | 32K | — | rejected: non-commercial licence |

## VRAM budget: estimate at decision time, then measured
| Component | Estimate (2026-11-26, bf16) | Measured |
|---|---|---|
| Qwen3.5-4B weights (incl. vision encoder) | ~10 GB | ~9.3 GB |
| Task 2 LoRA adapter | < 0.1 GB | included in the 11.34 GB below |
| KV cache, 8K-token context (8 attention layers × 4 KV heads × 256 dim × 2 × 2 bytes = 32 KB/token) + DeltaNet state | ~0.3 GB | included below |
| Qwen3-Embedding-0.6B | ~1.2 GB | 1.51 GB peak while indexing (fp16) |
| Reranker | ~1.2 GB (Qwen3-Reranker-0.6B) | bge-reranker-base 278M / gte-reranker-modernbert-base 149M: included below |
| **Whole chatbot**, 2× T4 (bge) | ~12–13 of 24 | **11.73 GB** (8.06 + 3.67) |
| **Whole chatbot + Task 2 adapter**, one T4 (bge) | — | **11.34 GB** |
| LLM + embedder + both rerankers in one process, one T4 | — | 11.44 / 13.4 GB (answers check / regression check) |

Measured with `torch.cuda.max_memory_allocated()`; sources: `task1_overview.md` §5,
`task2/artifacts/qa_preservation/`, `artifacts/eval/answers/` and `artifacts/eval/regression_full/` run info.
Task 2 *training* is the peak of the whole project: QLoRA (4-bit base) on Kaggle 2× T4 peaked at 9.2 GB per GPU.

## CPU (Task 3): plan at decision time and what was done
The plan was: answer metadata questions without the LLM, keep prompts short, stream answers, compare Q4_K_M /
Q8_0 and 4B / 2B, try speculative decoding. Done in Task 3 (`task3/docs/`): Q4_K_M 4B kept (Q4_0 rejected: slower
prompt reading; 2B rejected on quality), Lookup / Summarize modes with no LLM call, answer prompt cut to the best
2 chunks ± 1, streaming (first words after 25.5 s for a detail question), n-gram speculative decoding tested and
rejected (no gain). Summaries are not story cards (step 5 was paused); Claude wrote all 999 offline instead.

## Risks
- **Hallucination:** small models answer closed-book questions badly (Artificial Analysis Omniscience: 80% hallucination rate for Qwen3.5-4B). Mitigation: answer only from retrieved text, cite chunk ids, say "not in the stories" when retrieval finds nothing, and faithfulness was measured in the answers check (15.6% of the answers with gte and 14.6% with bge state a fact the passages do not support; `task1_reranker_e2e.md`).
- **New architecture:** Qwen3.5 needs recent transformers / vLLM; llama.cpp support comes via community GGUFs. Pin versions in `requirements.txt`. (Outcome: transformers runs it on the T4, slowly — no native bf16, no fast DeltaNet kernels; the official llama.cpp b12845 CPU build runs the unsloth Q4_K_M GGUF in Task 3.)
- **Task 2 approach (decided 2026-11-28, revised the same day):** generative QLoRA. The model answers the zero-shot prompt with the genre name, decoding constrained to the 99 labels. First choice was LoRA + a linear head (one forward pass, faster on CPU); switched so that training, the zero-shot baseline and evaluation share one prompt and one decoder, and the classifier is the unchanged causal LM plus an adapter. The CPU cost of decoding ≤ 7 answer tokens is small next to reading a ~1.6K-token story. 4-bit base because Kaggle T4s have 15.6 GB and no bf16.

## Sources
- Qwen3.5 small models release (Mar 2, 2026) and Artificial Analysis comparison: https://artificialanalysis.ai/articles/qwen3-5-small-models
- Qwen3.5-4B model card (architecture, thinking switch, sampling, frameworks): https://huggingface.co/Qwen/Qwen3.5-4B
- CPU decode measurements for Qwen3.5-4B / 9B: https://mustafa.net/llm-tokens-per-second-benchmarks/
- Gemma 4 model card: https://ai.google.dev/gemma/docs/core/model_card_4
- Small embedding models, MTEB snapshot of 23 Nov 2026: https://www.maximem.ai/blog/best-embedding-models-2026
- MTEB English v2 scores for Qwen3-Embedding-0.6B and EmbeddingGemma-300M: https://futureagi.com/blog/best-embedding-models-2025/
