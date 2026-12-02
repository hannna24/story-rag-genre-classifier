# Task 3 · step 3 — genre classifier on CPU (Qwen3.5-4B Q4_K_M + genre LoRA, llama.cpp)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz — 8 threads, 15.8 GB RAM; llama.cpp llama-b12845; wall time 3557 s
- Stories: 99 TEST stories (per_genre); full story text, no truncation; same prompt and label-constrained greedy decoding as the GPU evaluation

## Accuracy — CPU vs GPU on the same stories (paired)

| | CPU (Q4_K_M base + f16 LoRA) | GPU (bf16 base + LoRA, Task 2) |
|---|---|---|
| Accuracy | 0.768 | 0.747 |
| Macro precision | 0.685 | 0.663 |
| Macro recall | 0.768 | 0.747 |
| Macro F1 | 0.710 | 0.689 |

Prediction agreement CPU = GPU: **94/99 (94.9%)**. Only CPU right: 2; only GPU right: 0. Prompt token count equal to the GPU's for 99/99 stories (identical prompt check).

## Latency (seconds per story, sequential, one request at a time)

| | median | p95 | max | mean |
|---|---|---|---|---|
| Wall time | 34.2 | 58.7 | 96.2 | 35.8 |
| Prompt tokens | 1671 | 2780 | 4105 | 1707 |

Prefill speed median 40.1 tok/s; tokens served from the prompt cache: median 403; server peak working set 7.69 GB (load 10.31 s).

- full: 90 stories, accuracy CPU 0.778 / GPU 0.756, median 35.5 s
- flash: 9 stories, accuracy CPU 0.667 / GPU 0.667, median 6.5 s

## Stories where CPU and GPU disagree

| story | gold | CPU | GPU |
|---|---|---|---|
| 185870 | Magical Realism | Fairy Tale | Dreamlike |
| 439674 | Mythology | Folklore | Mystery |
| 780246 | Soft Science Fiction | Space Opera | Space Exploration |
| 421511 | Space Opera | Space Opera | Space Thriller |
| 619094 | Supernatural Drama | Supernatural Drama | Urban Fantasy |

## What this tells us (written after the run)
- **No accuracy lost on CPU.** On the same 99 stories the CPU deployment (4-bit Q4_K_M base + f16 adapter) scores 0.768 vs the GPU's 0.747 (bf16 base). The 2-point difference is 2 stories (only CPU right: 2, only GPU right: 0) — noise, not an improvement: with 99 paired stories, a 2–0 split is far from significant. What the run shows is **94.9% identical predictions**; the 5 disagreements are all between near-neighbour genres.
- **The adapter transfers across quantizations.** It was trained on an NF4 (bitsandbytes) base, evaluated on GPU on a bf16 base, and here runs on a Q4_K_M base; all three give practically the same classifier.
- **The prompt is provably the same**: 99/99 prompt token counts equal the GPU's.
- **Latency is the problem: median 34 s per story** (p95 59 s, max 96 s for a 4.1K-token story) — reading the story is 98% of it (prefill ~40 tok/s; decoding the ≤ 7 label tokens takes ~0.6 s). Flash fiction: 6.5 s. Reusing the cached 403-token system prompt saves ~10 s per story.
- **Memory: 7.69 GB peak working set**, well above step 1's 4.5 GB. Likely causes to check in step 5: the adapter tensors cannot use the repacked CPU buffer (log warnings "cannot use buft CPU_REPACK, fallback to CPU"), the recurrent-state checkpoints every 256 tokens, and the larger context.
- The macro recall equals accuracy because the subset has exactly one story per genre.
