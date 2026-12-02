# Task 3 · step 3 — genre classifier on CPU (Qwen3.5-4B Q4_K_M + genre LoRA, llama.cpp)

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz — 8 threads, 15.8 GB RAM; llama.cpp llama-b12845; wall time 141 s
- Stories: 5 TEST stories (per_genre_limit5_m2); full story text, no truncation; same prompt and label-constrained greedy decoding as the GPU evaluation

## Accuracy — CPU vs GPU on the same stories (paired)

| | CPU (Q4_K_M base + f16 LoRA) | GPU (bf16 base + LoRA, Task 2) |
|---|---|---|
| Accuracy | 0.600 | 0.600 |
| Macro precision | 0.030 | 0.030 |
| Macro recall | 0.030 | 0.030 |
| Macro F1 | 0.030 | 0.030 |

Prediction agreement CPU = GPU: **5/5 (100.0%)**. Only CPU right: 0; only GPU right: 0. Prompt token count equal to the GPU's for 5/5 stories (identical prompt check).

## Latency (seconds per story, sequential, one request at a time)

| | median | p95 | max | mean |
|---|---|---|---|---|
| Wall time | 30.5 | 32.9 | 32.9 | 24.9 |
| Prompt tokens | 1286 | 1732 | 1732 | 1319 |

Prefill speed median 40.2 tok/s; tokens served from the prompt cache: median 403; server peak working set 4.45 GB (load 12.95 s).

- full: 4 stories, accuracy CPU 0.500 / GPU 0.500, median 32.1 s
- flash: 1 stories, accuracy CPU 1.000 / GPU 1.000, median 6.4 s

## What this re-check shows (written after the run)
Purpose: step 3 ran with llama-server's default memory settings (peak working set 7.69 GB); this reruns
the first 5 stories of the same subset with step 5e's setting M2 (`--cache-ram 0 --ctx-checkpoints 8`).
- **Peak working set 4.45 GB** (vs 7.69 GB) — the same fix works for the classifier.
- **Predictions identical** to step 3 and to the GPU for 5/5 stories; prompt token counts identical;
  403 cached prompt tokens per story as before; latency unchanged (median 30.5 s vs 28.8–38.1 s for the
  same stories in step 3).
- The macro precision / recall / F1 rows above are averaged over all 99 genres and mean nothing for 5
  stories; accuracy and agreement are the relevant numbers here. The full-subset accuracy (0.768 on 99)
  stands.
