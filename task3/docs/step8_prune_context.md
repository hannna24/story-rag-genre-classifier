# Task 3 · T3-2 — sentence-level context pruning (offline, token counts)

- 86 retrieval questions (step 5b), context = reranked top-2 chunks as the chatbot builds it; Qwen3 tokenizer.
- 'gold paragraph sentences kept' is a proxy for the answer sentence surviving; only questions whose gold paragraph reached the context are counted (column n).
- Seconds saved = removed tokens × 20.0 ms (prefill rate from the final benchmark: 16.4 s for ~821 tokens). An estimate: real timing needs a quiet laptop.

| rule | context tokens (mean) | removed | est. s saved | n | gold-paragraph sentences kept | all kept | ≥ half kept |
|---|---|---|---|---|---|---|---|
| current: window ±1, no pruning | 834 | 0% | 0.0 | 76 | 100% | 100% | 100% |
| window 0 (hit chunks only, step 5c 'w0') | 381 | 54% | 9.1 | 73 | 99% | 97% | 100% |
| window ±1 + keep top 3 sentences (±1 neighbour) | 228 | 73% | 12.1 | 76 | 86% | 75% | 91% |
| window ±1 + keep top 5 sentences (±1 neighbour) | 334 | 60% | 10.0 | 76 | 93% | 84% | 96% |
| window ±1 + keep top 8 sentences (±1 neighbour) | 473 | 43% | 7.2 | 76 | 97% | 91% | 99% |
| window ±1 + keep top 12 sentences (±1 neighbour) | 603 | 28% | 4.6 | 76 | 99% | 97% | 100% |
