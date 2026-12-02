# Task 3 · step 5b — rerank depth: latency vs recall

- 85 retrieval questions; hybrid = BM25 + dense (Qwen3-Embedding Q8_0, llama.cpp), RRF over 30 + 30; reranker = bge-reranker-base Q8_0 (llama.cpp, 8 threads) on the top N of the hybrid list
- Measured: reranking costs **0.39 s per passage** (median); hybrid search itself 0.40 s (median, incl. query embedding)
- GPU reference (docs/task1_retrieval_eval.md): hybrid → rerank over up to 60 passages, recall@5 0.953

| rerank depth N | recall@1 | recall@5 | recall@10 | MRR@10 | est. rerank s / question |
|---|---|---|---|---|---|
| 0 (hybrid only) | 0.647 | 0.894 | 0.929 | 0.751 | 0.0 |
| 5 | 0.729 | 0.894 | 0.929 | 0.809 | 2.0 |
| 10 | 0.741 | 0.929 | 0.929 | 0.818 | 3.9 |
| 15 | 0.741 | 0.941 | 0.941 | 0.824 | 5.9 |
| 20 | 0.741 | 0.953 | 0.953 | 0.829 | 7.8 |
| 30 | 0.741 | 0.976 | 0.976 | 0.836 | 11.8 |

## Timing caveat and steady-state numbers (written after the run)
Reranking time per question was not stable over the run: questions 1–36 took 24–53 s for 30 passages
(hybrid search 0.8–3.1 s), then from question 37 on it dropped to 8–13 s (hybrid 0.3–0.4 s) and stayed
there. Nothing in the pipeline changed; the laptop's state did (at the end it was on AC power with the
battery at 26%, "Balanced" scheme — a battery / power-limit state or a background job such as an
antivirus scan in the first part is the likely cause). So the "est. rerank s" column above (median over
the whole run, 0.39 s/passage) is pessimistic. **Steady state (questions 41–85): 0.29 s per passage**
→ rerank N = 5 / 10 / 15 / 20 / 30 ≈ 1.4 / 2.9 / 4.3 / 5.8 / 8.7 s; hybrid search incl. query
embedding 0.35 s. This also suggests the ~1 s/passage and 1 s query-embedding figures in step 5a were
inflated by the same condition. Recall numbers are unaffected (deterministic scores).
Lesson for the benchmarks: run on AC power, record the power state, discard warm-up periods, and
repeat runs.

## Decision
- Recall@5 rises with depth: 0.894 (no reranker) → 0.929 (N 10) → 0.953 (N 20) → 0.976 (N 30).
  N = 30 on these 85 questions is above the GPU's 60-passage figure (0.953 on all 170), i.e. this
  half of the set is a little easier — compare depths with each other, not with the GPU number.
- N = 20 keeps recall@5 within 2.3 points of N = 30 for ~5.8 s; N = 10 loses 4.7 points (4 of 85
  questions) to save ~2.9 s more.
