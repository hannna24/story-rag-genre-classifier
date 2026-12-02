# Task 3 · step 5c — how much retrieved text goes into the answer prompt

Detail questions spent 73% of their time in the answer call (step 4): a ~1,384-token prompt read at
~40 tok/s. Knobs: `k` = retrieved chunks given to the model, `window` = neighbour chunks added on each
side of a hit (small-to-big). All runs: `task3/src/4_cpu_chatbot.py --cases task3/artifacts/chatbot/cases_detail21.jsonl
--parallel 2 --k K --window W` — the 21 detail-only cases of the end-to-end set (e2e_small), same CPU
stack as step 4 (3 llama-servers, rerank depth 20), AC power, i7-1065G7. `--parallel 2` gives the
router and the answer call their own server slot, so the answer's 194-token system prompt stays cached
(median 208 tokens served from cache in every run; with 1 slot it was 0).

| setting | pass | key facts found (mean) | total s median | total s p95 | answer prompt tokens (median) | prefill s | generated tokens | decode s |
|---|---|---|---|---|---|---|---|---|
| A: k 4, window ±1 (Task 1 default) | 17/21 | 0.9 | 47.8 | 92.5 | 1,345 | 25.6 | 61 | 12.2 |
| B: k 4, no window | 17/21 | 0.8 | 37.9 | 68.8 | 1,055 | 17.7 | 66 | 12.3 |
| **C: k 2, window ±1** | **18/21** | 0.8 | **33.6** | **58.4** | 1,029 | 16.0 | 44 | 10.1 |
| D: k 2, no window | 16/21 | 0.6 | 29.1 | 43.4 | 687 | 10.7 | 42 | 7.9 |

Cases whose pass/fail differs from A: B — hand_002 lost, gen_open_l0099 gained; C — hand_001 gained;
D — hand_001 gained, hand_002 and hand_019 lost.

## Reading
- With 21 cases one case = 5 points, so A, B and C are equal on pass rate; D is the first setting that
  loses cases, and its key-fact coverage drops clearly (0.9 → 0.6): two chunks with no neighbours too
  often cut the sentence that holds the answer.
- **C (k 2, window ±1) is chosen**: −30% median (47.8 → 33.6 s) and −37% p95 (92.5 → 58.4 s) with no
  loss in pass rate. The neighbour window matters more than the 3rd and 4th hit — consistent with the
  reranker's recall: the gold chunk is usually rank 1–2 (step 5b MRR@10 0.83), and its neighbours
  hold the rest of the scene.
- Answers also got shorter (61 → 44 tokens) because the model sees fewer stories to mention.
- The answer call is still the biggest cost (16 s prefill + 10 s decode). Next: streaming (the user
  sees the first words after prefill instead of after the whole answer) and speculative decoding.
