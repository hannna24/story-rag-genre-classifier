# Task 3 · step 5d — streaming the answer

Change: `LlamaServerLLM.generate(..., on_token=)` sends the same request with `"stream": true` and passes
each decoded piece to a callback (server-sent events); `Chatbot.on_token` hands it to a UI. Answer logic,
prompt and greedy decoding unchanged. Measured with `task3/src/4_cpu_chatbot.py --stream` on the same 21
detail cases as step 5c, setting C (k 2, window ±1, 2 LLM slots, rerank depth 20), AC power.
Time to first token (TTFT) = question in → first answer word out, last turn of each case.

| | non-streamed (step 5c, C) | streamed |
|---|---|---|
| Pass | 18/21 | 18/21 |
| Identical answer text | — | **21/21** |
| Total latency median / p95 | 33.6 / 58.4 s | 36.4 / 59.0 s |
| **Time until the user sees text**, median / p95 | 33.6 / 58.4 s (whole answer at once) | **26.5 / 39.3 s** (first word) |

- Streaming changes nothing in the answers (21/21 identical) and costs no measurable time (+2.8 s on the
  median total is within run-to-run variation on this laptop); the user sees text **~7 s sooner at the
  median and ~19 s sooner at p95** (−21% / −33%).
- The gain is limited because answers are short (median ~44 tokens ≈ 8 s of decoding); most of the wait
  is before the first token. Median of the streamed cases: router call 3.8 s, retrieval 4.8 s (of which
  rerank 4.3 s), answer prefill 14.7 s ≈ 24 s, + request overheads.
- Speculative decoding would only shorten the ~8 s after the first token, not the 26 s before it.

## Memory warning
With 2 LLM slots × 8,192 context the LLM server's private (committed) memory reached **9.11 GB** (peak
working set 7.81 GB; step 4 with 1 slot: 5.42 / 7.41). Committed memory is reserved, not all resident,
but on a 16 GB machine it is too much. Suspects: `--checkpoint-min-step 256` creates many recurrent-state
checkpoints per slot (each holds the DeltaNet state), and the context doubled with `-np 2`. To tune next.
