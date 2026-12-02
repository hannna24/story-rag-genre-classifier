# Task 3 · step 5e — LLM-server memory

Step 5d's server (2 slots × 8,192 context, checkpoints every 256 tokens) reached 9.11 GB private memory
after 21 detail questions. llama-server's defaults explain most of it: a **host-RAM prompt cache of up to
8,192 MiB** (`--cache-ram`, it keeps the states of earlier prompts in RAM to restore them later) and up to
**32 recurrent-state checkpoints per slot** (`--ctx-checkpoints`).

Test: `task3/src/4_cpu_chatbot.py --cases task3/artifacts/chatbot/cases_detail21.jsonl --limit 8 --stream`
(first 8 detail cases, setting C, 3 llama-servers, AC power 100% throughout), LLM server flags varied:

| setting | LLM flags | LLM private GB | LLM peak working set GB | pass | TTFT median s | total median s | cached prompt tokens (router / answer) |
|---|---|---|---|---|---|---|---|
| base | defaults (`--cache-ram 8192`, 32 checkpoints), ctx 8,192/slot | 5.35 | 6.85 | 7/8 | 31.2 | 39.3 | 843 / 208 |
| M1 | `--cache-ram 0` | 2.75 | 4.97 | 7/8 | 29.0 | 45.5 | 843 / 208 |
| **M2** | `--cache-ram 0 --ctx-checkpoints 8`, ctx 6,144/slot | **2.63** | **4.76** | 7/8 | 26.6 | 34.5 | 843 / 208 |

- The host prompt cache is the memory: switching it off saves 2.6 GB private (−49%) after only 8
  questions — and it was 9.1 GB after 21, so it grows with use. Nothing is lost: the prompt reuse that
  matters (843 router tokens, 208 answer system-prompt tokens) comes from each slot's own state
  (checkpoints), not from the host cache, and is identical in all three settings.
- Fewer checkpoints and a 6,144-token context per slot save a little more (the longest prompt — a whole
  3,668-token story for a summary plus instructions and the 200-token answer — still fits).
- Latency differences (TTFT 26.6–31.2 s, totals 34.5–45.5 s) are within run-to-run variation on 8 cases;
  pass is the same 7/8 in all three.
- **M2 is the deployment setting.** Whole system, private memory: LLM 2.63 + embedder 0.46 + reranker
  0.24 + app 0.33 ≈ **3.7 GB** (step 4 before the fixes: > 10 GB demanded, laptop out of RAM).
