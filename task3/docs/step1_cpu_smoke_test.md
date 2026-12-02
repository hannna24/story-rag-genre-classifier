# Task 3 · step 1 — CPU smoke test (Qwen3.5-4B, llama.cpp)

- CPU: Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz — 4 cores / 8 threads, 15.8 GB RAM, Windows-11-10.0.26200-SP0
- Model: `Qwen3.5-4B-Q4_K_M.gguf` (2.55 GB file)
- llama.cpp build: 12845 (b80ec40d0), CPU backend picked: Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz
- Wall time of the whole step: 766 s

## llama-bench (tokens/s, mean ± sd over repetitions)

| threads | test | tokens/s |
|---|---|---|
| 1 | pp512 (prefill) | 19.9 ± 0.1 |
| 1 | tg64 (decode) | 4.4 ± 0.0 |
| 2 | pp512 (prefill) | 34.4 ± 0.2 |
| 2 | tg64 (decode) | 5.7 ± 0.0 |
| 4 | pp512 (prefill) | 35.0 ± 5.2 |
| 4 | pp2048 (prefill) | 38.4 ± 2.1 |
| 4 | tg64 (decode) | 4.8 ± 0.5 |
| 4 | tg128 (decode) | 5.1 ± 0.7 |
| 8 | pp512 (prefill) | 45.7 ± 4.0 |
| 8 | tg64 (decode) | 4.9 ± 0.1 |

## llama-server chat requests (4 threads, thinking off, temperature 0)

Load 5.26 s; RSS after load 4.23 GB, at end 4.47 GB, peak working set 4.47 GB.

| request | run | wall s | prompt tok | prefill tok/s | gen tok | decode tok/s | cached tok |
|---|---|---|---|---|---|---|---|
| trivial | cold | 1.05 | 21 | 25.4 | 2 | 5.1 | 0 |
| trivial | warm | 0.5 | 4 | 13.5 | 2 | 4.9 | 17 |
| story_detail | cold | 16.39 | 299 | 36.5 | 48 | 5.8 | 0 |
| story_detail | warm | 9.8 | 4 | 14.6 | 48 | 4.9 | 295 |

Answers:

- **trivial**: Paris
- **story_detail**: The Reaper is the organization's ruthless enforcer. He is defeated by the friends in a final battle, though he is not explicitly stated to die, only that the friends suffered grievous wounds and lost their friend Mark in the process.

## What this tells us (written after the run)
- **It runs.** llama.cpp b12845 loads the Qwen3.5 hybrid architecture on CPU in 5 s; answers are correct and grounded (thinking off works through `chat_template_kwargs`). Peak RAM 4.5 GB at 8K context.
- **Decode ≈ 5 tok/s and does not scale with threads** (4.4 → 5.7 → 4.8 → 4.9 for 1/2/4/8): it is memory-bandwidth bound — each token reads the whole 2.55 GB of weights (≈ 13 GB/s effective on this laptop's LPDDR4x). Only a smaller model or fewer bits per weight speed it up.
- **Prefill ≈ 35–45 tok/s** (compute bound; scales up to 8 threads). The 4-thread rows have large sd (±5): laptop power/thermal throttling — later benchmarks need more repetitions and a note on power mode.
- **Prompt caching works** (`cache_prompt`): the repeated 299-token prompt cost 4 new tokens; the wall time fell from 16.4 to 9.8 s, all of it decode. A fixed prompt prefix (router instructions, the 99-label list) can therefore be paid once.
- **Implied latencies on this laptop (estimates, to be measured in steps 3–4):** genre classification of a ~1.6K-token story ≈ 40 s prefill; a detail question = router call + ~800-token answer prompt + ~100 answer tokens ≈ 45–60 s. Both are far from "low latency" → steps 3–5 must cut prompt tokens (cached prefixes, shorter inputs, no-LLM routes) and answer tokens, and test Qwen3.5-2B / lower-bit quants.
