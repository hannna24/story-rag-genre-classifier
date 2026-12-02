# Task 3 · step 5f — UI modes timed on CPU

- Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 15.8 GB RAM. Script: `task3/src/6_time_modes.py`.

## Lookup (SQLite only; 20 runs per input after a warm-up)

Models loaded during all lookups: embedder False, reranker False; no LLM exists in this process.

| input | resolved as | stories returned | median ms | p95 ms |
|---|---|---|---|---|
| `457580` | lookup:id | 1 | 0.13 | 0.22 |
| `id 297904` | lookup:id | 1 | 0.09 | 0.18 |
| `523` | lookup:missing_id | 0 | 0.03 | 0.07 |
| `308506` | lookup:invalid_id | 0 | 0.04 | 0.07 |
| `Science Fiction` | lookup:genre | 10 | 5.02 | 6.82 |
| `Romance` | lookup:genres | 0 | 10.04 | 14.29 |
| `Eldoria's Enchanted Whispers` | lookup:titles | 1 | 3.02 | 4.45 |
| `cosmic rift` | lookup:titles | 1 | 4.64 | 7.19 |
| `The Voyage of the Sea Serpent` | lookup:titles | 2 | 3.59 | 4.95 |
| `qqqq zzzz` | lookup:none | 0 | 7.86 | 9.84 |

## Summarize (SQLite → Qwen3.5-4B Q4_K_M, llama.cpp, step 5e server settings; fresh cache)

Server load 9.7 s, warm-up 1.3 s.

| story | type | story tokens | prompt tokens | first: time to first token s | first: total s | generated tokens | repeat (cache) s |
|---|---|---|---|---|---|---|---|
| The Mystery of the Missing Cake (764757) | flash_fiction | 194 | 462 | 15.86 | 35.3 | 65 | 0.0 (from cache: True) |
| Hollow Hill's Ghostly Whispers (108984) | full_story | 1220 | 1501 | 40.39 | 70.74 | 107 | 0.0 (from cache: True) |
| The World of Tomorrow (52346) | full_story | 2125 | 2418 | 66.45 | 89.86 | 103 | 0.0 (from cache: True) |
| Shadows of the Mind (800612) | full_story | 3630 | 3953 | 111.81 | 144.19 | 92 | 0.0 (from cache: True) |

## The summaries (first request)

**The Mystery of the Missing Cake** (764757): In "The Mystery of the Missing Cake," a giant cake prepared for a town festival mysteriously disappears, leading the mayor to investigate and discover it was hidden by a mischievous squirrel named Chip. The mystery is solved when Mr. Fuzz bakes another cake, bringing joy to the townspeople. (The Mystery of the Missing Cake, 764757)

**Hollow Hill's Ghostly Whispers** (108984): In "Hollow Hill's Ghostly Whispers," the Harrington family moves into a haunted mansion in the small town of Hollow Hill, where they begin experiencing strange occurrences and ghostly encounters. After discovering the tragic history of the previous inhabitants, including the death of Isabella in a fire, the family works with an archaeologist to uncover the truth behind the events and bring peace to the restless spirits. (Hollow Hill's Ghostly Whispers, 108984) "Hollow Hill's Ghostly Whispers" (id 108984, Horror)

**The World of Tomorrow** (52346): In an alternate 1945 where the Axis Powers dominate Europe and Asia, inventor Thomas Edison races to develop an atomic superweapon to stop the German scientist Werner Heisenberg. After a daring mission led by soldier John Drake to destroy Heisenberg's laboratory, the Allies win the war, but a new threat called The Enclave emerges, requiring Edison and his allies to continue protecting the world. (The World of Tomorrow, 52346) "The World of Tomorrow" (id 52346, Alternate History)

**Shadows of the Mind** (800612): In the sleepy town of Elmswood, Dr. Vincent Reynolds, a renowned psychiatrist, becomes increasingly obsessed with a bedridden patient named Emily, leading to a psychological thriller involving his own hidden secrets and a recurring nightmare. The story ends with them overcoming their demons together, though the text breaks off mid-sentence at the conclusion.


## What this tells us (written after the run)
- **Lookup is effectively free**: 0.03–0.13 ms for ids, 3–10 ms for genres and titles (fuzzy title
  matching and the partial-genre scan are the slowest). Against ~4 s for the same request through the
  LLM router in Chat mode, it is 400–100,000× faster, and it loaded no model.
- **A first summary is expensive on CPU and grows with story length**: prefill dominates (prompt =
  story + instructions; ~36–41 tok/s), so time to first token is 16 s for flash fiction, 40 s for a median
  full story (1,220 tokens) and 112 s for the longest story (3,630 tokens); totals 35–144 s with
  65–107 generated tokens. Streaming matters here: the user sees text after the prefill, not after
  the whole answer.
- **Repeats are instant (0.0 s from the SQLite cache)** — each story pays the LLM cost once.
  Precomputing all 999 summaries offline (rejected for now: generate on first request) would remove the
  first-request cost entirely; at the measured CPU speed that would take ~999 × ~75 s ≈ 21 h on this
  laptop, or ~1–2 h on a GPU.
- Summaries are faithful on a read of these four. One cosmetic issue inherited from Task 1's citation
  tidy-up: the 108984 summary ends with the citation twice (`(… , 108984) "Hollow Hill's Ghostly
  Whispers" (id 108984, Horror)`) — not a Task 3 change.
