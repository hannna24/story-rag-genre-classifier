# Task 3 · step 6 — story summaries prepared offline

**Result.** All 999 valid stories have a saved summary. Summarize mode answers from the cache in under 1 s (0.6 s measured in the app, story 457580) instead of 35–144 s of live generation on the CPU (step 5f).

**The summaries were written by Claude, not by the deployed Qwen3.5-4B.** Live questions in Chat mode still use the 4B.

## Why offline, and why Claude
- The dataset is fixed, so a story's summary only has to be made once. Precomputing moves the slowest request type (up to 144 s) out of the user's wait.
- Qwen3.5-4B on a GPU would take several hours (estimate, not measured; planned, `src/chatbot/precompute_summaries.py`, never run); Claude subagents wrote all 999 in one session. The user chose Claude.
- Cost of that choice: the cached text is not what the deployed model would write. It is labelled `precomputed:Claude` in the cache and shown in the slide footer. A summary from the 4B remains the fallback for any story missing from the cache (none is).

## Method
- `src/chatbot/claude_summaries.py export` split the 999 stories into 50 batches of 20 (`artifacts/claude_summaries/batches/`).
- One Sonnet subagent (low effort) per batch read every story in full and wrote 3–5 sentences (about 110 words max): characters, setting, plot, ending, using only the text, ending with `[Title, id]`. Truncated stories say so; alternative endings are ignored.
- Batch 26's first agent read only the start and end of each story. Its output was thrown away and the batch rerun with a full-read instruction.
- `check` and `import`: 999 / 999 present, none empty, 45–111 words (median 85), every citation matches its story. Imported into `artifacts/cache/summaries.db` (0.66 MB).

## Audit
30 random stories (seed 42) were checked against their full text by three independent reviewers who saw only the story and the summary.

| | Faithful | Minor issue | Major issue |
|---|---|---|---|
| Reviewer verdicts | 26 | 4 | 0 |
| Counting two small points one reviewer noted but did not log | 24 | 6 | 0 |

Four summaries had a real slip and were corrected and re-imported: **26550** (the prophecy, not Morgana, causes the cataclysm), **579533** (the Viper is a recent recruit, not the leader), **918147** (William, not the whole family, befriends Rachel), **154576** (the heroes meet Alistair, they do not fight him). Two omissions were left (776721, 450366): a short summary cannot hold every detail.

Limits: 30 stories is a small sample, so the true flaw rate is uncertain (about 80–87% clean by this audit); the other 969 summaries were not checked individually.

## Check in the app
Lookup, Summarize and Chat run on the CPU stack (three llama-servers, deployment settings). All 999 ids hit the cache (0.09 ms each); the truncated stub 173546 and the duplicate title "The Voyage of the Sea Serpent" behave correctly. Chat detail questions took 50.7 and 66.7 s in this run (first request cold), slower than the final benchmark's 35.3 s median; not investigated.

## Files
`src/chatbot/claude_summaries.py` · `artifacts/claude_summaries/` (batches, out, audit) · `artifacts/cache/summaries.db` · `src/chatbot/modes.py` (`PRECOMPUTED_CLAUDE`, looked up before live generation) · `src/chatbot/precompute_summaries.py` (unused GPU alternative).

Scope: the question–answer index in the original T3-4 plan was dropped, so T3-4 is these summaries only. Status: done.
