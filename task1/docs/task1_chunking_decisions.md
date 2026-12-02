# Task 1 — Indexing: chunking decisions

Numbers come from `docs/task1_dataset_report.md` (step 1, `src/indexing/1_prepare_dataset.py`) and `docs/task1_chunking_report.md` (step 2, `src/indexing/2_chunk_stories.py`), and were checked independently with `src/indexing/3_verify_chunks.py` (step 3).

## What the data looks like
- 999 valid stories (one record is a leaked generation prompt). Two populations: 899 full stories (900 rows; the invalid record is row 401) (median about 1,230 tokens, max 3,668) and 100 flash-fiction stories (125–285 tokens).
- Clean LLM-generated prose: paragraphs separated by blank lines, 18.5 per story on average, 64 tokens each (largest 190 BERT / 192 Qwen3 tokens). 45% have quoted dialogue, 20% have chapter-style headings (Chapter / Part / Act / Prologue / Epilogue / Twist / roman numerals).
- Very formulaic wording across stories ("a testament to…", "The Chronicles of…"): chunks from different stories look alike, so each chunk carries its title/genre and we keep BM25 for proper names.

## Why chunk at all
Embedding a whole story as one vector: 89.8% of stories exceed the 512-token limit of bge/e5 (52% of their text would be silently truncated on average). Long-context embedders (nomic 8k, Qwen3-Embedding 32k) fit every story, but one vector over ~1,200 tokens of generic prose captures theme, not details. So: chunks for details + one whole-story vector per story for themes (an LLM summary per story was tried and paused; see the overview).

## The strategy
| Rule | Value | Why |
|---|---|---|
| Unit | whole paragraphs, sentence fallback, never a cut sentence | paragraphs are coherent plot beats |
| Size | target 256 tokens, hard max 400 | ~3–4 paragraphs = one scene; median 7 chunks per story |
| Overlap | last 1–2 sentences, ≤ 48 tokens | keeps "he"/"the sorceress" resolvable across a cut |
| Chapters | heading starts a new chunk, becomes `section` | chunks don't straddle chapters |
| Short stories | ≤ 320 tokens → one chunk | a flash story is one scene |
| Intro lines | a paragraph ending in ":" or "," sticks to the next | lists/letters stay with their intro |
| Header | `Title / Genre / Section` embedded with the chunk | disambiguates formulaic chunks |
| Token check | each model's own tokenizer + special tokens + prefix | the script fails if anything would be truncated |

### Chunk size sweep (shift cut point)
| Target | Chunks | Body tokens med / max | Truncated with bge/e5 (512) |
|---|---|---|---|
| 128 | 14,345 | 86 / 156 | 0 |
| 192 | 9,061 | 148 / 233 | 0 |
| **256** | **7,037** | **197 / 297** | **0** |
| 384 | 4,762 | 287 / 448 | 0 |
| 512 | 3,624 | 358 / 600 | 59 |

256 is the largest size that keeps chunks scene-sized (a 384 chunk is ~1/3 of a story) with a wide margin under 512; 128 fragments the narrative into 14k pieces.

## Cut point: greedy (original) vs topic shift (current)
Greedy cuts where the chunk fills up; topic shift cuts, within the allowed size range, at the paragraph boundary whose two paragraphs are least similar (potion-base-8M static embeddings; a chapter break counts as the biggest shift). Pieces after the cut are fed back into the next chunk, so all rules above still hold and a chunk can only get smaller.

| | Greedy | Topic shift |
|---|---|---|
| Chunks | 6,643 | 7,037 (+6%) |
| Body tokens p5 / median / p95 / max | 128 / 212 / 248 / 297 | 133 / 197 / 245 / 297 |
| Longest input (bge / Qwen3) | 318 / 327 | 318 / 327 |
| Sharp topic shifts landing on a cut | 30.2% (random 33.0%) | **46.7%** (random 35.3%) |
| Weakest paragraph link inside a chunk (higher = less mixed) | 0.429 | **0.449** |
| Boundaries carrying a sentence overlap | 82% | 82% |
| Cuts in the middle of a paragraph | 0 | 0 |

Sharp shift = the 15% lowest paragraph-to-paragraph similarities within a story. The similarity model is small, so these are directional; the retrieval eval decides which chunk set ships.

## Alternatives considered
- **Recursive character splitting at 512–1,024 tokens** (common baseline): at 512, 173 (bge) / 213 (e5) greedy chunks exceed the 512-token limit; 1,024 ≈ a whole median story (truncated by 512-token models in ~90% of cases). Our splitter is recursive (paragraph → sentence → word) but token-budgeted.
- **Pure semantic chunking**: stories are linear with explicit paragraphs and few header-less scene jumps; unbounded semantic chunks also have variable size. We kept the benefit (cut at topic shifts) inside fixed token bounds.
- **LumberChunker** (an LLM reads a group of consecutive paragraphs and names the one where the content shifts; Duarte et al., EMNLP 2024 Findings, [arXiv 2406.17526](https://arxiv.org/abs/2406.17526); +7.37% DCG@20 over its best baseline on GutenQA, 100 full-length books). Our topic-shift cut has the same aim but finds the shift with a small embedding model instead of an LLM. Not used: it needs one LLM call per chunk at indexing time (with the 4B model, the only LLM we deploy); it was built for book-length text, while our stories are short (median 1,186 tokens, max 3,668) with explicit paragraphs; and the embedding-based topic-shift cut already ties with the plain cut on retrieval (recall@5 0.910 vs 0.910), so a smarter cut has little room to help here. The retrieval misses analysed so far (`docs/task1_hard_questions.md`) are about ranking and candidate selection; none has been traced to where a chunk ends. Revisit only if a miss analysis does.
- **Late chunking**: needs a bidirectional, mean-pooled long-context model (e.g. nomic); does not apply to Qwen3-Embedding (causal, last-token pooling). The header gives global context more simply.
- **Chapters as parent units**: only 196/999 stories have chapters and the median chapter is 149 tokens — smaller than a chunk. Parent = chunk ± 1 neighbour (~560 tokens) or the whole story.
- **One paragraph per chunk**: 64 tokens average loses referents; generic phrasing makes single paragraphs ambiguous across stories.

## Verification (both chunk sets)
Same 15-field schema; no input over 512 tokens; no body over 400; all 999 stories rebuilt exactly from their chunks; overlaps are whole sentences ≤ 48 tokens; no chunk starts mid-sentence (`3_verify_chunks.py`, all PASS on Windows 11 / Python 3.12.10, 2026-11-26). One chunk (216737_05) ends mid-sentence because the source text breaks there.
