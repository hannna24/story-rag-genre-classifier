# Chunking report

Input: `artifacts/dataset/stories_clean.jsonl` (999 valid of 1000 stories)


## 1. Chunking sweep (boundary=shift; paragraph-aware, sentence overlap, header on every chunk)

| target | overlap | chunks | chunks/story (med/max) | body tok (med/p95/max) | all-MiniLM-L6-v2 (256) | bge-small-en-v1.5 (512) | bge-base-en-v1.5 (512) | e5-base-v2 (512) | nomic-embed-text-v1.5 (8192) | Qwen3-Embedding-0.6B (32768) |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 24 | 14345 | 14/44 | 86/123/156 | max 173, ok | max 173, ok | max 173, ok | max 175, ok | max 177, ok | max 176, ok |
| 192 | 32 | 9061 | 9/30 | 148/185/233 | max 263, 1 over | max 263, ok | max 263, ok | max 265, ok | max 267, ok | max 262, ok |
| 256 | 48 | 7037 | 7/22 | 197/245/297 | max 318, 536 over | max 318, ok | max 318, ok | max 320, ok | max 322, ok | max 327, ok |
| 384 | 64 | 4762 | 5/16 | 287/367/448 | max 458, 3675 over | max 458, ok | max 458, ok | max 460, ok | max 462, ok | max 463, ok |
| 512 | 64 | 3624 | 4/11 | 358/488/600 | max 612, 3278 over | max 612, 59 over | max 612, 59 over | max 614, 80 over | max 616, ok | max 613, ok |


## 2. Selected configuration: boundary=shift, target=256, overlap=48, hard_max=400, min_frac=0.5

- chunks: **7037** (median 7 per story, max 22)
- body tokens: median 197, p95 245, max 297
- all-MiniLM-L6-v2: longest input 318 / 256 tokens → 536 chunks would be TRUNCATED
- bge-small-en-v1.5: longest input 318 / 512 tokens → OK
- bge-base-en-v1.5: longest input 318 / 512 tokens → OK
- e5-base-v2: longest input 320 / 512 tokens → OK
- nomic-embed-text-v1.5: longest input 322 / 8192 tokens → OK
- Qwen3-Embedding-0.6B: longest input 327 / 32768 tokens → OK
- paragraphs not covered by any chunk: 0
- chunks starting mid-sentence: 0; ending mid-sentence (excl. stories whose text is cut off): 1 ['216737_05']
- boundaries with 1–2 sentence overlap: 4953; without (chapter break, or last sentence > overlap budget): 1083

Verification: PASSED (every chunk re-tokenised with each ≥512-token model's tokenizer, incl. prefix + header + special tokens).


## 3. Cut-point comparison on the selected config (topic shifts measured with `minishlab/potion-base-8M`)

| boundary | chunks | per story med/max | body tok p5/med/p95/max | longest input (bert/qwen3) | sharp shifts on a boundary | weakest link inside chunk | similarity at cuts | mid-paragraph cuts | overlap / no-overlap boundaries |
|---|---|---|---|---|---|---|---|---|---|
| shift (selected) | 7037 | 7/22 | 133/197/245/297 | 318/327 | 46.7% (chance 35.3%) | 0.449 | 0.453 | 0 | 4953/1083 |
| greedy | 6643 | 7/21 | 128/212/248/297 | 318/327 | 30.2% (chance 33.0%) | 0.429 | 0.478 | 0 | 4625/1017 |


Sharp shift = the 15% lowest paragraph-to-paragraph similarities within each story (stories with ≥7 paragraphs). Higher 'weakest link' = less mixed context inside a chunk.

