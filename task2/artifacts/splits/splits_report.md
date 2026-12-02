# Task 2 — data splits

999 valid stories, 99 genres, seed 42. Script: `task2/src/1_make_splits.py`.

| Split | Full stories | Flash fiction | Total |
|---|---|---|---|
| train | 630 | 69 | 699 |
| val | 94 | 6 | 100 |
| test | 175 | 25 | 200 |

Stories per genre (train / val / test): 6/1/2 × 1 genres, 7/1/2 × 97 genres, 14/2/4 × 1 genres

Training story length (Qwen3 tokenizer): median 1170, max 3591 tokens.
