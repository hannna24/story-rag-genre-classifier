# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora_3ep/adapters/epoch_3`, test split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 200 |
| Accuracy | 0.715 |
| Macro precision | 0.718 |
| Macro recall | 0.712 |
| Macro F1 | 0.686 |
| Genres never predicted | 9 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 175 | 0.726 |
| flash | 25 | 0.640 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Family Drama | Domestic Fiction | 2 |
| Comedy | Humor | 2 |
| Satire | Humor | 2 |
| Psychological Horror | Horror | 2 |
| Technological Thriller | Techno-Thriller | 2 |
| Futuristic | Dystopian | 2 |
| Science Fiction | Space Opera | 2 |
| Alternate Reality | Steampunk Fantasy | 2 |
| Folklore | Dreamlike | 1 |
| Inspirational | Coming-of-Middle-Age | 1 |
| Philosophical Fiction | Coming-of-Age | 1 |
| Spy Fiction | Espionage | 1 |
| Supernatural Drama | Urban Fantasy | 1 |
| Steampunk Fantasy | Steampunk | 1 |
| Space Opera | Space Thriller | 1 |

Most predicted genres: Horror (7), Historical Adventure (6), Dreamlike (5), Humor (5), Coming-of-Middle-Age (4), Space Thriller (4), Space Exploration (4), Techno-Thriller (4)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_3ep/adapters/epoch_3` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.1 |
| Wall time, this run (s) | 1451.0 |
| Peak VRAM (GB) | 8.63 + 5.95 = 14.58 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.27, max 18.67 |
