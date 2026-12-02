# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora/adapters/epoch_1`, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.550 |
| Macro precision | 0.443 |
| Macro recall | 0.545 |
| Macro F1 | 0.473 |
| Genres never predicted | 33 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.553 |
| flash | 6 | 0.500 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Coming-of-Age | Adventure | 1 |
| Humor | Satire | 1 |
| Experimental | Folklore | 1 |
| Animal Fiction | Animal Fantasy | 1 |
| Hard Science Fiction | Techno-Thriller | 1 |
| Domestic Fiction | Family Drama | 1 |
| Quantum Fiction | Futuristic | 1 |
| Space Thriller | Space Opera | 1 |
| Fantasy | Mythic Fiction | 1 |
| Psychological Thriller | Mystery Thriller | 1 |
| Mystery Comedy | Mystery | 1 |
| Religious Fiction | Mythology | 1 |
| Romantic Fantasy | Folklore | 1 |
| Science Fiction | Quantum Fiction | 1 |
| Thriller | Mystery Thriller | 1 |

Most predicted genres: Folklore (7), Space Opera (4), Techno-Thriller (3), Family Drama (3), Mystery (3), Time Travel (3), Animal Fantasy (2), Futuristic (2)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora/adapters/epoch_1` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.3 |
| Wall time, this run (s) | 741.4 |
| Peak VRAM (GB) | 7.33 + 4.66 = 11.99 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.61, max 13.33 |
