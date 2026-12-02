# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora_3ep/adapters/epoch_1`, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.610 |
| Macro precision | 0.510 |
| Macro recall | 0.606 |
| Macro F1 | 0.538 |
| Genres never predicted | 30 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.606 |
| flash | 6 | 0.667 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Coming-of-Age | Adventure | 1 |
| Experimental | Adventure | 1 |
| Animal Fiction | Animal Fantasy | 1 |
| Hard Science Fiction | Techno-Thriller | 1 |
| Quantum Fiction | Futuristic | 1 |
| Fantasy | Mythic Fiction | 1 |
| Space Opera | Space Western | 1 |
| Psychological Thriller | Techno-Thriller | 1 |
| Mystery Comedy | Mystery | 1 |
| Romantic Fantasy | Mythic Fiction | 1 |
| Science Fiction | Quantum Fiction | 1 |
| Fairy Tale | Folklore | 1 |
| Historical Fiction | Folklore | 1 |
| Adventure | Disaster | 1 |
| Futuristic | Space Thriller | 1 |

Most predicted genres: Folklore (6), Techno-Thriller (5), Adventure (3), Space Thriller (3), Mythic Fiction (3), Time Travel (3), Space Western (2), Domestic Fiction (2)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_3ep/adapters/epoch_1` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.3 |
| Wall time, this run (s) | 718.7 |
| Peak VRAM (GB) | 7.33 + 4.66 = 11.99 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.47, max 13.18 |
