# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora_aug768/adapters/epoch_1`, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.690 |
| Macro precision | 0.588 |
| Macro recall | 0.687 |
| Macro F1 | 0.620 |
| Genres never predicted | 25 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.691 |
| flash | 6 | 0.667 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Experimental | Anthology | 1 |
| Hard Science Fiction | Technological Thriller | 1 |
| Domestic Fiction | Family Drama | 1 |
| Quantum Fiction | Hard Science Fiction | 1 |
| Philosophical Fiction | Philosophical Comedy | 1 |
| Romantic Fantasy | Fantasy | 1 |
| Science Fiction | Quantum Fiction | 1 |
| Fairy Tale | Folklore | 1 |
| Historical Fiction | Folklore | 1 |
| Adventure | Disaster | 1 |
| Futuristic | Science Fiction | 1 |
| Mythology | Fantasy | 1 |
| Slice of Life | Suburban Drama | 1 |
| Mythic Fiction | Experimental | 1 |
| Evolutionary Fiction | Experimental | 1 |

Most predicted genres: Technological Thriller (3), Fantasy (3), Folklore (3), Biographical (2), Anthology (2), Family Drama (2), Espionage (2), Artistic Drama (2)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_aug768/adapters/epoch_1` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.3 |
| Wall time, this run (s) | 712.8 |
| Peak VRAM (GB) | 7.33 + 4.66 = 11.99 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.29, max 12.83 |
