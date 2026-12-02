# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora/adapters/epoch_2`, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.740 |
| Macro precision | 0.667 |
| Macro recall | 0.737 |
| Macro F1 | 0.690 |
| Genres never predicted | 16 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.745 |
| flash | 6 | 0.667 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Post-Apocalyptic | Apocalyptic | 1 |
| Experimental | Adventure | 1 |
| Animal Fiction | Animal Fantasy | 1 |
| Hard Science Fiction | Quantum Fiction | 1 |
| Quantum Fiction | Hard Science Fiction | 1 |
| Space Thriller | Space Opera | 1 |
| Fantasy | Mythic Fiction | 1 |
| Science Fiction | Quantum Fiction | 1 |
| Historical Fiction | Folklore | 1 |
| Adventure | Disaster | 1 |
| Futuristic | Science Fiction | 1 |
| Mythology | Fantasy | 1 |
| Mythic Fiction | Fairy Tale | 1 |
| Evolutionary Fiction | Experimental | 1 |
| Techno-Mystery | Quantum Fiction | 1 |

Most predicted genres: Quantum Fiction (3), Apocalyptic (2), Animal Fantasy (2), Domestic Fiction (2), Space Opera (2), Espionage (2), Artistic Drama (2), Thriller (2)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora/adapters/epoch_2` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.2 |
| Wall time, this run (s) | 739.1 |
| Peak VRAM (GB) | 7.33 + 4.66 = 11.99 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.59, max 13.19 |
