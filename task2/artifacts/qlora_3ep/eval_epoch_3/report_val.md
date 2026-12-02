# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora_3ep/adapters/epoch_3`, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.750 |
| Macro precision | 0.678 |
| Macro recall | 0.747 |
| Macro F1 | 0.698 |
| Genres never predicted | 19 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.745 |
| flash | 6 | 0.833 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Experimental | Adventure | 1 |
| Animal Fiction | Animal Fantasy | 1 |
| Hard Science Fiction | Techno-Thriller | 1 |
| Quantum Fiction | Hard Science Fiction | 1 |
| Space Thriller | Space Opera | 1 |
| Science Fiction | Hard Science Fiction | 1 |
| Historical Fiction | Fairy Tale | 1 |
| Adventure | Disaster | 1 |
| Futuristic | Space Opera | 1 |
| Mythology | Fantasy | 1 |
| Mythic Fiction | Fantasy | 1 |
| Evolutionary Fiction | Experimental | 1 |
| Family Drama | Domestic Fiction | 1 |
| Technological Thriller | Techno-Thriller | 1 |
| Techno-Mystery | Techno-Thriller | 1 |

Most predicted genres: Techno-Thriller (4), Space Opera (3), Fantasy (3), Thriller (3), Fairy Tale (3), Domestic Fiction (2), Hard Science Fiction (2), Espionage (2)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_3ep/adapters/epoch_3` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.2 |
| Wall time, this run (s) | 739.0 |
| Peak VRAM (GB) | 7.33 + 4.66 = 11.99 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.58, max 13.28 |
