# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora_aug768/adapters/epoch_2`, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.760 |
| Macro precision | 0.687 |
| Macro recall | 0.758 |
| Macro F1 | 0.710 |
| Genres never predicted | 17 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.766 |
| flash | 6 | 0.667 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Post-Apocalyptic | Apocalyptic | 1 |
| Experimental | Adventure | 1 |
| Animal Fiction | Animal Fantasy | 1 |
| Hard Science Fiction | Techno-Thriller | 1 |
| Quantum Fiction | Hard Science Fiction | 1 |
| Science Fiction | Hard Science Fiction | 1 |
| Historical Fiction | Mythic Fiction | 1 |
| Adventure | Disaster | 1 |
| Futuristic | Space Opera | 1 |
| Mythology | Fantasy | 1 |
| Evolutionary Fiction | Experimental | 1 |
| Inspirational | Biographical | 1 |
| Technological Thriller | Techno-Thriller | 1 |
| Techno-Mystery | Techno-Thriller | 1 |
| Spy Fiction | Espionage | 1 |

Most predicted genres: Techno-Thriller (3), Apocalyptic (2), Biographical (2), Hard Science Fiction (2), Fantasy (2), Espionage (2), Space Opera (2), Artistic Drama (2)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_aug768/adapters/epoch_2` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.2 |
| Wall time, this run (s) | 712.6 |
| Peak VRAM (GB) | 7.33 + 4.66 = 11.99 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.31, max 12.68 |
