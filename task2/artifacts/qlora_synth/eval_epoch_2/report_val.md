# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora_synth/adapters/epoch_2`, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.770 |
| Macro precision | 0.694 |
| Macro recall | 0.768 |
| Macro F1 | 0.717 |
| Genres never predicted | 17 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.766 |
| flash | 6 | 0.833 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Experimental | Adventure | 1 |
| Animal Fiction | Animal Fantasy | 1 |
| Hard Science Fiction | Techno-Thriller | 1 |
| Quantum Fiction | Hard Science Fiction | 1 |
| Space Thriller | Space Opera | 1 |
| Mystery Comedy | Mystery | 1 |
| Philosophical Fiction | Philosophical Comedy | 1 |
| Science Fiction | Soft Science Fiction | 1 |
| Historical Fiction | Mythic Fiction | 1 |
| Futuristic | Space Opera | 1 |
| Mythology | Fantasy | 1 |
| Mythic Fiction | Experimental | 1 |
| Evolutionary Fiction | Experimental | 1 |
| Technological Thriller | Espionage | 1 |
| Spy Fiction | Espionage | 1 |

Most predicted genres: Space Opera (3), Espionage (3), Adventure (2), Techno-Thriller (2), Fantasy (2), Artistic Drama (2), Mystery (2), Philosophical Comedy (2)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_synth/adapters/epoch_2` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.3 |
| Wall time, this run (s) | 685.6 |
| Peak VRAM (GB) | 7.33 + 4.66 = 11.99 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.04, max 12.23 |
