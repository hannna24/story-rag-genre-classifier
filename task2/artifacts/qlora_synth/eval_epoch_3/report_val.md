# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora_synth/adapters/epoch_3`, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.760 |
| Macro precision | 0.699 |
| Macro recall | 0.758 |
| Macro F1 | 0.717 |
| Genres never predicted | 16 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.766 |
| flash | 6 | 0.667 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Experimental | Adventure | 1 |
| Animal Fiction | Animal Fantasy | 1 |
| Quantum Fiction | Alternate Reality | 1 |
| Space Thriller | Space Opera | 1 |
| Science Fiction | Hard Science Fiction | 1 |
| Historical Fiction | Mythic Fiction | 1 |
| Adventure | Disaster | 1 |
| Futuristic | Space Opera | 1 |
| Mythology | Fantasy | 1 |
| Slice of Life | Thriller | 1 |
| Mythic Fiction | Experimental | 1 |
| Evolutionary Fiction | Experimental | 1 |
| Technological Thriller | Spy Fiction | 1 |
| Techno-Mystery | Technological Thriller | 1 |
| Spy Fiction | Espionage | 1 |

Most predicted genres: Space Opera (3), Thriller (3), Animal Fantasy (2), Hard Science Fiction (2), Fantasy (2), Espionage (2), Artistic Drama (2), Time Travel (2)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_synth/adapters/epoch_3` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.4 |
| Wall time, this run (s) | 684.7 |
| Peak VRAM (GB) | 7.33 + 4.66 = 11.99 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.00, max 12.26 |
