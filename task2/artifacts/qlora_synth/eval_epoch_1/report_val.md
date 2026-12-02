# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora_synth/adapters/epoch_1`, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.650 |
| Macro precision | 0.547 |
| Macro recall | 0.646 |
| Macro F1 | 0.573 |
| Genres never predicted | 32 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.638 |
| flash | 6 | 0.833 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Coming-of-Age | Adventure | 1 |
| Experimental | Adventure | 1 |
| Animal Fiction | Animal Fantasy | 1 |
| Hard Science Fiction | Techno-Thriller | 1 |
| Quantum Fiction | Techno-Thriller | 1 |
| Space Thriller | Space Opera | 1 |
| Espionage | Spy Fiction | 1 |
| Mystery Comedy | Mystery | 1 |
| Romantic Fantasy | Fantasy | 1 |
| Science Fiction | Quantum Fiction | 1 |
| Thriller | Detective Fiction | 1 |
| Fairy Tale | Fantasy | 1 |
| Historical Fiction | Fantasy | 1 |
| Futuristic | Space Opera | 1 |
| Philosophical Comedy | Adventure | 1 |

Most predicted genres: Adventure (6), Space Opera (5), Fantasy (5), Techno-Thriller (4), Spy Fiction (3), Mystery (3), Detective Fiction (3), War (3)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_synth/adapters/epoch_1` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.8 |
| Wall time, this run (s) | 672.3 |
| Peak VRAM (GB) | 7.33 + 4.66 = 11.99 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 6.95, max 12.20 |
