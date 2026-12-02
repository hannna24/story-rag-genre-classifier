# Task 2 — zero-shot Qwen3.5-4B, val split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 100 |
| Accuracy | 0.410 |
| Macro precision | 0.339 |
| Macro recall | 0.409 |
| Macro F1 | 0.352 |
| Genres never predicted | 44 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 94 | 0.383 |
| flash | 6 | 0.833 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Coming-of-Age | Adventure | 1 |
| Humor | Adventure | 1 |
| Experimental | Adventure | 1 |
| Space Western | Space Opera | 1 |
| Hard Science Fiction | Science Fiction | 1 |
| Quantum Fiction | Science Fiction | 1 |
| Space Thriller | Space Opera | 1 |
| Apocalyptic Comedy | Post-Apocalyptic | 1 |
| Espionage | Spy Fiction | 1 |
| Psychological Thriller | Mystery Thriller | 1 |
| Artistic Drama | Magical Realism | 1 |
| Mystery Comedy | Mystery | 1 |
| Philosophical Fiction | Magical Realism | 1 |
| Religious Fiction | Mythology | 1 |
| Romantic Fantasy | Fantasy | 1 |

Most predicted genres: Fantasy (13), Space Opera (6), Adventure (5), Post-Apocalyptic (4), Science Fiction (4), Slice of Life (4), Mystery Thriller (3), Mystery (3)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, no adapter (zero-shot) |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 58.0 |
| Wall time, this run (s) | 671.4 |
| Peak VRAM (GB) | 7.25 + 4.61 = 11.86 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 6.94, max 12.42 |
