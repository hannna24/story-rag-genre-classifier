# Task 2 — zero-shot Qwen3.5-4B, test split

No training. Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 200 |
| Accuracy | 0.420 |
| Macro precision | 0.424 |
| Macro recall | 0.424 |
| Macro F1 | 0.383 |
| Genres never predicted | 32 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 175 | 0.434 |
| flash | 25 | 0.320 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Apocalyptic | Post-Apocalyptic | 2 |
| Historical Adventure | Fantasy | 2 |
| Political Satire | Political Drama | 2 |
| Mythic Fiction | Fantasy | 2 |
| Mystery Thriller | Mystery | 2 |
| Survival | Adventure | 2 |
| Paranormal | Supernatural Drama | 2 |
| Techno-Mystery | Science Fiction | 2 |
| Alternate Dimension | Multiverse | 2 |
| Detective Fiction | Mystery | 2 |
| Romantic Fantasy | Fantasy | 2 |
| Fairy Tale | Fantasy | 2 |
| Space Thriller | Space Opera | 2 |
| Science Fiction | Space Opera | 2 |
| Apocalyptic Comedy | Post-Apocalyptic | 2 |

Most predicted genres: Fantasy (24), Mystery (11), Post-Apocalyptic (9), Adventure (9), Space Opera (9), Crime (5), Fairy Tale (5), Political Drama (5)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 6.3 |
| Wall time, this run (s) | 1288.2 |
| Peak VRAM (GB) | 8.55 + 5.90 = 14.45 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 6.37, max 16.62 |
