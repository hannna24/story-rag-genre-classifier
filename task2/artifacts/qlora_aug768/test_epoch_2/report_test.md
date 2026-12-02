# Task 2 — Qwen3.5-4B + adapter `task2/artifacts/qlora_aug768/adapters/epoch_2`, test split

Constrained greedy decoding over the 99 genre names; story text only (no title). Script: `task2/src/2_zero_shot.py`.

| Metric | Value |
|---|---|
| Stories | 200 |
| Accuracy | 0.675 |
| Macro precision | 0.680 |
| Macro recall | 0.672 |
| Macro F1 | 0.645 |
| Genres never predicted | 7 of 99 |

| Population | Stories | Accuracy |
|---|---|---|
| full | 175 | 0.691 |
| flash | 25 | 0.560 |

Most frequent confusions (gold → predicted):

| Gold | Predicted | Count |
|---|---|---|
| Steampunk Fantasy | Steampunk | 2 |
| Paranormal | Horror | 2 |
| Techno-Mystery | Techno-Thriller | 2 |
| Comedy | Humor | 2 |
| Post-Apocalyptic | Apocalyptic | 2 |
| Science Fiction | Space Opera | 2 |
| Folklore | Dreamlike | 1 |
| Inspirational | Biographical | 1 |
| Philosophical Fiction | Inspirational | 1 |
| Spy Fiction | Espionage | 1 |
| Supernatural Comedy | Paranormal | 1 |
| Supernatural Drama | Romantic Fantasy | 1 |
| Historical Fiction | Historical Adventure | 1 |
| Space Opera | Space Thriller | 1 |
| Apocalyptic | Post-Apocalyptic | 1 |

Most predicted genres: Historical Adventure (6), Horror (6), Steampunk (5), Space Exploration (5), Apocalyptic (4), Dreamlike (4), Mythic Fiction (4), Humor (4)

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_aug768/adapters/epoch_2` |
| Hardware | Tesla T4, Tesla T4 |
| Model load (s) | 58.3 |
| Wall time, this run (s) | 1439.5 |
| Peak VRAM (GB) | 8.63 + 5.95 = 14.58 |
| torch / transformers | 2.11.0+cu130 / 5.24.1 |
| Seconds per story | median 7.22, max 18.73 |
