# Task 3 · step 2 — model / quantization comparison on CPU

- CPU: Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz — 4 cores / 8 threads, 15.8 GB RAM
- llama.cpp build 12845; llama-bench repetitions: 5; wall time 2473 s
- Perplexity text: 10 Task-2 TEST stories, 512-token windows × 20

## Speed (tokens/s, mean ± sd) and quality

| model | file GB | threads | prefill pp512 | decode tg64 | PPL ± se | peak RAM GB (server, 4K ctx) |
|---|---|---|---|---|---|---|
| Qwen3.5-4B-Q4_K_M | 2.55 | 2 | 34.6 ± 0.6 | 4.5 ± 2.1 | 3.299 ± 0.078 | 4.87 |
|  |  | 4 | 43.3 ± 2.1 | 4.6 ± 0.6 |  | |
|  |  | 8 | 47.1 ± 3.8 | 5.4 ± 0.2 |  | |
| Qwen3.5-4B-Q4_0 | 2.41 | 2 | 22.1 ± 1.4 | 5.8 ± 0.5 | 3.339 ± 0.079 | 5.03 |
|  |  | 4 | 30.4 ± 0.9 | 6.1 ± 0.1 |  | |
|  |  | 8 | 37.1 ± 0.7 | 5.9 ± 0.2 |  | |
| Qwen3.5-2B-Q4_K_M | 1.19 | 2 | 90.8 ± 1.3 | 12.6 ± 0.5 | 4.174 ± 0.109 | 2.15 |
|  |  | 4 | 116.6 ± 6.7 | 13.0 ± 0.2 |  | |
|  |  | 8 | 126.7 ± 3.7 | 12.4 ± 0.1 |  | |
| Qwen3.5-2B-Q4_0 | 1.13 | 2 | 62.9 ± 1.8 | 13.6 ± 0.1 | 4.301 ± 0.114 | 2.27 |
|  |  | 4 | 69.0 ± 8.8 | 11.5 ± 1.3 |  | |
|  |  | 8 | 93.0 ± 2.0 | 12.7 ± 0.4 |  | |

## Same grounded questions, every model (gold chunk given, thinking off, temperature 0)

**l0000** — How did Isabella and Giuseppe first meet and fall in love? (chunk 11542_01)

- *Qwen3.5-4B-Q4_K_M* (17.71 s, 284→58 tok): Isabella and Giuseppe first met when she stumbled upon his studio in the city's bustling market, where she was captivated by his paintings and he was smitten by her grace. Their love blossomed immediately upon their eyes meeting, leading to a period of discussing art and dreams together.
- *Qwen3.5-4B-Q4_0* (18.99 s, 284→58 tok): Isabella and Giuseppe first met when she stumbled upon his studio in the bustling city market, where they instantly fell in love at first sight after exchanging captivated glances. Their romance blossomed over the following weeks as they spent countless hours discussing art, life, and their dreams together.
- *Qwen3.5-2B-Q4_K_M* (6.93 s, 284→57 tok): Isabella and Giuseppe first met in a bustling city market, where Isabella was captivated by Giuseppe's paintings and immediately fell in love with his grace. Their connection blossomed quickly, but Isabella's father, Antonio, forbade their relationship and threatened to disown her.
- *Qwen3.5-2B-Q4_0* (7.37 s, 284→47 tok): Isabella and Giuseppe fell in love at first sight after Isabella stumbled upon Giuseppe's studio in the city's bustling market. Their connection was deepened by their shared passion for art and their subsequent hours discussing life and dreams together.

**l0004** — Who is the mysterious mastermind behind the heart-related assassinations that the investigators are now trying to stop? (chunk 26776_05)

- *Qwen3.5-4B-Q4_K_M* (12.38 s, 303→23 tok): The mysterious mastermind behind the heart-related assassinations is an enigmatic figure known only as "The Architect."
- *Qwen3.5-4B-Q4_0* (14.19 s, 303→23 tok): The mysterious mastermind behind the heart-related assassinations is an enigmatic figure known only as "The Architect."
- *Qwen3.5-2B-Q4_K_M* (5.11 s, 303→33 tok): The mysterious mastermind behind the heart-related assassinations is "The Architect," a figure who orchestrated a series of killings to control the world's most powerful people.
- *Qwen3.5-2B-Q4_0* (5.91 s, 303→24 tok): The mysterious mastermind behind the heart-related assassinations is "The Architect," a figure known only to the investigators.

**l0005** — What assistance did Oculus offer to the council to help them prepare for the upcoming conflict? (chunk 418200_08)

- *Qwen3.5-4B-Q4_K_M* (11.5 s, 296→24 tok): Oculus offered to help the council gather information about their enemy and train them in the arts of war and diplomacy.
- *Qwen3.5-4B-Q4_0* (17.03 s, 296→45 tok): Oculus offered to help the council gather information about their enemy and train them in the arts of war and diplomacy. This preparation allowed the council to grow stronger and more confident in their abilities to protect Whisker Woods.
- *Qwen3.5-2B-Q4_K_M* (5.45 s, 296→36 tok): Oculus offered the council his assistance in gathering intelligence about their enemy Vulpes and provided training in the arts of war and diplomacy to better equip them for the upcoming conflict.
- *Qwen3.5-2B-Q4_0* (6.32 s, 296→28 tok): Oculus offered to assist the council by gathering intelligence about the enemy Vulpes and training them in the arts of war and diplomacy.

**l0006** — What was the most anticipated event at the annual town festival? (chunk 764757_00)

- *Qwen3.5-4B-Q4_K_M* (9.2 s, 254→17 tok): The most anticipated event at the annual town festival was the grand cake cutting ceremony.
- *Qwen3.5-4B-Q4_0* (11.59 s, 254→17 tok): The most anticipated event at the annual town festival was the grand cake cutting ceremony.
- *Qwen3.5-2B-Q4_K_M* (4.5 s, 254→28 tok): The most anticipated event at the annual town festival was the grand cake cutting ceremony, where a giant cake was prepared for everyone to enjoy.
- *Qwen3.5-2B-Q4_0* (4.96 s, 254→23 tok): The most anticipated event was the grand cake cutting ceremony, where a giant cake was prepared for everyone to enjoy.

**l0008** — How did the legend of Alaric transform the city of Aeternum from a place of despair into a symbol of freedom? (chunk 526249_07)

- *Qwen3.5-4B-Q4_K_M* (15.54 s, 250→53 tok): The legend transformed the city by turning it from a place of darkness into a beacon of light and freedom, serving as a symbol of hope for generations. This change was attributed to the power of heroes and the indomitable spirit of those who stood against tyranny.
- *Qwen3.5-4B-Q4_0* (18.44 s, 250→58 tok): The legend transformed the city by turning it from a place of darkness into a beacon of light and freedom, serving as a testament to the power of heroes and the indomitable spirit of those who stood against tyranny. This story became a symbol of hope and inspiration passed down through generations.
- *Qwen3.5-2B-Q4_K_M* (7.96 s, 250→65 tok): Alaric's unwavering duty to protect and serve the people of Aeternum, symbolized by his golden amulet, inspired generations to stand against tyranny. His legacy transformed the city from a place of despair into a beacon of hope and freedom, serving as an enduring testament to the power of heroes.
- *Qwen3.5-2B-Q4_0* (6.82 s, 250→49 tok): Alaric's unwavering duty to protect and serve the people of Aeternum, symbolized by his golden amulet, ignited a spirit of hope that transformed the city from a place of despair into a beacon of freedom.

## What this tells us (written after the run)
- **Q4_0 does not pay off on this CPU.** For the 4B it decodes slightly faster (≈ 6 vs 5 tok/s) but prefills 25–35% slower (30 vs 43 tok/s at 4 threads), so every real request was slower end to end (probe wall time 11.6–19.0 s vs 9.2–17.7 s); perplexity is also slightly worse (3.339 vs 3.299). The 2B shows the same pattern. → **Q4_K_M stays the quantization.**
- **Qwen3.5-2B Q4_K_M is ≈ 2.6× faster in both phases** (prefill 117 vs 43 tok/s, decode 13 vs 5 tok/s at 4 threads), needs less than half the RAM (2.15 vs 4.87 GB) and answered all 5 grounded probes correctly, in 4.5–8.0 s instead of 9.2–17.7 s.
- **But the 2B is clearly weaker as a language model:** perplexity 4.17 vs 3.30 on unseen stories (+26%, far outside the ± 0.1 standard errors). The probes are easy (answer in the given chunk); harder cases (router JSON, multi-fact questions, "not in the story") decide it → measured in step 4 on the QA subset.
- **Consequence for Task 2:** the genre adapter was trained on the 4B. Moving to the 2B means retraining it (~1–2 h on Kaggle) and losing "one model for both tasks" unless both tasks move. So the 4B stays the reference; the 2B is the speed option to be justified (or rejected) by step 4's quality numbers.
- Decode stays flat across 2/4/8 threads for every model (bandwidth bound); prefill keeps gaining up to 8 threads. Deployment setting: 4–8 threads per model instance.
