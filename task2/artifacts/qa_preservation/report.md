# Task 2 — Task 1 question answering before / after classification training

Adapter: `task2/artifacts/qlora_3ep/adapters/epoch_3`. 40 Task 1 end-to-end cases (stratified subset of the 81-case set), full answers, greedy decoding, no LLM judge. Script: `task2/src/4_qa_preservation.py`.

## 1. Raw model output (next-token logits on fixed prompts)

| Prompt | max abs. difference A vs B | max abs. difference A vs C |
|---|---|---|
| 1 | 0 | 1.53 |
| 2 | 0 | 6.73 |
| 3 | 0 | 4.25 |

## 2. Task 1 metrics

| | A: base (no adapter) | B: adapter loaded, switched off | C: adapter on |
|---|---|---|---|
| Pass (all checks) | 95% (n=40) | 95% (n=40) | 92% (n=40) |
| Route correct | 100% (n=40) | 100% (n=40) | 98% (n=40) |
| Recall@5 (gold paragraph in top-5 chunks) | 100% (n=2) | 100% (n=2) | 100% (n=2) |
| MRR@10 | 0.667 (n=2) | 0.667 (n=2) | 0.667 (n=2) |
| Answer checks | 96% (n=27) | 96% (n=27) | 93% (n=27) |
| Key facts found (mean) | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) |
| Over-refusals | 8% (n=12) | 8% (n=12) | 0% (n=13) |
| Router fallbacks | 2 | 2 | 1 |
| Errors | 0 | 0 | 0 |
| Median seconds / question | 5.0 | 5.2 | 6.8 |
| Peak VRAM (GB, sum of GPUs) | 11.21 | 11.34 | 11.15 |
| Peak RAM (MB, process maximum so far — not reset between modes) | 6107.4 | 6107.4 | 6107.4 |

Faithfulness was not judged (no LLM judge, to save GPU time). Where mode B's answers are identical to mode A's word for word (section 3), its faithfulness is identical by construction.

## 3. Same as mode A, question by question

| Mode | Same route | Same answer text |
|---|---|---|
| B | 40 / 40 | 40 / 40 |
| C | 37 / 40 | 25 / 40 |

## 4. How the answers change with the adapter on (first 8 differences)

**whats the genre of eldorias enchanted whispers**
- A (metadata): "Eldoria's Enchanted Whispers" (297904) is Fantasy.
- C (detail): The genre of "Eldoria's Enchanted Whispers" is Fantasy. (Eldoria's Enchanted Whispers, 297904)

**How did the group of three overcome the dangerous environments and hostile creatures they encountered during their journey through the Ming Dynasty?**
- A (detail): In "The Chronicles of the Golden Phoenix," the group overcame dangerous environments and creatures by braving treacherous deserts and forests, deciphering an ancient prophecy to locate a hidden tomb, and fighting valiantly against undead warriors and a dark sorcerer. (The Chronicles of the Golden Ph
- C (detail): In "The Chronicles of the Scarlet Phoenix," the trio overcame challenges by uniting their skills: Jialuo and Li Mei faced warriors, while Zhang Daqian provided martial arts knowledge to counter the Shadow Clan and warlord Wu Shen. In "The Chronicles of the Golden Phoenix," Li Wei, Wang Jian, and Zhu

**Why did Lyra attempt to remind Aquila about their pact?**
- A (detail): Lyra attempted to remind Aquila of their pact because she was saddened by his transformation into an arrogant and selfish man who neglected his duties as a protector of the sea. (Tales of the Unlikely Heroes, 487585)
- C (detail): Lyra tried to remind Aquila of their pact because his newfound wealth had corrupted him, making him arrogant and selfish while neglecting his duties as a protector of the sea. (Tales of the Unlikely Heroes, 487585)

**In "The Vanishing Secrets", what happens to The Chameleon?**
- A (detail): In "The Vanishing Secrets," Alexandra and Maxwell trap The Chameleon in a beam of sunlight, which weakens its form and causes it to vanish. (The Vanishing Secrets, 769020)
- C (detail): In "The Vanishing Secrets", The Chameleon is lured to an abandoned warehouse where it is exposed to sunlight, weakening its shape-shifting abilities and causing it to vanish. (The Vanishing Secrets, 769020)

**Tell me about The Chameleon in story 769020.**
- A (detail): In story 769020, The Chameleon is a shape-shifting entity that has terrorized the city for centuries by feeding on the fear and despair of its victims. It was revealed to be the mysterious figure encountered by all the disappearances, and it eventually appeared in the form of a man in a business sui
- C (detail): In story 769020, The Chameleon is a shape-shifting entity that terrorizes the city by feeding on fear and despair, appearing as a mysterious figure before each victim's disappearance. It is ultimately defeated when Maxwell and Alexandra expose its true form—a monstrous creature with multiple eyes an

**Why did he do that?**
- A (detail): Thorn's grandfather helped Thorn on his quest to find the Sword of Eldoria because he saw the determination in Thorn's eyes and agreed to assist him in protecting Eldoria from evil forces. (Eldoria's Enchanted Whispers, 297904)
- C (detail): Thorn's grandfather helped him on his quest to find the Sword of Eldoria because he was a wise former adventurer who wanted to pass down his knowledge and help his grandson protect Eldoria from evil forces. (Eldoria's Enchanted Whispers, 297904)

**What are their names?**
- A (detail): The Winstons' children are named Emily and Daniel.
- C (detail): The Winstons' children are named Emily and Daniel. (Willowbrook Manor's Ghostly Echoes, 523790)

**Who is Amelia in 457580?**
- A (detail): In story 457580, Amelia is Dr. Amelia Hart, a brilliant astrophysicist and the lead scientist at the Cosmic Rift Exploration Agency's headquarters on Luna. (The Chronicles of the Cosmic Rift, 457580)
- C (detail): Amelia is Dr. Amelia Hart, a brilliant astrophysicist and lead scientist at the Cosmic Rift Exploration Agency (CREA). (The Chronicles of the Cosmic Rift, 457580)

