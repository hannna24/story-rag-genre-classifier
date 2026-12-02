# Retrieval evaluation — `questions_lexical.jsonl`

158 questions, source `llm`, k=10. A hit counts when the chunk is from the right story and its paragraph range covers the question's gold paragraph, so chunk sets that cut the stories differently are scored on equal terms.

| configuration | embedder | recall@1 | recall@5 | recall@10 | MRR@10 | story recall@5 | median ms |
|---|---|---|---|---|---|---|---|
| shift/keyword | Qwen/Qwen3-Embedding-0.6B | 0.69 | 0.899 | 0.949 | 0.774 | 0.956 | 1.34 |
| shift/hybrid | Qwen/Qwen3-Embedding-0.6B | 0.69 | 0.899 | 0.949 | 0.774 | 0.956 | 2.26 |

## Breakdown — best configuration (`shift/keyword`)


**By question type**

| group | n | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|---|
| llm | 158 | 0.69 | 0.899 | 0.774 |

**By story type**

| group | n | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|---|
| flash_fiction | 7 | 0.857 | 1.0 | 0.929 |
| full_story | 151 | 0.682 | 0.894 | 0.767 |

**Missed entirely at k=10: 8 of 158**

- `l0028` [llm] Why did Jack and his friends feel it was necessary to fight even though they were the only ones left → story 74895 para 8; story not found
- `l0049` [llm] After the loss of the magical artifact, how does Thomas spend his days in the city? → story 44446 para 17; story not found
- `l0087` [llm] What secret pressure was placed upon Amelia regarding her inheritance? → story 734213 para 5; right story at rank 1
- `l0089` [llm] Why does Jack believe the Syndicate will eventually come back to dominate the city? → story 352800 para 38; right story at rank 1
- `l0101` [llm] Why did Sarah Thompson decide to join the company despite having just been hired? → story 521603 para 1; right story at rank 4
- `l0141` [llm] How did the Guardians uncover a hidden traitor working against their mission? → story 178241 para 4; story not found
- `l0153` [llm] Why did the founders of Willow Creek establish themselves in that specific location? → story 387572 para 8; story not found
- `l0164` [llm] What internal transformation occurs in Thomas as he engages with his studies? → story 636210 para 7; right story at rank 2
