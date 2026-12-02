# Retrieval evaluation — `questions_llm.jsonl`

200 questions, source `llm`, k=10. A hit counts when the chunk is from the right story and its paragraph range covers the question's gold paragraph, so chunk sets that cut the stories differently are scored on equal terms.

| configuration | embedder | recall@1 | recall@5 | recall@10 | MRR@10 | story recall@5 | median ms |
|---|---|---|---|---|---|---|---|
| shift/hybrid | Qwen/Qwen3-Embedding-0.6B | 0.69 | 0.91 | 0.955 | 0.787 | 0.955 | 75.41 |
| greedy/hybrid | Qwen/Qwen3-Embedding-0.6B | 0.7 | 0.91 | 0.945 | 0.787 | 0.945 | 77.05 |
| shift/keyword | Qwen/Qwen3-Embedding-0.6B | 0.71 | 0.895 | 0.94 | 0.785 | 0.945 | 1.52 |
| greedy/keyword | Qwen/Qwen3-Embedding-0.6B | 0.69 | 0.885 | 0.94 | 0.774 | 0.935 | 1.43 |
| shift/dense | Qwen/Qwen3-Embedding-0.6B | 0.535 | 0.785 | 0.85 | 0.645 | 0.84 | 74.36 |
| greedy/dense | Qwen/Qwen3-Embedding-0.6B | 0.535 | 0.785 | 0.865 | 0.639 | 0.84 | 74.88 |

## Breakdown — best configuration (`shift/hybrid`)


**By question type**

| group | n | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|---|
| llm | 200 | 0.69 | 0.91 | 0.787 |

**By story type**

| group | n | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|---|
| flash_fiction | 8 | 0.875 | 1.0 | 0.938 |
| full_story | 192 | 0.682 | 0.906 | 0.781 |

**Missed entirely at k=10: 9 of 200**

- `l0001` [llm] What dangerous entity is trying to erase all magic and bring the world to an end? → story 808229 para 4; story not found
- `l0049` [llm] After the loss of the magical artifact, how does Thomas spend his days in the city? → story 44446 para 17; story not found
- `l0050` [llm] Who is the formidable adversary that the investigators encountered during their search? → story 86912 para 6; story not found
- `l0053` [llm] What were the political candidates competing for during the tense election season? → story 140331 para 3; right story at rank 1
- `l0083` [llm] What enduring legacy do the heroes of this military fiction leave behind after their battles conclud → story 518196 para 17; story not found
- `l0087` [llm] What secret pressure was placed upon Amelia regarding her inheritance? → story 734213 para 5; right story at rank 1
- `l0122` [llm] What is the ultimate goal of the team as they work to reconstruct society? → story 377725 para 18; story not found
- `l0153` [llm] Why did the founders of Willow Creek establish themselves in that specific location? → story 387572 para 8; story not found
