# Retrieval evaluation — `questions_paraphrased.jsonl`

12 questions, source `llm`, k=10. A hit counts when the chunk is from the right story and its paragraph range covers the question's gold paragraph, so chunk sets that cut the stories differently are scored on equal terms.

| configuration | embedder | recall@1 | recall@5 | recall@10 | MRR@10 | story recall@5 | median ms |
|---|---|---|---|---|---|---|---|
| shift/keyword | Qwen/Qwen3-Embedding-0.6B | 0.5 | 0.583 | 0.75 | 0.534 | 0.667 | 1.5 |
| shift/hybrid | Qwen/Qwen3-Embedding-0.6B | 0.5 | 0.583 | 0.75 | 0.534 | 0.667 | 1.96 |

## Breakdown — best configuration (`shift/keyword`)


**By question type**

| group | n | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|---|
| llm | 12 | 0.5 | 0.583 | 0.534 |

**By story type**

| group | n | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|---|
| full_story | 12 | 0.5 | 0.583 | 0.534 |

**Missed entirely at k=10: 3 of 12**

- `l0053` [llm] What were the political candidates competing for during the tense election season? → story 140331 para 3; right story at rank 3
- `l0083` [llm] What enduring legacy do the heroes of this military fiction leave behind after their battles conclud → story 518196 para 17; story not found
- `l0122` [llm] What is the ultimate goal of the team as they work to reconstruct society? → story 377725 para 18; story not found
