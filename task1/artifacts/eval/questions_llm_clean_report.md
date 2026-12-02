# Retrieval evaluation — `questions_llm_clean.jsonl`

170 questions, source `llm`, k=10. A hit counts when the chunk is from the right story and its paragraph range covers the question's gold paragraph, so chunk sets that cut the stories differently are scored on equal terms.

| configuration | embedder | recall@1 | recall@5 | recall@10 | MRR@10 | story recall@5 | median ms |
|---|---|---|---|---|---|---|---|
| shift/keyword | Qwen/Qwen3-Embedding-0.6B | 0.676 | 0.876 | 0.935 | 0.757 | 0.935 | 0.9 |

## Breakdown — best configuration (`shift/keyword`)


**By question type**

| group | n | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|---|
| llm | 170 | 0.676 | 0.876 | 0.757 |

**By story type**

| group | n | recall@1 | recall@5 | MRR@10 |
|---|---|---|---|---|
| flash_fiction | 7 | 0.857 | 1.0 | 0.929 |
| full_story | 163 | 0.669 | 0.871 | 0.75 |

**Missed entirely at k=10: 11 of 170**

- `l0028` [llm] Why did Jack and his friends feel it was necessary to fight even though they were the only ones left → story 74895 para 8; story not found
- `l0049` [llm] After the loss of the magical artifact, how does Thomas spend his days in the city? → story 44446 para 17; story not found
- `l0053` [llm] What were the political candidates competing for during the tense election season? → story 140331 para 3; right story at rank 3
- `l0083` [llm] What enduring legacy do the heroes of this military fiction leave behind after their battles conclud → story 518196 para 17; story not found
- `l0087` [llm] What secret pressure was placed upon Amelia regarding her inheritance? → story 734213 para 5; right story at rank 1
- `l0089` [llm] Why does Jack believe the Syndicate will eventually come back to dominate the city? → story 352800 para 38; right story at rank 1
- `l0101` [llm] Why did Sarah Thompson decide to join the company despite having just been hired? → story 521603 para 1; right story at rank 4
- `l0122` [llm] What is the ultimate goal of the team as they work to reconstruct society? → story 377725 para 18; story not found
