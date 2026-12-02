# Task 3 · T3-7 — skip the reranker when the hybrid search is confident (offline)

- 86 retrieval questions (same as step 5b); reranker scores saved in step 5b, hybrid features recomputed (hybrid order identical for 86/86).
- Reranking depth 20 costs 0.39 s/passage = 7.8 s per question (step 5b).
- Rule fires → keep hybrid order, no reranker. Otherwise rerank the top 20 as now.

| rule | skip rate | recall@1 | recall@5 | MRR@10 | est. seconds saved per question |
|---|---|---|---|---|---|
| never skip (current, depth 20) | 0% | 0.733 | 0.953 | 0.824 | 0.0 |
| always skip (hybrid only) | 100% | 0.651 | 0.895 | 0.754 | 7.8 |
| agree: top-1 found by both searches | 100% | 0.651 | 0.895 | 0.754 | 7.8 |
| margin >= 0.002 | 21% | 0.721 | 0.930 | 0.797 | 1.6 |
| margin >= 0.004 | 2% | 0.733 | 0.942 | 0.818 | 0.2 |
| margin >= 0.006 | 2% | 0.733 | 0.942 | 0.818 | 0.2 |
| margin >= 0.008 | 2% | 0.733 | 0.942 | 0.818 | 0.2 |
| margin >= 0.01 | 2% | 0.733 | 0.942 | 0.818 | 0.2 |
| agree AND margin >= 0.004 | 2% | 0.733 | 0.942 | 0.818 | 0.2 |
| agree AND margin >= 0.008 | 2% | 0.733 | 0.942 | 0.818 | 0.2 |
