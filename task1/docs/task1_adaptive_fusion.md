# Task 1 — experiment: the retrieval approach of the notebook `task1_organized`, tested on our questions

Status: **run 2026-12-01 on Kaggle; result: rejected (see "Result" at the end).** The design, the rule and the caveats below were fixed before any number was produced.

## Why
A separate Task 1 notebook (`task1_organized.ipynb`, 168 cells, not written in this project) finds stories in a different way from ours, and
reports good numbers on its own questions. We asked: **on our questions, is its approach better?** The request was to test the approach only,
**without re-chunking**: so its search is run on our chunks and our vectors, and nothing is rebuilt.

## The approach (copied as faithfully as possible, nothing tuned or improved; `src/retrieval/adaptive_fusion.py`)
1. BM25 (Okapi, k1 1.5, b 0.75) over the chunks: words and numbers in lower case, NLTK English stopwords removed, Porter stems.
2. Dense search: cosine of the question's Qwen3-Embedding vector with the chunk vectors.
3. Each chunk ranking becomes a **story** ranking (a story sits where its best chunk is; top 50 stories; the dense list from its top 300 chunks).
4. The two story lists are joined by weighted reciprocal-rank fusion (k = 60). BM25 counts 1; the dense list counts **w, which is adaptive**:
   BM25 confidence = best story score / second-best story score; if it is at least T = 1.4 (the question probably has a rare matching word,
   such as a name) w = 0.5, otherwise w = 5. T and the two weights are what the notebook tuned on half of its own stories.

No reranker; the story cards (summaries) are not used in the search (the notebook measured them and left them out). After the search that notebook
gives whole stories to its LLM.

How ours differs: BM25 (top 30) and dense (top 30) over chunks, equal-weight fusion at chunk level, then a cross-encoder reranker (gte) and the top
chunks with their neighbours go to the LLM.

## What is tested
* **Questions:** our 106 paired items of the harder set, each in its three phrasings (original / reworded / no name) = 318 questions. The 61
  items gte was chosen on and the 45 held-out ones are also reported apart. The false-premise questions are not used (no gold story to find).
* **Search:** the approach on our 7,037 chunks and the index's own Qwen3-Embedding vectors; BM25 over our `embed_text` (title / genre / section
  header + body, like the notebook's "Title | Genre | ID + body").
* **Yardstick:** the approach finds stories, so: **is the right story first (hit@1), and is it among the first five (hit@5)?** Our own pipeline is
  scored the same way from the retrieval results already saved (its stories in the order their best chunk appears), so no GPU is needed for it.
* **Variants on the same questions:** BM25 alone; dense alone; fused with a fixed dense weight 1, 3, 5 (the notebook's own baselines); the
  **approach** (adaptive, its settings); ours without a reranker; ours with bge-reranker-base; ours with gte-reranker-modernbert-base (today).
* **As the notebook itself did:** the three settings re-tuned by its grid on the first half of OUR questions (the 61 selection pairs) and
  reported on the second half (the 45 held-out pairs).

## Rule (set before the run)
"A beats B" means: **on the reworded + no-name questions (212) A's hit@1 is at least 5 points higher than B's, with exact McNemar p < 0.05, and on the
original questions (106) A's hit@1 is not more than 2 points lower.**
* **Q1 — is the approach better than today's pipeline?** A = the approach, B = ours with gte.
* **Q2 — does adaptive weighting help on our questions?** A = adaptive, B = fused with equal weights (dense weight 1), the notebook's own baseline.

What each answer leads to. Q1 yes: the approach is better at finding stories than ours; the next step would be to compare its prompts (whole
stories) with ours on answers, not to adopt it blindly. Q1 no and Q2 yes: the adaptive weight is worth testing as our first stage in front of the
gte reranker (a new test, on passage recall, with its own rule). Both no: recorded as tested and not adopted, like the story-level search.

## Also reported (not decision criteria)
hit@5 and hit@1 for every variant and phrasing; every paired comparison with exact McNemar p; the two splits apart; how often BM25 is confident on
our question types (the notebook's medians on its own questions were 1.89 named, 1.59 unnamed, 1.41 thematic, about 1.1 paraphrased); the
tuning redone on our data; the speed of the approach itself.

## Caveats known before the run
* Not re-chunked on purpose: the test is of the fusion approach, not of the notebook's chunking (330 tokens, sentence-aware) against ours
  (256, topic-shift cuts). Its numbers on its own chunks may differ.
* The notebook's settings were tuned on questions an LLM wrote from the chunks (they reuse 80–87% of the story's own words, which favours BM25).
  Whether they transfer to our harder, reworded and no-name questions is exactly what is tested; the re-tuning shows what our data would pick.
* The yardstick is about stories. If the whole story goes to the LLM, "the right story is first" means the right passage is in the prompt, at a
  longer prompt (a story is up to 3,668 tokens against about 2,000 for ours).
* Our pipeline's stories come from its 60-chunk candidate pool: a story outside the pool cannot be ranked (rank "absent"), as in real use.
* Claude wrote our questions, and 106 pairs give wide intervals for differences of a few points.

## Files
`src/retrieval/adaptive_fusion.py` (the approach), `src/eval/score_adaptive_fusion.py` (the experiment and the report), `notebooks/kaggle_adaptive_fusion.ipynb`
+ `artifacts/colab/story-ai_kaggle_adaptive.zip` (built by `notebooks/build_kaggle_adaptive.py`). Outputs in `artifacts/eval/adaptive/`:
`adaptive_analysis.md` / `.json`, `adaptive_scores.jsonl`, `query_vectors.npz`, `adaptive_run_info.json`. Tested before the run on tiny fake data (the
fusion maths by hand, the confidence, the adaptive weight, the report and the rule in both directions); the experiment itself was not run
locally.

## Result (Kaggle T4, 2026-12-01: 318 questions, 41 s to embed them, 59 s for the whole test; report copied from the notebook's output)
**The rule says NO to both questions.**
* **Q1 — better than today's pipeline (hybrid + gte)? NO.** Reworded + no name, hit@1 **84% → 54%** (−30.7 points; ours only right for 71 questions, the approach
  only for 6; p < 0.0001); original **97% → 84%** (−13.2 points; 15 against 1). The rule needed +5 points on the hard questions and at most −2 on the original ones.
* **Q2 — adaptive weighting better than equal weights? NO.** Reworded + no name, hit@1 53% → 54% (+0.5 points, p = 1); original 88% → 84% (−3.8 points).

| hit@1 / hit@5 | original | reworded | no name | reworded + no name |
|---|---|---|---|---|
| BM25 alone | 92% / 96% | 42% / 59% | 38% / 65% | 40% / 62% |
| dense alone | 71% / 87% | 48% / 80% | 42% / 73% | 45% / 76% |
| fused, dense weight 1 | 88% / 96% | 56% / 82% | 51% / 81% | 53% / 82% |
| **the approach (adaptive, the notebook's settings)** | 84% / 96% | 55% / 83% | 53% / 76% | 54% / 80% |
| ours: hybrid, no reranker | 86% / 97% | 58% / 84% | 48% / 80% | 53% / 82% |
| ours: + bge reranker (before) | 88% / 99% | 56% / 84% | 46% / 83% | 51% / 83% |
| ours: + gte reranker (today) | 97% / 99% | 85% / 94% | 84% / 96% | 84% / 95% |

What the numbers say:
1. **The approach is about as good as our own search without a reranker** (54% / 80% against 53% / 82% on the hard questions, p = 1) **and as with the old bge reranker** (p = 0.59). Everything
   it lacks against today's pipeline is the gte reranker, which takes the same candidates from 53% to 84% (p < 0.0001). The approach does beat dense search alone (45% → 54%, p = 0.002), which is
   what fusing BM25 with it is for.
2. **The adaptive weight did not transfer.** It trusts BM25 (dense weight 0.5) only when BM25 is confident (best story score at least 1.4 times the second). That is true for 61% of our
   original questions but only 13–14% of the reworded and no-name ones (median confidence 1.09–1.10, against 1.41–1.89 on the notebook's own questions, which reuse 80–87% of the story's words). So
   on the hard questions it is fixed weight 5 (52% against 54%), and on the original questions it is worse than BM25 alone (84% against 92%) and than equal weights (88%).
3. **Re-tuning on our data changes nothing** (best on our 61 pairs: T = 1.2; on the 45 held-out pairs original 89% / reworded 62% / no name 51% against 87% / 60% / 53% with the notebook's settings;
   equal weights 91% / 56% / 51%).
4. **Cost:** the approach itself takes a median of 29 ms per question (p95 51 ms) before embedding the question, much less than a reranker, but it is 30 points worse where it matters.
Not measured: the notebook's cards and its router, its answering with whole stories, and its own questions (not available here).

## Decision
**Not adopted. Today's pipeline stays.** Both answers are no, so by the rule written before the run there is nothing to follow up (no first-stage swap to test in front of the gte reranker). Recorded as tested
and rejected, like the story-level search and the window augmentation. Only the printed report was kept; `adaptive_results.zip` (the per-question ranks) was not downloaded.
