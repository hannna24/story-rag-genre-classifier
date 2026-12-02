# Task 1 — Story chatbot: overview

This page summarises the whole Task 1 design and its evidence. Each section links to the detailed record, which holds
the alternatives considered, the trade-offs and the full numbers.

| Topic | Detailed record |
|---|---|
| What the data actually contains | [`task1_dataset_report.md`](task1_dataset_report.md) |
| How stories are cut into chunks, and why | [`task1_chunking_decisions.md`](task1_chunking_decisions.md), [`task1_chunking_report.md`](task1_chunking_report.md) |
| Per-chunk metadata (names, flags, navigation) | [`task1_chunk_metadata_report.md`](task1_chunk_metadata_report.md) |
| LLM and embedding model choice, VRAM budget | [`model_selection.md`](model_selection.md) |
| Retrieval measurements (recall@5, reranker, latency, GPU memory) | [`task1_retrieval_eval.md`](task1_retrieval_eval.md) |
| Chatbot architecture, router, test runs, bugs found | [`task1_chatbot.md`](task1_chatbot.md) |
| **Example questions and the chatbot's real answers** (every question type, failures included) | [`task1_examples.md`](task1_examples.md) |
| Harder questions (reworded, no names, false premises) | [`task1_hard_questions.md`](task1_hard_questions.md) |
| Reranker switch bge → gte: test, confirmation, answers check, regression check | [`task1_reranker_test.md`](task1_reranker_test.md), [`task1_reranker_e2e.md`](task1_reranker_e2e.md), [`task1_reranker_regression.md`](task1_reranker_regression.md) |
| Experiments tried and not adopted | [`task1_story_level_search.md`](task1_story_level_search.md), [`task1_adaptive_fusion.md`](task1_adaptive_fusion.md), [`task1_story_expansion.md`](task1_story_expansion.md) |

## 0. Assumptions
Where the brief and the data disagree, or the brief leaves a choice open, this is what we decided (evidence in
[`task1_dataset_report.md`](task1_dataset_report.md)):

| Brief or ambiguity | What we assumed / decided | Why |
|---|---|---|
| "1,000 stories" | **999 stories.** Row id 308506 is the prompt that generated the dataset, not a story: kept in the metadata (`valid: false`), left out of every index | answering from it would invent a "story" |
| "100 genres" | **99 genres.** Two genre slots are both "Historical Adventure" (20 stories; every other genre has 10) | counted in the data; Task 2 is therefore a 99-class problem |
| "What is the story with ID 523 about?" | **No story has id 523.** Ids are random (1,328–998,783), not row numbers; the chatbot says so and does not map 523 to row 523 | guessing a row would give a confident wrong answer |
| Titles identify stories | **Not always**: two titles are each carried by two different stories (735471 / 623181, 320505 / 632633; each pair differs only in capitalization); the chatbot asks which one | the brief's "Summarize the story titled …" is ambiguous for these |
| Answers "based on the actual story content" | The chatbot answers only from passages it retrieved and says "I can't find that in these stories" otherwise; it does not use the LLM's general knowledge | the brief asks for answers that exist in the stories |
| Defective stories | 9 stories end mid-sentence and 2 carry alternative endings; the LLM is told so, and alternative endings are never presented as the real ending | source defects, not ours to repair |
| "Any question" | Questions about the dataset itself (counts, lists, genres, ids) are answered exactly from SQLite, not from retrieved text | vector search can only approximate a count or a list |

## 1. The problem, as the data shapes it
The brief asks for a chatbot that answers *any* question about *any* of the 1,000 stories. Checking the data first
changed the design:

- **Not every question is a text question.** "Stories in the Science Fiction genre", "the story with ID 523" and
  "how many Fantasy stories" have exact answers in the metadata. Vector search would only approximate them.
- **The stories sound alike.** All the stories are LLM-generated, so they share their phrasing. What tells them apart
  is their proper names (characters, places). That is why keyword search (BM25) stays in the pipeline next to dense
  vectors.
- **The data has defects the chatbot must handle honestly** (all verified, see the dataset report):
  - 999 valid stories, not 1,000: id 308506 is the leaked generation prompt.
  - 99 genres, not 100: "Historical Adventure" fills two slots of the genre cycle.
  - IDs are random (1,328–998,783), so the brief's "ID 523" does not exist. The chatbot says so instead of guessing.
  - Two titles are each shared by two different stories.
  - 9 stories end mid-sentence.
  - 2 stories carry a set of alternative endings.
- **Two populations.** Rows 0–899 are full stories (median about 1,230 tokens, max 3,668). Rows 900–999 are flash fiction
  (125–285 tokens). The longest story fits easily in the LLM's context, so "summarise story X" can read the whole story.

## 2. Architecture
![Task 1 architecture: offline indexing, then the LLM router and its five routes](figures/architecture.svg)

The same in text:
```
                         ┌─ METADATA  (id / genre / count / list / stats) ─► SQLite ─► template answer, no LLM
                         ├─ CLARIFY   (shared title, name in many stories) ─► ask which story
question ─► router ──────┼─ STORY     (summarise / what is X about) ─► whole story text ─► LLM
 (Qwen3.5-4B, JSON;      ├─ THEME     ("a story about adventure and friendship") ─► story vectors ─► ranked titles
  every id/title/genre/  └─ DETAIL    ─► BM25 + dense (RRF, 30 + 30) ─► gte-reranker-modernbert-base
  name checked in SQLite)               ─► top chunks ± 1 neighbour ─► LLM, answering only from the passages
```

**Offline indexing (`src/indexing/`, steps 1–6).** Clean the stories. Cut them into chunks of about 256 tokens made of
whole paragraphs, with a 1–2 sentence overlap. Each chunk is embedded with a `Title / Genre / Section` header.
Add metadata per chunk (character and place names, flags for truncated stories and alternative endings). Then build:
- one SQLite database (stories, chunks, entities);
- a BM25 keyword index;
- Qwen3-Embedding-0.6B vectors for 7,037 chunks and 999 whole stories.

**Online (`src/retrieval/`, `src/chatbot/`).** The answer LLM routes every question (`llm_router.py`): it returns a
small JSON route, and every id, title, genre and name in it is checked in SQLite (`db_checks.py`) before use.
The database alone decides that an id is missing, a title is shared or a name is ambiguous. Of the five paths, only
DETAIL and STORY call the LLM a second time to write the answer. Answers cite their sources as "(Title, id)". The app (`src/chatbot/app.py`) has three modes: Chat is the pipeline above (detail question median 14.1 s on a T4: router 4.95 s, search and rerank 0.26 s, LLM answer 8.9 s; other routes 3.6–4.8 s); Lookup answers an id, genre or title straight from SQLite in 0.03–10 ms with no model; Summarize reads a story's pre-written summary from `summaries.db` in under 1 s with no model.

## 3. Key decisions
| Decision | Chosen | Main alternatives | Evidence / reason |
|---|---|---|---|
| System shape | router + specialised paths | plain RAG for everything; LLM agent with tools | plain RAG cannot count or list exactly; an agent needs ≥ 2 LLM calls per question, which a CPU deployment (Task 3) cannot afford |
| Answer LLM | **Qwen3.5-4B**, bf16, thinking off, greedy | Qwen3.5-9B, Qwen3.5-2B, Gemma 4 E4B, Phi-4-mini, Llama 3.2 3B | strongest sub-10B model except the 9B; the 9B (~19 GB bf16) leaves no room for Task 2 in 24 GB; long context (262K) fits whole stories; Apache 2.0; GGUF builds exist for CPU; 2B is the drop-in fallback (same tokenizer and template) |
| One model for both tasks | Task 2 = LoRA adapter on the same base, switched on only for classification | a second model | QA always runs on the untouched base weights, so classification training cannot degrade QA; measured in Task 2: with the adapter loaded and switched off, logits differ by 0.0 and 40/40 answers are word-for-word identical |
| Embedder | **Qwen3-Embedding-0.6B** (1024-d) | opensearch-neural-embed-v1, EmbeddingGemma, bge-small, all-MiniLM-L6-v2 | best proven small model; all-MiniLM is ruled out because chunks exceed its 256-token limit |
| Chunking | whole paragraphs to ~256 tokens (max 400), never cut a sentence, 1–2 sentence overlap, cut at the biggest topic shift | fixed-size windows; greedy paragraph packing | the topic-shift and greedy cuts tie on retrieval (recall@5 0.910 vs 0.910), so the write-up does not claim the shift cut helps |
| Retrieval | hybrid BM25 + dense (RRF, 30 + 30) → **gte-reranker-modernbert-base** (bge-reranker-base until 2026-12-01) | keyword only; dense only; wider fusion pool; Qwen3-Reranker-0.6B; bge-reranker-v2-m3; story-level search; adaptive fusion; story expansion | tables in §4 |
| Context to the LLM | small-to-big: hit chunk ± 1 neighbour for facts; whole story for summaries | top-k chunks only | facts need surrounding sentences; summaries need the ending |
| Router | **LLM only**, every extracted value validated against SQLite | rules only (kept as the eval baseline); hybrid rules fast path + LLM (previous design) | rules broke on phrasings nobody had written a rule for (rules 86% vs LLM-routed hybrid 94% end to end, §4); the fast path was dropped so one router decides every question ([decision](task1_chatbot.md#router-decision-llm-only-2026-11-28)) |

## 4. Results
**Retrieval** — 170 LLM-written questions, each tied to a gold paragraph. Measured on a T4.

| Search | recall@5 | MRR@10 | Median latency |
|---|---|---|---|
| Keyword (BM25) | 0.876 | 0.757 | 1 ms |
| Hybrid (RRF, 30 + 30) | 0.894 | 0.768 | 76 ms |
| Hybrid → Qwen3-Reranker-0.6B | 0.947 | 0.827 | 1,913 ms |
| **Hybrid → bge-reranker-base (chosen first; replaced by gte, below)** | **0.953** | **0.828** | **306 ms** |

- Keyword search beats dense search: the names separate the stories.
- Dense search finds the right chunk (95% in its top 50) but ranks it low. A cross-encoder reranker fixes the ranking.
- bge-reranker-base matches Qwen3-Reranker-0.6B (1 question apart) and is 6× faster. These 170 questions reuse
  the story's names, so keyword search finds them easily.

**Harder questions** — the same facts asked reworded and with no names (302 questions written and checked by
separate Claude agents, [`task1_hard_questions.md`](task1_hard_questions.md)). bge-reranker-base fell to recall@5
0.98 / 0.57 / 0.36 (original / reworded / no name). gte-reranker-modernbert-base, chosen by a rule fixed before the
run, gives **0.98 / 0.77 / 0.74**, and was confirmed on 45 unseen paragraphs (0.98 / 0.89 / 0.67). On the
answers, judged blind by two Claude judges who agree on 96%: correct answers on the 212 hard questions 50% → 77%,
original questions 92% → 94%, wrong answers 17 = 17. Cost: about 2× the reranking time on a GPU (415 vs 210 ms per question).

MRR@10 with each reranker, computed from the reranked top 10 that the answers check saved (same 318 questions,
same run, `artifacts/eval/answers/answers.jsonl`; these 106 original questions are not the 170 above, so compare
the columns, not with 0.828):

| Questions (106 each) | MRR@10 bge | MRR@10 gte | recall@5 bge → gte |
|---|---|---|---|
| Original | 0.836 | **0.940** | 0.97 → 0.98 |
| Reworded | 0.387 | **0.755** | 0.57 → 0.82 |
| No name | 0.211 | **0.573** | 0.33 → 0.71 |

**Routing and end to end** — each case runs the real chatbot (routing + retrieval + answer) and is scored by its
own checks (route, story, required facts, refusal), no LLM judge.

| Router / set | Pass | Correct route | Median time per question |
|---|---|---|---|
| Rules (now the eval baseline), 81 cases, 2× T4 | 86% | 90% | 76 ms |
| Hybrid: rules fast path + LLM (previous design), 81 cases, 2× T4 | 94% | 95% | 6.4 s |
| **LLM only (shipped), 290 cases, one T4, gte** | **92% (267 / 290)** | **99% (286 / 290)** | **4.6 s** (metadata 4.4, theme 4.0, detail 13.1, summary 18.4) |
| LLM only, 40-case stratified subset, one T4, bge (Task 2 QA check) | 95% | 100% | 5.0 s (p95 29.0) |

Routing with the LLM wins on free phrasing: casual and typo questions go from 25% to 100%, count phrasings from 50%
to 100%. Weakest family: out-of-scope questions (4 of 10 pass), because the router sends half of them down the
metadata or theme route instead of refusing.

**Example questions** — 35 real, unedited answers covering every question type (26 that pass, 9 that fail, with
why): [`task1_examples.md`](task1_examples.md), generated from the 290-case run by `src/eval/make_examples.py`. A
few of them:

| Question | Path | Answer (abridged) |
|---|---|---|
| What is the story with ID 523? | metadata | no story has id 523; ids run 1328–998783 |
| Tell me about the Science Fiction stories | metadata | the 10 stories, each with its opening line |
| Find me a story about friendship and betrayal | theme | 5 ranked titles with genre and id |
| Summarize "Survivors of the Fallen World" | story | a 4-sentence summary ending "(Survivors of the Fallen World, 51039)" |
| What did Thorn's grandfather do …? → Why did he do that? | detail, follow-up | keeps the story across turns; cites it |
| Who is Harry Potter? | detail | "I can't find that in these stories." |

## 5. Memory and speed (evidence for the 24 GB budget)
| Component | Measured |
|---|---|
| Qwen3.5-4B weights, bf16 (incl. vision encoder) | ~9.3 GB |
| Qwen3-Embedding-0.6B, fp16, while indexing | peak 1.51 GB |
| **Full chatbot**: LLM + embedder + bge reranker, ~2k-token prompts (Kaggle, model split across 2× T4) | peak **8.06 + 3.67 = 11.73 GB** |
| **Full chatbot + Task 2 genre adapter**, one T4, bge reranker (Task 2 QA check) | peak **11.34 GB** |
| **Full chatbot as shipped (gte reranker)**, packaged submission run on Kaggle 2× T4, 7 questions (2026-12-02) | peak **7.81 + 3.68 = 11.49 GB** |
| LLM + embedder + **both** rerankers (bge and gte) in one process, one T4 (answers check / regression check) | peak 11.44 / 13.4 GB |
| Retrieval (hybrid + rerank) per question | 0.1–0.3 s with bge; gte reranking ~0.42 s per question |
| Whole detail question, one T4 (router + retrieval + answer) | median 13.1 s (290-case run, gte); 14.1 s (40-case run, bge: router 4.95 + retrieval 0.26 + answer 8.9) |

Task 1 and Task 2 together peak at **11.34 GB on one T4** (measured, bge), under half of the 24 GB budget. The
chatbot as shipped, with gte, peaks at **11.49 GB** (measured); even a process holding both rerankers stayed at
13.4 GB.

**First question after start-up is slow (one-time).** In the Kaggle run of the packaged folder the first question
took 131 s: the model downloads its GPU kernels and warms up. The first theme and detail questions also load their
parts once (25 s, 31 s). After that, questions take 4.5–14 s, as in the measurements above.

## 6. Known limitations
- **Theme search uses whole-story vectors.** Story cards (an LLM summary per story) were paused: on a T4, 8 stories
  took 8.6 min (~16 h for all 999). Claude later wrote all 999 summaries for the Summarize mode (Task 3,
  `artifacts/cache/summaries.db`), but the THEME path still searches whole-story vectors, so some theme lists
  include an off-target title.
- **Out-of-scope questions are the weakest family** (bge passes 5 of 10, gte 4 of 10): the router sends half of
  them down the metadata or theme route. A separate out-of-scope check before routing would be the fix; not tested. On the 40 false-premise questions (a real character, an event that never happens; run without the router) gte answered "can't find" for 33, corrected the premise for 6 and went along with it for 1; of the 31 "not in these stories" cases in the 290-case suite, gte fails 7 and bge 6.
- **Answer quality is judged by LLMs, not people.** The answers check used two blind Claude judges (96% agreement);
  the end-to-end cases use their own rule checks. No human-graded set.
- **Routing test cases were written by the developer and by Claude agents.** A fully independent, human-written set
  would be a fairer test.
- **No-name questions are still hard.** recall@5 0.74 with gte; the remaining misses happen before the reranker
  (the right passage is not among the candidates), see [`task1_story_expansion.md`](task1_story_expansion.md).
- **Every question costs one LLM routing call** (~4–5 s on a T4), also for metadata questions. CPU latency and its
  optimisations are Task 3 (`task3/`).

## 7. References
What each part of the design builds on. Model choices also rest on the benchmarks and model cards listed in
[`model_selection.md`](model_selection.md#sources).

| Idea | Source | Used for |
|---|---|---|
| Retrieval-augmented generation | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020, arXiv 2005.11401 | the overall shape: retrieve passages, answer only from them |
| BM25 keyword ranking | Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in IR, 2009 | keyword search (the names that separate the stories) |
| Fast BM25 implementation | Lù, *BM25S: Orders of magnitude faster lexical search via eager sparse scoring*, 2024, arXiv 2407.03618 | the `bm25s` index |
| Reciprocal rank fusion | Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*, SIGIR 2009 | merging keyword and dense results (k = 60) |
| Embedding model | Zhang et al., *Qwen3 Embedding*, 2025, arXiv 2506.05176 | dense search (Qwen3-Embedding-0.6B) |
| Embedding benchmark | Muennighoff et al., *MTEB: Massive Text Embedding Benchmark*, EACL 2023, arXiv 2210.07316 | comparing embedding candidates on paper |
| Cross-encoder reranking | Nogueira & Cho, *Passage Re-ranking with BERT*, 2019, arXiv 1901.04085 | reranking the fused candidates |
| First reranker | Xiao et al., *C-Pack: Packaged Resources To Advance General Chinese Embedding* (BGE), 2023, arXiv 2309.07597 | bge-reranker-base (baseline) |
| Shipped reranker | Zhang et al., *mGTE: Generalized Long-Context Text Representation and Reranking Models*, EMNLP 2024, arXiv 2407.19669; Warner et al., *ModernBERT*, ACL 2025, arXiv 2412.13663 | gte-reranker-modernbert-base (a GTE reranker on a ModernBERT encoder) |
| LLM-guided chunking (considered, not used as is) | Duarte et al., *LumberChunker*, EMNLP 2024, arXiv 2406.17526 | the idea behind cutting at the biggest topic shift |
| Summaries before passages (considered) | Sarthi et al., *RAPTOR*, ICLR 2024, arXiv 2401.18059 | the story-level search experiment (rejected) |
| Abstaining when the context is not enough | Joren et al., *Sufficient Context*, ICLR 2025, arXiv 2411.06037 | refusing ("I can't find that in these stories"); ask-back idea |
| LLM as a judge | Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, NeurIPS 2023, arXiv 2306.05685 | blind grading of answers in the answers check (two judges, agreement measured) |
| Paired significance test | McNemar, *Note on the sampling error of the difference between correlated proportions or percentages*, Psychometrika 1947 | every before/after comparison on the same questions |
