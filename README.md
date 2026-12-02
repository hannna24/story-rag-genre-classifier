# Story Dataset AI System

A chatbot that answers questions about the stories in
[FareedKhan/1k_stories_100_genre](https://huggingface.co/datasets/FareedKhan/1k_stories_100_genre) (Task 1), a
99-genre classifier built on the same LLM (Task 2), and both running on a laptop CPU (Task 3).

**Start here:**
- **Research log:** [`RESEARCH_LOG.md`](RESEARCH_LOG.md): what was explored and tried for each task, the evidence,
  and why the final approach was chosen.
- **Presentation and Word documentation:** submitted separately, not part of this repository.
- **Task 1:** [`task1/docs/task1_overview.md`](task1/docs/task1_overview.md): assumptions, architecture, model
  choices, measured results, VRAM evidence, limitations, and links to every decision record. Example questions with
  the chatbot's real answers: [`task1/docs/task1_examples.md`](task1/docs/task1_examples.md).
- **Task 2:** [`task2/docs/task2_report.md`](task2/docs/task2_report.md): approach, data, hyperparameters, training
  time and hardware, metrics at each stage with figures, proof that Task 1 is preserved, challenges.
- **Task 3:** [`task3/docs/task3_progress_log.md`](task3/docs/task3_progress_log.md): optimizations, latency
  benchmarks and their method, accuracy / speed trade-offs, memory; one report per step in `task3/docs/`.
  The deployment plan (recommended, not deployed) is [`task3/docs/deployment_plan.md`](task3/docs/deployment_plan.md).

| | Result |
|---|---|
| Task 1: retrieval | recall@5 0.953, MRR@10 0.828 (hybrid search + bge reranker, 170 questions); harder reworded / no-name questions 0.77 / 0.74 with the shipped gte reranker (bge 0.57 / 0.36) |
| Task 1: end to end | 267 / 290 cases pass (92%), correct route 99%, median 4.6 s per question on one T4 |
| Task 2: genre accuracy (200 test stories) | **0.715** (zero-shot 0.420); macro F1 0.686 |
| Task 2: Task 1 preserved | adapter off → answers identical to the base chatbot 40 / 40, logit difference 0.0 |
| Tasks 1 + 2: peak VRAM | **11.34 GB** on one T4 (budget 24 GB) |
| Task 3: CPU chatbot (laptop, 4 cores) | 90% of 40 cases pass (GPU 95%); detail question median 35.3 s, first words after 25.5 s; ID / genre / title lookups 0.03–10 ms |
| Task 3: CPU classifier | accuracy 0.768 on 99 test stories (GPU 0.747, 94 / 99 identical); median 34 s per story |
| Task 3: memory | ≈ 3.7 GB RAM for the whole system (LLM + embedder + reranker + app) |
| Task 3: tried and not adopted | the 2B model (75% pass vs 90%), n-gram speculative decoding (no gain beyond the 7% run-to-run spread), sentence pruning (saves up to ~7 s but loses 2 of 21 answers), skipping the reranker (−2 points of recall@5) |
| Task 3: deployment | a plan, not deployed: copies of the three-server stack behind a load balancer; about 100 detail questions an hour per machine is arithmetic, not a load test |

## Setup
Python 3.11+. Install [Git LFS](https://git-lfs.com) before cloning (`git lfs install`): the Task 2 adapter and
the Task 3 reranker GGUF are stored with LFS.
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: py -3.12 -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
```
On Windows, use python.org Python (`py`), not MSYS2/MinGW Python: MSYS2 has no PyPI wheels, so pandas and
tokenizers try to compile from source.
If a script stops with a `UnicodeEncodeError` on Windows (for example on `--help`), switch the console to UTF-8 first:
`set PYTHONUTF8=1` (cmd) or `$env:PYTHONUTF8=1` (PowerShell).

The built index is included (`task1/artifacts/index_shift/`: SQLite, BM25 and vectors), so the chatbot runs
without rebuilding anything. Models (Qwen3.5-4B, Qwen3-Embedding-0.6B, gte-reranker-modernbert-base) are downloaded
from Hugging Face on first use.

**Where to run commands:** Task 1 commands run from inside `task1/` (`cd task1`). Task 2 and Task 3 commands run
from the project root; their code reads Task 1's data and code from `task1/`.

## Hardware used
| Work | Hardware |
|---|---|
| Task 1: indexing (chunks, BM25, SQLite), unit tests | Laptop CPU (below) |
| Task 1: embeddings, retrieval and reranker evaluations | Colab 1× T4 (16 GB) and Kaggle 1× T4 |
| Task 1: chatbot end to end, VRAM measurement | Kaggle 2× T4 (peak 11.49 GB with the gte reranker) |
| Task 2: zero-shot baseline, QLoRA training, evaluation | Kaggle 2× T4 (training peak 9.2 GB per GPU) |
| Tasks 1 + 2 together (Task 1 preserved check) | Colab 1× T4 (peak 11.34 GB) |
| Task 3: all CPU benchmarks | Laptop: Intel Core i7-1065G7 (4 cores / 8 threads), 15.8 GB RAM, Windows 11, Python 3.12, llama.cpp b12845 (CPU build), on AC power; no GPU used |

## Task 1: run the chatbot
```bash
cd task1
```
**GPU (full answers).** Qwen3.5-4B in bf16; the whole chatbot as shipped (gte reranker) peaked at 11.49 GB on
Kaggle 2× T4. The first question after start-up takes about 2 minutes (one-time kernel download and warm-up);
after that, 4.5–14 s per question on a T4.
```bash
python src/chatbot/chatbot.py                                  # interactive, in the terminal
python src/chatbot/chatbot.py --ask "Who is the Reaper?"       # one question, then exit
python src/chatbot/app.py --share                              # web UI (Gradio): Chat / Lookup / Summarize
```
Every question is routed by the LLM, and the ids, titles, genres and names it extracts are checked in SQLite.
Useful flags: `--show-context` (print the passages the LLM read), `--rerank none` (plain hybrid search).

**Without a GPU and without the LLM.** Lookups, database answers and retrieved passages still work:
```bash
python src/chatbot/app.py --llm none --rerank none
python src/chatbot/chatbot.py --llm none --rerank none --ask "How many Fantasy stories are there?"
```

**On Kaggle or Colab.** Upload this folder as a zip (without `.venv/`) and run in a notebook cell:
```bash
!unzip -q -o story-ai.zip
%cd story-ai/task1
!pip -q install -U transformers accelerate sentence-transformers bm25s PyStemmer gradio   # keep the runtime's torch
!python src/chatbot/chatbot.py --ask "What is the story with ID 523 about?"
!python src/chatbot/app.py --share          # open the printed *.gradio.live link
```

**Quick checks without any model:**
```bash
python src/retrieval/search.py --index artifacts/index_shift --story-id 523     # "no story has id 523"
python src/retrieval/search.py --index artifacts/index_shift --genre-counts     # 99 genres, 999 stories
python src/retrieval/search.py --index artifacts/index_shift "who is the Reaper" --mode keyword --k 5 --context 1
python -m unittest discover -s tests                                             # 71 unit tests
```

### Rebuild the index (optional)
From `task1/`. Steps 1–4 and the SQLite / BM25 part of step 6 run on a laptop CPU in a few minutes; the vectors
need a GPU (~5 min on a T4; `task1/notebooks/colab_gpu_steps.ipynb`).
```bash
TOK="--tokenizer bert=BAAI/bge-small-en-v1.5 --tokenizer qwen3=Qwen/Qwen3-Embedding-0.6B"
python src/indexing/1_prepare_dataset.py --csv data/1k_stories_100_genre.csv $TOK --out artifacts/dataset
python src/indexing/2_chunk_stories.py --stories artifacts/dataset/stories_clean.jsonl $TOK \
  --boundary shift --shift-model minishlab/potion-base-8M --out artifacts/chunks_shift
python src/indexing/2_chunk_stories.py --stories artifacts/dataset/stories_clean.jsonl $TOK \
  --boundary greedy --out artifacts/chunks_greedy            # comparison baseline, used by step 3
python src/indexing/3_verify_chunks.py artifacts/chunks_shift --baseline artifacts/chunks_greedy \
  --stories artifacts/dataset/stories_clean.jsonl            # exit 1 on failure
python src/indexing/4_add_metadata.py --chunks-dir artifacts/chunks_shift --stories artifacts/dataset/stories_clean.jsonl
python src/indexing/6_build_indexes.py --chunks artifacts/chunks_shift_meta/chunks_meta.jsonl \
  --out artifacts/index_shift --device cuda
```
Expected: 999 valid stories, 7,037 chunks (6,643 greedy), every verifier line PASS. (Step 5, LLM story cards, was
paused and is not part of the final system; see the overview.)

### Task 1 evaluation
From `task1/`. The results behind every number in the reports are in `task1/artifacts/eval/` (questions,
per-question scores, answers, judge grades). The scripts are in `task1/src/eval/`; the reports in `task1/docs/` say
which script and data produced them.
```bash
python src/eval/eval_retrieval.py --questions artifacts/eval/questions_llm_clean.jsonl --index shift=artifacts/index_shift
python src/eval/eval_router.py --index artifacts/index_shift --router llm          # GPU
python src/eval/eval_e2e.py --cases artifacts/eval/e2e_small.jsonl --routers llm   # GPU
python src/eval/make_examples.py      # rebuilds docs/task1_examples.md from the saved 290-case run
```

## Task 2: genre classifier
The same Qwen3.5-4B with a **QLoRA adapter** that writes the genre name; decoding is constrained to the 99 genres
and only the story text is used. The adapter is switched on for classification and off for the chatbot, so Task 1
runs on the unchanged base model. Run from the project root; Task 2 reads Task 1's cleaned stories
(`task1/artifacts/dataset/stories_clean.jsonl`) and, for the QA check, Task 1's chatbot. The final adapter (epoch 3, selected on validation) is
`task2/artifacts/qlora_3ep/adapters/epoch_3/`; the later experiments (windows, generated stories) keep their logs and predictions but not their weights.

```bash
python task2/src/1_make_splits.py                                                   # CPU
# GPU (Kaggle 2× T4 — runner: task2/notebooks/task2_kaggle.ipynb)
python task2/src/2_zero_shot.py --split test                                        # zero-shot baseline
torchrun --nproc_per_node 2 task2/src/3_train_qlora.py --stop-after 3 --out task2/artifacts/qlora_3ep
python task2/src/2_zero_shot.py --split test --adapter task2/artifacts/qlora_3ep/adapters/epoch_3 \
  --out task2/artifacts/qlora_3ep/test_epoch_3                                      # the final model
# GPU (Colab 1× T4 — runner: task2/notebooks/task2_colab_qa.ipynb)
python task2/src/4_qa_preservation.py --adapter task2/artifacts/qlora_3ep/adapters/epoch_3
python task2/src/5_make_figures.py                                                  # CPU
```
Training took 2 h 08 min on Kaggle 2× T4, peak 9.2 GB per GPU. Steps 6–10 are the later experiments, described in
the report (sections 8b and 8c):

```bash
python task2/src/9_tfidf_scores.py                      # CPU: TF-IDF + logistic regression, no LLM
python task2/src/6_check_synthetic.py --resume          # GPU: the model labels the 333 generated stories
#   training with them: task2/notebooks/task2_kaggle_synth.ipynb; with windows: 3_train_qlora.py --augment-windows 768
python task2/src/7_score_all_labels.py --adapter <adapter dir> --name <name> --split val   # GPU: a score for all 99 genres
python task2/src/8_analyze_label_scores.py --adapters <name> <name> ...                      # CPU: average and correct the scores
python task2/src/10_confidence_and_ceiling.py           # CPU: confidence intervals and the error analysis
```

## Task 3: CPU deployment
Three llama.cpp servers (no torch at runtime) and the same chatbot code:
- LLM: Qwen3.5-4B Q4_K_M, with the genre adapter loaded at scale 0 and switched on per classification request.
- Embedder: Qwen3-Embedding-0.6B Q8_0.
- Reranker: bge-reranker-base Q8_0.

Download into `task3/`:
- llama.cpp release **b12845** (Windows CPU build) → `task3/runtime/llama-b12845/`
- `Qwen3.5-4B-Q4_K_M.gguf` (unsloth/Qwen3.5-4B-GGUF) → `task3/models/qwen3.5-4b-q4km/`
- `Qwen3-Embedding-0.6B-Q8_0.gguf` (Qwen/Qwen3-Embedding-0.6B-GGUF) → `task3/models/qwen3-embedding-0.6b/`

Included, because we made them:
- the genre adapter converted to GGUF: `task3/models/genre-lora/`
- bge-reranker-base converted to Q8_0: `task3/models/bge-reranker-base/`

```bash
python task3/src/4_cpu_chatbot.py --stream --tag final     # starts the 3 servers, runs the 40 cases, writes the report
python task3/src/3_cpu_classify.py --server-args="--cache-ram 0 --ctx-checkpoints 8"   # genre classifier benchmark
```
The tests of the options that were **not** adopted (2B model, n-gram decoding, sentence pruning, skipping the reranker) have
their reports in `task3/docs/` (`step4_cpu_chatbot_2b.md`, `step4_cpu_chatbot_q_*.md`, `step7_rerank_skip.md`,
`step8_prune_context.md`) and are summarised in `task3/docs/task3_progress_log.md`. The deployment plan is
`task3/docs/deployment_plan.md`: it is a recommendation; nothing was deployed beyond the laptop runs above.

Run from the project root. The UI on the CPU stack is `task1/src/chatbot/app.py` (run from `task1/`) with `--llm llamacpp:<url> --embedder llamacpp:<url>
--rerank llamacpp:<url> --rerank-depth 20 --k 2 --window 1`, against the three running servers.

## Project layout
```
README.md, requirements.txt
docs/             not published in this repository (the assessment brief, the final slide deck and the Word
                  documentation are submitted separately)
task1/            Task 1 — the chatbot (run its commands from here)
  src/indexing/     pipeline steps 1–4 and 6 (numbered in run order) + story_utils.py
  src/retrieval/    search.py (lookups, BM25, dense, hybrid RRF, context windows), rerank.py (cross-encoder);
                    adaptive_fusion.py, story_expansion.py = tested and rejected (kept for their eval scripts)
  src/chatbot/      chatbot.py (CLI), app.py (Gradio UI, 3 modes), llm_router.py, db_checks.py, llm.py, modes.py,
                    prune.py (Task 3 option, off), claude_summaries.py (the offline summaries)
  src/eval/         question sets, retrieval / routing / end-to-end / answer evaluation, rule_router.py (baseline)
  tests/            unit tests
  data/             input dataset (read-only)
  artifacts/        dataset, chunks, index, summary cache, evaluation results (Tasks 2 and 3 read from here too)
  docs/             overview, examples, model selection and every decision record
  notebooks/        Colab runner for the GPU indexing steps
task2/            Task 2 — src/ (steps 1–10 + prompts.py), artifacts/ (splits, final adapter, all runs' predictions
                  and logs), docs/ (task2_report.md + figures/), notebooks/ (training, QA-check and enhancement runners)
task3/            Task 3 — src/ (steps 1–8), docs/ (one report per step + progress log), artifacts/ (benchmark
                  results), models/ (our GGUF conversions; download the rest)
```
