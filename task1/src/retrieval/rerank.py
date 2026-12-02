#!/usr/bin/env python3
"""
rerank.py — re-score retrieval candidates by reading question and passage together
==================================================================================

Why a reranker
--------------
The dense diagnosis (src/eval/diagnose_dense.py, 170 LLM-written questions) found
the right chunk in dense search's top 50 for 95% of questions but in its top 5
for only 77%: retrieved, then buried. Widening the hybrid fusion pool from 30 to
50 / 100 candidates did not help (recall@5 0.894 → 0.882 / 0.888): RRF only sees
ranks, so a chunk ranked 40th stays near the bottom. A reranker fixes the ranking
itself: it reads the question and each candidate passage *together* (a
cross-encoder), instead of comparing two vectors made separately.

Two backends (--reranker)
-------------------------
    qwen3:<hub id>          default Qwen/Qwen3-Reranker-0.6B. A causal LM that
                            answers "yes"/"no" to "does this passage answer the
                            question?"; the score is P(yes). Same family as the
                            embedder; ~1.2 GB in fp16.
    cross-encoder:<hub id>  a classic sentence-transformers CrossEncoder: the chatbot's
                            default since 2026-12-01 is Alibaba-NLP/gte-reranker-modernbert-base
                            (149M; docs/task1_reranker_e2e.md, docs/task1_reranker_regression.md);
                            BAAI/bge-reranker-base (278M) was the default before and is the model
                            behind the Task 3 CPU GGUF. On a GPU the model runs
                            in fp16; if that gives a non-finite score (an overflow), it is
                            reloaded in fp32 and the batch scored again (`self.dtype` says which).
    llamacpp:<url>          Task 3: bge-reranker-base as a Q8_0 GGUF in
                            `llama-server --reranking` (no torch in the app).

The prompt format below is the one from the Qwen3-Reranker model card; the model
was trained on it, so it is not ours to reword (only the instruction is).

Usage
-----
    from rerank import Reranker
    rr = Reranker("qwen3:Qwen/Qwen3-Reranker-0.6B")
    rr.score("who is the Reaper?", ["passage one", "passage two"])  # -> [0.93, 0.02]
"""
from __future__ import annotations

INSTRUCTION = ("Given a question about a short story, judge whether this passage of the "
               "story contains the answer")

# Qwen3-Reranker's training format (model card). The empty <think> block is part of it.
_QWEN_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
                "the Query and the Instruct provided. Note that the answer can only be \"yes\" or "
                "\"no\".<|im_end|>\n<|im_start|>user\n")
_QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Reranker:
    def __init__(self, spec: str = "qwen3:Qwen/Qwen3-Reranker-0.6B", device: str | None = None,
                 batch_size: int = 8, max_length: int = 640, fp16: bool = True):
        self.kind, _, self.ref = spec.partition(":")
        self.spec = spec
        self.batch_size = batch_size
        self.max_length = max_length  # longest chunk is 327 Qwen3 tokens + question + prompt
        self.dtype: str | None = None  # "fp16" / "fp32" for the torch backends (a run records it)
        if self.kind == "llamacpp":
            # Task 3 (CPU): bge-reranker-base converted to a Q8_0 GGUF and served by
            # `llama-server --reranking`; the app process then needs no torch. The server
            # returns the classifier's raw logit, like the CrossEncoder backend.
            self.url = self.ref.rstrip("/") + "/v1/rerank"
            return
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        half = fp16 and self.device.startswith("cuda")
        if self.kind == "qwen3":
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(self.ref, padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.ref, dtype=torch.float16 if half else torch.float32).to(self.device).eval()
            self.yes = self.tok.convert_tokens_to_ids("yes")
            self.no = self.tok.convert_tokens_to_ids("no")
            self._pre = self.tok.encode(_QWEN_PREFIX, add_special_tokens=False)
            self._suf = self.tok.encode(_QWEN_SUFFIX, add_special_tokens=False)
            self.dtype = "fp16" if half else "fp32"
        elif self.kind == "cross-encoder":
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(self.ref, device=self.device, max_length=512)
            self.dtype = "fp32"
            if half:
                self.model.model.half()
                self.dtype = "fp16"
        else:
            raise ValueError(f"unknown reranker backend {self.kind!r} (use qwen3: or cross-encoder:)")

    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Cross-encoder scores. fp16 can overflow on some models (ModernBERT is the one to
        watch on a T4, which has no bf16) and then returns NaN for the whole batch, which would
        silently scramble the ranking. So: one non-finite score → reload the model in fp32, once
        and for good, and score the pairs again. (This used to be a helper inside the
        experiment script score_rerankers.py, which only probed the first four passages.)"""
        import math
        import sys

        def run() -> list[float]:
            return [float(s) for s in self.model.predict(pairs, batch_size=self.batch_size,
                                                         show_progress_bar=False)]

        scores = run()
        if self.dtype == "fp16" and not all(math.isfinite(s) for s in scores):
            from sentence_transformers import CrossEncoder

            print(f"reranker {self.spec}: non-finite scores in fp16 — reloading in fp32", file=sys.stderr, flush=True)
            self.model = CrossEncoder(self.ref, device=self.device, max_length=512)  # fresh fp32 weights
            self.dtype = "fp32"
            scores = run()
        return scores

    def score(self, query: str, docs: list[str]) -> list[float]:
        """One relevance score per doc, higher = more relevant. Qwen3 scores are P(yes)
        in [0, 1]; cross-encoder scores are the model's raw output. Only the order
        within one query matters."""
        if not docs:
            return []
        if self.kind == "llamacpp":
            import json
            import urllib.request
            req = urllib.request.Request(
                self.url, data=json.dumps({"query": query, "documents": docs, "top_n": len(docs)}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                res = json.loads(r.read())["results"]
            out = [0.0] * len(docs)
            for x in res:
                out[x["index"]] = float(x["relevance_score"])
            return out
        if self.kind == "cross-encoder":
            return self._predict([(query, d) for d in docs])
        import torch

        out: list[float] = []
        budget = self.max_length - len(self._pre) - len(self._suf)
        for b in range(0, len(docs), self.batch_size):
            pairs = [f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {d}"
                     for d in docs[b:b + self.batch_size]]
            enc = self.tok(pairs, padding=False, truncation="longest_first",
                           return_attention_mask=False, max_length=budget)
            ids = [self._pre + x + self._suf for x in enc["input_ids"]]
            batch = self.tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                # only the last position's logits are needed: the full (batch × length ×
                # 151k vocab) tensor was ~1.7 GB for 16 passages and ran a T4 out of memory
                logits = self.model(**batch, logits_to_keep=1).logits[:, -1, :]
            two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            out += torch.log_softmax(two, dim=1)[:, 1].exp().tolist()
        return out
