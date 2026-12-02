#!/usr/bin/env python3
"""
llm.py — the answer model behind one small interface
====================================================

The chatbot only ever calls `generate(messages, max_new_tokens) -> str`, so the
backend can change without touching it:

    hf:<hub id>      transformers, GPU (Colab) — development and evaluation now
    none             no model: the chatbot returns the retrieved passages only,
                     so routing and retrieval can be checked anywhere
    llamacpp:<url>   a running llama.cpp `llama-server` (CPU, Task 3), e.g.
                     llamacpp:http://127.0.0.1:8080 — GGUF Q4_K_M weights; the
                     server applies the model's own chat template (--jinja)

Qwen3.5 runs with thinking off (`enable_thinking=False`): answers here are two or
three sentences read off retrieved text, and a thinking trace would multiply the
tokens generated — the dominant cost on CPU — for no gain on extraction.
Decoding is greedy, so the same question gives the same answer (needed for the
before/after comparison in Task 2).
"""
from __future__ import annotations

import time


class NoLLM:
    name = "none"

    def generate(self, messages: list[dict], max_new_tokens: int = 200) -> str:
        return "(no model loaded — retrieval only; the passages below are what the model would read)"


class HFLLM:
    def __init__(self, model_id: str, dtype: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = f"hf:{model_id}"
        self.torch = torch
        t = time.perf_counter()
        torch_dtype = {"auto": "auto", "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
        self.tok = AutoTokenizer.from_pretrained(model_id)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype, device_map="auto")
        except (ValueError, KeyError):  # checkpoint registered as image-text-to-text
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch_dtype,
                                                                     device_map="auto")
        self.model.eval()
        self.load_seconds = round(time.perf_counter() - t, 1)
        self.last_tokens = (0, 0)  # (prompt, generated) of the last call — for latency reports

    def generate(self, messages: list[dict], max_new_tokens: int = 200) -> str:
        # Render the template to text, then tokenize: in current transformers,
        # apply_chat_template(..., return_tensors="pt") returns a dict, not a tensor.
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        n_in = enc["input_ids"].shape[1]
        self.last_tokens = (int(n_in), int(out.shape[1] - n_in))
        return self.tok.decode(out[0][n_in:], skip_special_tokens=True).strip()


class LlamaServerLLM:
    """Client for llama.cpp's OpenAI-compatible server (Task 3, CPU).

    Why a server and not an in-process binding: no llama-cpp-python wheel was
    confirmed for the Qwen3.5 architecture on Windows, and a separate model
    server is the deployment shape anyway (one model process, thin app on top;
    the same server also serves the Task 2 genre adapter, switched per request).

    Same contract as HFLLM: thinking off, greedy, `last_tokens` = (prompt,
    generated). `last_timings` keeps the server's own split (prompt tokens
    evaluated vs taken from the prompt cache, prefill / decode ms) for the
    latency breakdown. The genre adapter, if loaded, stays at scale 0 here.
    """

    def __init__(self, url: str, timeout: float = 600):
        import json
        import urllib.request

        self._json, self._req = json, urllib.request
        self.url = url.rstrip("/")
        self.name = f"llamacpp:{self.url}"
        self.timeout = timeout
        t = time.perf_counter()
        with urllib.request.urlopen(self.url + "/health", timeout=30) as r:  # fail early if not running
            r.read()
        self.load_seconds = round(time.perf_counter() - t, 1)
        self.last_tokens = (0, 0)
        self.last_timings: dict = {}
        self.last_ttft_ms: float | None = None

    def generate(self, messages: list[dict], max_new_tokens: int = 200, on_token=None) -> str:
        """Without `on_token`: one blocking request, the full answer at the end.
        With `on_token(text_piece)`: the server streams (SSE) and each piece is passed on as it
        is decoded, so a UI can show the first words after prefill instead of after the whole
        answer. Same request otherwise (greedy, same prompt), so the final text is identical;
        `last_ttft_ms` = request start → first non-empty piece."""
        payload = {"messages": messages, "max_tokens": max_new_tokens, "temperature": 0,
                   "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
        if on_token is not None:
            return self._generate_stream(payload, on_token)
        req = self._req.Request(self.url + "/v1/chat/completions", data=self._json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
        with self._req.urlopen(req, timeout=self.timeout) as r:
            resp = self._json.loads(r.read())
        self._keep_timings(resp.get("timings", {}))
        self.last_ttft_ms = None
        return (resp["choices"][0]["message"]["content"] or "").strip()

    def _keep_timings(self, tm: dict) -> None:
        self.last_timings = {k: tm.get(k) for k in ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms")}
        self.last_tokens = ((tm.get("prompt_n") or 0) + (tm.get("cache_n") or 0), tm.get("predicted_n") or 0)

    def _generate_stream(self, payload: dict, on_token) -> str:
        payload = {**payload, "stream": True}
        req = self._req.Request(self.url + "/v1/chat/completions", data=self._json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        t0 = time.perf_counter()
        self.last_ttft_ms, parts, timings = None, [], {}
        with self._req.urlopen(req, timeout=self.timeout) as r:
            for raw in r:  # server-sent events: "data: {...}" lines, "data: [DONE]" at the end
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = self._json.loads(data)
                timings = ev.get("timings") or timings  # llama-server puts them on the last event
                for ch in ev.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        if self.last_ttft_ms is None:
                            self.last_ttft_ms = (time.perf_counter() - t0) * 1000
                        parts.append(piece)
                        on_token(piece)
        self._keep_timings(timings)
        return "".join(parts).strip()


def load_llm(spec: str | None, dtype: str = "auto"):
    if not spec or spec == "none":
        return NoLLM()
    kind, _, ref = spec.partition(":")
    if kind == "llamacpp" and ref:
        return LlamaServerLLM(ref)
    if kind == "hf" and ref:
        return HFLLM(ref, dtype)
    if "/" in spec:  # a bare hub id
        return HFLLM(spec, dtype)
    raise ValueError(f"unknown LLM spec {spec!r} (use hf:<hub id>, llamacpp:<url> or none)")
