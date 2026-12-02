"""Task 3, step 2 — which model / quantization should the CPU deployment use?

Step 1 showed decode is memory-bandwidth bound (~5 tok/s for the 2.55 GB 4B
Q4_K_M, flat across thread counts), so the only levers on decode speed are
fewer weights (Qwen3.5-2B) or a format with faster kernels. Q4_0 is included
because llama.cpp repacks Q4_0 weights at load time into an interleaved layout
with faster AVX2/AVX-512 matmul kernels; Q4_K_M is not repacked on this CPU.

Speed and quality are both measured here, on the same machine, in one run:
  * speed   — llama-bench prefill (pp512) and decode (tg64) per thread count,
              all models, same repetitions (the step-1 baseline is re-run so
              thermal / power conditions are comparable)
  * quality — (a) perplexity on held-out story text (the Task 2 TEST stories,
              never trained on): standard proxy for quantization damage, and
              comparable between 2B and 4B because they share a tokenizer;
              (b) the same grounded questions (gold chunk + question) answered
              by every model, saved side by side for a human read.
The decisive quality checks come later: classifier accuracy (step 3) and the
chatbot QA subset (step 4). This step only filters candidates.

Usage:
  python task3/src/2_compare_models.py --bin task3/runtime/llama-b12845 \
      --models task3/models/qwen3.5-4b-q4km/Qwen3.5-4B-Q4_K_M.gguf \
               task3/models/qwen3.5-4b-q40/Qwen3.5-4B-Q4_0.gguf \
               task3/models/qwen3.5-2b-q4km/Qwen3.5-2B-Q4_K_M.gguf \
               task3/models/qwen3.5-2b-q40/Qwen3.5-2B-Q4_0.gguf
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import psutil

# reuse step 1's helpers (file name starts with a digit → load by path)
_spec = importlib.util.spec_from_file_location("smoke", Path(__file__).with_name("1_cpu_smoke_test.py"))
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)

EXE = smoke.EXE
SYSTEM = "Answer only from the excerpt. Be brief (1-2 sentences)."


def make_ppl_text(stories: Path, splits: Path, n: int, out: Path) -> dict:
    """Concatenate n Task-2 TEST stories (full-story population, seed 42) into one text file."""
    test_ids = [json.loads(l)["story_id"] for l in splits.open(encoding="utf-8")
                if json.loads(l)["split"] == "test" and json.loads(l)["population"] == "full"]
    random.Random(42).shuffle(test_ids)
    pick = set(test_ids[:n])
    texts = [r["clean"] for r in map(json.loads, stories.open(encoding="utf-8")) if r["id"] in pick]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(texts), encoding="utf-8")
    return {"stories": sorted(pick), "chars": out.stat().st_size}


def run_perplexity(bin_dir: Path, model: Path, text: Path, ctx: int, chunks: int, threads: int) -> dict:
    cmd = [str(bin_dir / f"llama-perplexity{EXE}"), "-m", str(model), "-f", str(text),
           "-c", str(ctx), "--chunks", str(chunks), "-t", str(threads)]
    print("$", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", out.stdout + out.stderr)
    if not m:
        raise RuntimeError("perplexity failed:\n" + (out.stderr or out.stdout)[-2000:])
    wall = time.perf_counter() - t0
    print(f"  PPL {m.group(1)} ± {m.group(2)} in {wall:.0f} s", flush=True)
    return {"ppl": float(m.group(1)), "ppl_se": float(m.group(2)), "tokens": ctx * chunks,
            "wall_s": round(wall, 1)}


def load_probes(questions: Path, chunks: Path, n: int) -> list[dict]:
    """First n LLM questions with exactly one gold chunk → (question, excerpt) pairs."""
    qs = [q for q in map(json.loads, questions.open(encoding="utf-8")) if len(q["gold_chunk_ids"]) == 1][:n]
    want = {q["gold_chunk_ids"][0] for q in qs}
    text = {c["chunk_id"]: c for c in map(json.loads, chunks.open(encoding="utf-8")) if c["chunk_id"] in want}
    return [{"qid": q["qid"], "question": q["question"], "chunk_id": q["gold_chunk_ids"][0],
             "excerpt": f"Story: \"{q['title']}\"\n\n{text[q['gold_chunk_ids'][0]]['text']}"} for q in qs]


def answer_probes(bin_dir: Path, model: Path, probes: list[dict], threads: int, port: int) -> dict:
    cmd = [str(bin_dir / f"llama-server{EXE}"), "-m", str(model), "-t", str(threads),
           "-c", "4096", "--port", str(port), "--jinja", "-np", "1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    res: dict = {"answers": []}
    try:
        res["load_s"] = round(smoke.wait_ready(base, proc), 2)
        for p in probes:
            payload = {"messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": f"{p['excerpt']}\n\nQuestion: {p['question']}"}],
                       "max_tokens": 100, "temperature": 0, "cache_prompt": False,
                       "chat_template_kwargs": {"enable_thinking": False}}
            t0 = time.perf_counter()
            r = smoke.post_json(base + "/v1/chat/completions", payload)
            tm = r.get("timings", {})
            res["answers"].append({"qid": p["qid"], "wall_s": round(time.perf_counter() - t0, 2),
                                   "prompt_n": tm.get("prompt_n"), "predicted_n": tm.get("predicted_n"),
                                   "answer": r["choices"][0]["message"]["content"].strip()})
            print(f"  {p['qid']}: {res['answers'][-1]['wall_s']} s", flush=True)
        mi = psutil.Process(proc.pid).memory_info()
        res["peak_wset_gb"] = round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    return res


def write_report(path: Path, res: dict) -> None:
    hw = res["hardware"]
    L = ["# Task 3 · step 2 — model / quantization comparison on CPU", "",
         f"- CPU: {hw['cpu']} — {hw['physical_cores']} cores / {hw['logical_cores']} threads, {hw['ram_gb']} GB RAM",
         f"- llama.cpp build {res['build']}; llama-bench repetitions: {res['reps']}; wall time {res['wall_s']:.0f} s",
         f"- Perplexity text: {len(res['ppl_text']['stories'])} Task-2 TEST stories, "
         f"{res['ppl_ctx']}-token windows × {res['ppl_chunks']}", "",
         "## Speed (tokens/s, mean ± sd) and quality", "",
         "| model | file GB | threads | prefill pp512 | decode tg64 | PPL ± se | peak RAM GB (server, 4K ctx) |",
         "|---|---|---|---|---|---|---|"]
    for m in res["models"]:
        by_t: dict = {}
        for r in m["bench"]:
            by_t.setdefault(r["n_threads"], {})["pp" if r["n_prompt"] else "tg"] = r
        for i, t in enumerate(sorted(by_t)):
            pp, tg = by_t[t].get("pp"), by_t[t].get("tg")
            first = i == 0
            L.append(f"| {m['name'] if first else ''} | {m['size_gb'] if first else ''} | {t} | "
                     f"{pp['avg_ts']:.1f} ± {pp['stddev_ts']:.1f} | {tg['avg_ts']:.1f} ± {tg['stddev_ts']:.1f} | "
                     + (f"{m['ppl']['ppl']:.3f} ± {m['ppl']['ppl_se']:.3f} | {m['probes']['peak_wset_gb']} |"
                        if first else " | |"))
    L += ["", "## Same grounded questions, every model (gold chunk given, thinking off, temperature 0)", ""]
    for i, p in enumerate(res["probes"]):
        L += [f"**{p['qid']}** — {p['question']} (chunk {p['chunk_id']})", ""]
        for m in res["models"]:
            a = m["probes"]["answers"][i]
            L.append(f"- *{m['name']}* ({a['wall_s']} s, {a['prompt_n']}→{a['predicted_n']} tok): {a['answer']}")
        L.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--threads", default="2,4,8")
    ap.add_argument("--reps", type=int, default=5, help="more than step 1: the laptop throttles")
    ap.add_argument("--ppl-stories", type=int, default=10)
    ap.add_argument("--ppl-ctx", type=int, default=512)
    ap.add_argument("--ppl-chunks", type=int, default=20)
    ap.add_argument("--n-probes", type=int, default=5)
    ap.add_argument("--server-threads", type=int, default=4)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--stories", type=Path, default=Path("task1/artifacts/dataset/stories_clean.jsonl"))
    ap.add_argument("--splits", type=Path, default=Path("task2/artifacts/splits/splits.jsonl"))
    ap.add_argument("--questions", type=Path, default=Path("task1/artifacts/eval/questions_llm_clean.jsonl"))
    ap.add_argument("--chunks", type=Path, default=Path("task1/artifacts/chunks_shift_meta/chunks_meta.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("task3/artifacts/compare"))
    ap.add_argument("--report", type=Path, default=Path("task3/docs/step2_compare_models.md"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    ppl_file = args.out / "ppl_text.txt"
    res: dict = {"hardware": smoke.hardware_info(), "reps": args.reps, "ppl_ctx": args.ppl_ctx,
                 "ppl_chunks": args.ppl_chunks,
                 "ppl_text": make_ppl_text(args.stories, args.splits, args.ppl_stories, ppl_file)}
    res["probes"] = load_probes(args.questions, args.chunks, args.n_probes)
    res["models"] = []
    for model in args.models:
        print(f"\n=== {model.name}", flush=True)
        bench = smoke.run_bench(args.bin, model, args.threads, "512", "64", args.reps)
        res["build"] = bench[0]["build_number"]
        m = {"name": model.stem, "size_gb": round(model.stat().st_size / 2**30, 2), "bench": bench,
             "ppl": run_perplexity(args.bin, model, ppl_file, args.ppl_ctx, args.ppl_chunks,
                                   max(int(t) for t in args.threads.split(","))),
             "probes": answer_probes(args.bin, model, res["probes"], args.server_threads, args.port)}
        res["models"].append(m)
        # save after every model so a crash late in the run keeps the earlier results
        (args.out / "compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    res["wall_s"] = time.perf_counter() - t0
    (args.out / "compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_report(args.report, res)
    print(f"wrote {args.out / 'compare.json'} and {args.report}")


if __name__ == "__main__":
    main()
