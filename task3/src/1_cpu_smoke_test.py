"""Task 3, step 1 — can Qwen3.5-4B run on this CPU, and how fast?

Why this step exists: every later latency number (router call, answer, genre
classification) is roughly

    latency ≈ prompt_tokens / prefill_speed + answer_tokens / decode_speed

so the two speeds below, measured per thread count, tell us early whether the
4B model is viable on a laptop CPU or whether we need the 2B fallback, prompt
caching, or a shorter classifier input.

Why llama.cpp binaries and not llama-cpp-python: no prebuilt Windows wheel of
the Python wrapper was confirmed to include the new Qwen3.5 (Gated DeltaNet
hybrid) architecture; the official llama.cpp release does. Talking to
`llama-server` over HTTP is also the deployment shape we want (one model
server, the Python app as a thin client), so the smoke test exercises it.

What it does
  1. hardware + build info
  2. llama-bench: prefill (pp) and decode (tg) tokens/s per thread count
  3. llama-server: two real chat requests (thinking off) — a trivial one and a
     story question with a real retrieved chunk — wall time, prompt/decode
     timings from the server, answer text, server peak RAM

Usage (Windows, from the repo root):
  python task3/src/1_cpu_smoke_test.py \
      --bin task3/runtime/llama-b12845 \
      --model task3/models/qwen3.5-4b-q4km/Qwen3.5-4B-Q4_K_M.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil

EXE = ".exe" if os.name == "nt" else ""


def hardware_info() -> dict:
    """CPU name, cores and RAM — every benchmark row is meaningless without them."""
    cpu = platform.processor()
    if os.name == "nt":
        try:
            cpu = subprocess.run(
                ["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=30).stdout.strip() or cpu
        except Exception:
            pass
    return {
        "cpu": cpu,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": sys.version.split()[0],
    }


def run_bench(bin_dir: Path, model: Path, threads: str, pp: str, tg: str, reps: int) -> list[dict]:
    """Run llama-bench once (it sweeps the comma-separated lists itself) and return its JSON rows."""
    cmd = [str(bin_dir / f"llama-bench{EXE}"), "-m", str(model), "-t", threads,
           "-p", pp, "-n", tg, "-r", str(reps), "-o", "json"]
    print("$", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rows = json.loads(out.stdout)
    print(f"  done in {time.perf_counter() - t0:.0f} s", flush=True)
    keep = ("build_commit", "build_number", "cpu_info", "model_type", "model_size", "model_n_params",
            "n_threads", "n_prompt", "n_gen", "avg_ts", "stddev_ts", "samples_ts")
    return [{k: r.get(k) for k in keep} for r in rows]


def post_json(url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(base: str, proc: subprocess.Popen, timeout: float = 300) -> float:
    """Poll /health until the model is loaded; returns load time in seconds."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become ready")


def sanity_requests(chunk: dict) -> list[dict]:
    """Two prompts: trivial (checks the template / thinking-off path) and one shaped like a real
    chatbot detail question (system prompt + retrieved chunk + question, ~400 prompt tokens)."""
    story_q = (
        f"Story: \"{chunk['title']}\" (id {chunk['story_id']}, genre {chunk['genre']})\n\n"
        f"Excerpt:\n{chunk['text']}\n\n"
        "Question: Who is The Reaper and what happens to him?"
    )
    return [
        {"name": "trivial",
         "messages": [{"role": "user", "content": "Name the capital of France in one word."}],
         "max_tokens": 16},
        {"name": "story_detail",
         "messages": [{"role": "system", "content": "Answer only from the excerpt. Be brief."},
                      {"role": "user", "content": story_q}],
         "max_tokens": 120},
    ]


def run_server_checks(bin_dir: Path, model: Path, threads: int, ctx: int, port: int, chunk: dict) -> dict:
    cmd = [str(bin_dir / f"llama-server{EXE}"), "-m", str(model), "-t", str(threads),
           "-c", str(ctx), "--port", str(port), "--jinja", "-np", "1"]
    print("$", " ".join(cmd), flush=True)
    log = open(Path(os.environ.get("TEMP", ".")) / "llama_server_smoke.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    results: dict = {"threads": threads, "ctx": ctx}
    try:
        results["load_s"] = round(wait_ready(base, proc), 2)
        ps = psutil.Process(proc.pid)
        results["rss_after_load_gb"] = round(ps.memory_info().rss / 2**30, 2)
        results["requests"] = []
        for req in sanity_requests(chunk):
            for attempt in ("cold", "warm"):  # warm = same prompt again: shows prompt caching
                payload = {"messages": req["messages"], "max_tokens": req["max_tokens"],
                           "temperature": 0, "cache_prompt": True,
                           "chat_template_kwargs": {"enable_thinking": False}}
                t0 = time.perf_counter()
                resp = post_json(base + "/v1/chat/completions", payload)
                wall = time.perf_counter() - t0
                tm = resp.get("timings", {})
                row = {
                    "name": req["name"], "attempt": attempt, "wall_s": round(wall, 2),
                    "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                    "prefill_tok_s": tm.get("prompt_per_second"),
                    "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"),
                    "decode_tok_s": tm.get("predicted_per_second"),
                    "cache_n": tm.get("cache_n"),
                    "answer": resp["choices"][0]["message"]["content"],
                }
                print(f"  {req['name']}/{attempt}: {wall:.2f} s, prompt {row['prompt_n']} tok, "
                      f"gen {row['predicted_n']} tok -> {row['answer'][:100]!r}", flush=True)
                results["requests"].append(row)
        mi = ps.memory_info()
        results["rss_end_gb"] = round(mi.rss / 2**30, 2)
        if hasattr(mi, "peak_wset"):  # Windows only: true peak working set of the process
            results["peak_wset_gb"] = round(mi.peak_wset / 2**30, 2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
    return results


def write_report(path: Path, res: dict) -> None:
    hw, b = res["hardware"], res["bench"]
    lines = [
        "# Task 3 · step 1 — CPU smoke test (Qwen3.5-4B, llama.cpp)",
        "",
        f"- CPU: {hw['cpu']} — {hw['physical_cores']} cores / {hw['logical_cores']} threads, "
        f"{hw['ram_gb']} GB RAM, {hw['os']}",
        f"- Model: `{res['model']}` ({res['model_size_gb']} GB file)",
        f"- llama.cpp build: {b[0]['build_number'] if b else '?'} ({b[0]['build_commit'] if b else '?'}), "
        f"CPU backend picked: {b[0]['cpu_info'] if b else '?'}",
        f"- Wall time of the whole step: {res['wall_s']:.0f} s",
        "",
        "## llama-bench (tokens/s, mean ± sd over repetitions)",
        "",
        "| threads | test | tokens/s |",
        "|---|---|---|",
    ]
    for r in sorted(b, key=lambda r: (r["n_threads"], r["n_gen"], r["n_prompt"])):
        test = f"pp{r['n_prompt']} (prefill)" if r["n_prompt"] else f"tg{r['n_gen']} (decode)"
        lines.append(f"| {r['n_threads']} | {test} | {r['avg_ts']:.1f} ± {r['stddev_ts']:.1f} |")
    s = res.get("server")
    if s:
        lines += [
            "",
            f"## llama-server chat requests ({s['threads']} threads, thinking off, temperature 0)",
            "",
            f"Load {s['load_s']} s; RSS after load {s['rss_after_load_gb']} GB, at end {s['rss_end_gb']} GB"
            + (f", peak working set {s['peak_wset_gb']} GB" if "peak_wset_gb" in s else "") + ".",
            "",
            "| request | run | wall s | prompt tok | prefill tok/s | gen tok | decode tok/s | cached tok |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in s["requests"]:
            f = lambda v: "—" if v is None else (f"{v:.1f}" if isinstance(v, float) else str(v))
            lines.append(f"| {r['name']} | {r['attempt']} | {r['wall_s']} | {f(r['prompt_n'])} | "
                         f"{f(r['prefill_tok_s'])} | {f(r['predicted_n'])} | {f(r['decode_tok_s'])} | "
                         f"{f(r['cache_n'])} |")
        lines += ["", "Answers:", ""]
        for r in s["requests"]:
            if r["attempt"] == "cold":
                lines.append(f"- **{r['name']}**: {r['answer'].strip()}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, required=True, help="folder with llama-bench / llama-server")
    ap.add_argument("--model", type=Path, required=True, help="GGUF file")
    ap.add_argument("--threads", default="1,2,4,8", help="thread counts for the sweep")
    ap.add_argument("--pp", default="512", help="prefill sizes for the sweep (llama-bench -p)")
    ap.add_argument("--tg", default="64", help="decode lengths for the sweep (llama-bench -n)")
    ap.add_argument("--long-pp", default="2048", help="long prefill (≈ a story for the classifier), "
                    "run only at --server-threads; '' to skip")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--server-threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--chunks", type=Path, default=Path("task1/artifacts/chunks_shift_meta/chunks_meta.jsonl"))
    ap.add_argument("--chunk-id", default="513427_03", help="chunk used for the story question")
    ap.add_argument("--out", type=Path, default=Path("task3/artifacts/smoke"))
    ap.add_argument("--report", type=Path, default=Path("task3/docs/step1_cpu_smoke_test.md"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    res: dict = {"hardware": hardware_info(), "model": args.model.name,
                 "model_size_gb": round(args.model.stat().st_size / 2**30, 2)}
    print(json.dumps(res, indent=1), flush=True)

    res["bench"] = run_bench(args.bin, args.model, args.threads, args.pp, args.tg, args.reps)
    if args.long_pp:
        res["bench"] += run_bench(args.bin, args.model, str(args.server_threads), args.long_pp, "128", args.reps)

    chunk = next(json.loads(l) for l in args.chunks.open(encoding="utf-8")
                 if f'"chunk_id": "{args.chunk_id}"' in l)
    res["server"] = run_server_checks(args.bin, args.model, args.server_threads, args.ctx, args.port, chunk)
    res["wall_s"] = time.perf_counter() - t0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "smoke.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_report(args.report, res)
    print(f"wrote {args.out / 'smoke.json'} and {args.report}")


if __name__ == "__main__":
    main()
