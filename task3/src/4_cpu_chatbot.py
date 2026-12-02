"""Task 3, step 4 — the Task 1 chatbot on CPU, before any latency optimization (baseline).

Deployed configuration measured here
  * LLM: Qwen3.5-4B Q4_K_M GGUF in llama.cpp `llama-server` (step 2's choice), with the Task 2
    genre adapter loaded but at scale 0 (--lora-init-without-apply) — exactly the server that
    also classifies genres (step 3), so the RAM figure is the one-model-for-both-tasks figure.
    The chatbot talks to it through `llamacpp:<url>` in src/chatbot/llm.py.
  * Embedder (Qwen3-Embedding-0.6B, query side only) and reranker (bge-reranker-base) run as
    Q8_0 GGUF in two more llama-servers (step 5a: torch fp32 in the app needed 4.3 GB and the
    laptop ran out of RAM; Q8_0 = cosine 0.999 / Spearman 0.999 to fp32, 1.3 GB). The app process
    imports no torch. Reranker reads only the hybrid top 20 (step 5b: recall@5 0.953 vs 0.976 for
    30, ~6 s vs ~9 s). Document vectors come precomputed from task1/artifacts/index_shift (GPU-built).
  * Chatbot code unchanged: LLM router → metadata / clarify / story / theme / detail →
    hybrid search → rerank → chunk ± 1 → answer (max 200 new tokens, thinking off).

Questions and scoring: the same 40 stratified cases and the same Scorer as Task 2's QA
preservation check (task2/artifacts/qa_preservation/cases_40.jsonl), so pass rate, route
accuracy and answer text compare 1:1 with the GPU run (mode A = base model, bf16, 1× T4).

Latency: one warm-up question first (loads the embedder / reranker, fills caches), then the
40 cases one at a time. Per case: total, the chatbot's own stages (routing / retrieval / llm),
and — by wrapping, without editing Task 1 code — query embedding, reranking and every LLM
call (router vs answer, prompt tokens evaluated vs served from the prompt cache).

Usage:
  python task3/src/4_cpu_chatbot.py --limit 3        # code check
  python task3/src/4_cpu_chatbot.py                  # the 40 cases
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in ("task1/src/chatbot", "task1/src/retrieval", "task1/src/eval"):
    sys.path.insert(0, str(ROOT / p))

_spec = importlib.util.spec_from_file_location("smoke", HERE / "1_cpu_smoke_test.py")
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)


class StageClock:
    """Accumulates wall time of wrapped callables per case (embedding, rerank, LLM calls)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.ms = collections.Counter()
        self.calls = collections.Counter()
        self.llm_calls: list[dict] = []

    def wrap(self, obj, attr: str, key: str):
        fn = getattr(obj, attr)

        def timed(*a, **kw):
            t = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                self.ms[key] += (time.perf_counter() - t) * 1000
                self.calls[key] += 1
        setattr(obj, attr, timed)


def power_state() -> str:
    """AC / battery and charge: timing depends on it (step 5b saw a 3-4x slower phase)."""
    try:
        b = psutil.sensors_battery()
        return "no battery" if b is None else f"{'AC' if b.power_plugged else 'BATTERY'} {b.percent:.0f}%"
    except Exception:
        return "unknown"


def start_server(args) -> subprocess.Popen:
    cmd = [str(args.bin / f"llama-server{smoke.EXE}"), "-m", str(args.model),
           "-t", str(args.threads), "-c", str(args.ctx * args.parallel), "-np", str(args.parallel),
           "--port", str(args.port), "--jinja",
           "--checkpoint-min-step", str(args.checkpoint_step)]
    if str(args.lora) not in ("", "."):  # Path("") is "." and always truthy
        cmd += ["--lora", str(args.lora), "--lora-init-without-apply"]
    cmd += args.server_args.split()
    print("$", " ".join(cmd), flush=True)
    log = open(args.out / "server.log", "w", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def q(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else float("nan")


def summarize(rows: list[dict]) -> dict:
    share = lambda k: sum(bool(r.get(k)) for r in rows) / len(rows)
    return {"n": len(rows), "pass": share("pass"), "route": share("route"),
            "answer": sum(bool(r.get("answer")) for r in rows if "answer" in r) / max(1, sum("answer" in r for r in rows)),
            "median_s": statistics.median(r["ms_total"] for r in rows) / 1000,
            "p95_s": q([r["ms_total"] for r in rows], .95) / 1000}


def write_report(path: Path, rows: list[dict], gpu: dict, run: dict) -> None:
    cpu_s = summarize(rows)
    g_rows = [gpu[r["qid"]] for r in rows if r["qid"] in gpu]
    gpu_s = summarize(g_rows) if g_rows else {"pass": float("nan"), "route": float("nan"),
                                               "answer": float("nan"), "median_s": float("nan"),
                                               "p95_s": float("nan")}
    same_route = sum(r["routed"] == gpu[r["qid"]]["routed"] for r in rows if r["qid"] in gpu)
    same_text = sum(r["answer_text"] == gpu[r["qid"]]["answer_text"] for r in rows if r["qid"] in gpu)
    L = ["# Task 3 · step 4 — chatbot on CPU, baseline (no latency optimizations yet)", "",
         f"- {run['hardware']['cpu']}, {run['hardware']['ram_gb']} GB RAM; power at start: {run['power']}, "
         f"at end: {run.get('power_end')}",
         f"- Three llama-servers: LLM {run['threads']} threads; embedder Q8_0 {run['embed_threads']} threads; "
         f"reranker Q8_0 {run['rerank_threads']} threads, top {run['rerank_depth']} of the hybrid list; "
         f"torch imported in the app: {run.get('torch_imported')}",
         f"- Answer context: k = {run.get('k')} chunks, window ± {run.get('window')}; LLM slots {run.get('parallel')}; "
         f"cases `{run.get('cases_file')}`",
         f"- LLM `{run['model']}`" + (f" + genre adapter at scale 0 (`{run['lora']}`)" if run.get("lora") else ""),
         f"- {len(rows)} cases = Task 2 QA-preservation subset; GPU reference = mode A (bf16 base, 1× T4, Colab)",
         f"- Load: server {run['server_load_s']} s, chatbot (index + embedder + reranker) {run['bot_load_s']} s; "
         f"warm-up question {run['warmup_s']} s; wall time {run['wall_s']:.0f} s", "",
         "## Quality — CPU vs GPU on the same cases", "",
         "| | CPU (Q4_K_M, llama.cpp) | GPU (bf16, transformers) |", "|---|---|---|",
         f"| Pass | {cpu_s['pass']:.0%} | {gpu_s['pass']:.0%} |",
         f"| Route correct | {cpu_s['route']:.0%} | {gpu_s['route']:.0%} |",
         f"| Answer correct (where scored) | {cpu_s['answer']:.0%} | {gpu_s['answer']:.0%} |",
         f"| Latency median / p95 (s) | {cpu_s['median_s']:.1f} / {cpu_s['p95_s']:.1f} | "
         f"{gpu_s['median_s']:.1f} / {gpu_s['p95_s']:.1f} |", "",
         f"Same route as GPU: {same_route}/{len(rows)}; identical answer text: {same_text}/{len(rows)} "
         "(not expected to be identical: different weights precision and kernels).", "",
         *([f"**Time to first token** (streamed answers, last turn, question in → first word out): "
            f"median {statistics.median([r['ttft_ms'] for r in rows if r.get('streamed')]) / 1000:.1f} s, "
            f"p95 {q([r['ttft_ms'] for r in rows if r.get('streamed')], .95) / 1000:.1f} s over "
            f"{sum(bool(r.get('streamed')) for r in rows)} streamed cases; total latency median "
            f"{statistics.median([r['ms_total'] for r in rows]) / 1000:.1f} s.", ""]
           if any(r.get("streamed") for r in rows) else []),
         "## Latency by route (seconds)", "",
         "| route | n | median | p95 | max |", "|---|---|---|---|---|"]
    by_route = collections.defaultdict(list)
    for r in rows:
        by_route[r["routed"]].append(r["ms_total"] / 1000)
    for k, v in sorted(by_route.items(), key=lambda kv: -statistics.median(kv[1])):
        L.append(f"| {k} | {len(v)} | {statistics.median(v):.1f} | {q(v, .95):.1f} | {max(v):.1f} |")
    L += ["", "## Where the time goes (sum over all cases)", "", "| component | calls | total s | share | median ms per call |",
          "|---|---|---|---|---|"]
    tot = sum(r["ms_total"] for r in rows)
    comp_ms, comp_calls, per_call = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    for r in rows:
        for c in r["llm_calls"]:
            key = f"LLM {c['kind']}"
            comp_ms[key] += c["ms"]
            comp_calls[key] += 1
            per_call[key].append(c["ms"])
        for k in ("embed_query", "rerank"):
            if r["clock_calls"].get(k):
                comp_ms[k] += r["clock_ms"][k]
                comp_calls[k] += r["clock_calls"][k]
                per_call[k].append(r["clock_ms"][k] / r["clock_calls"][k])
    other = tot - sum(comp_ms.values())
    for k, v in comp_ms.most_common():
        L.append(f"| {k} | {comp_calls[k]} | {v / 1000:.1f} | {v / tot:.0%} | {statistics.median(per_call[k]):.0f} |")
    L.append(f"| everything else (SQLite, BM25, fusion, prompt building) | | {other / 1000:.1f} | {other / tot:.0%} | |")
    calls = [c for r in rows for c in r["llm_calls"]]
    for kind in ("router", "answer"):
        cs = [c for c in calls if c["kind"] == kind]
        if cs:
            L.append("")
            L.append(f"- LLM {kind} calls: prompt tokens median {q([c['prompt_n'] + c['cache_n'] for c in cs], .5):.0f} "
                     f"(of which from cache {q([c['cache_n'] for c in cs], .5):.0f}), generated median "
                     f"{q([c['predicted_n'] for c in cs], .5):.0f}; prefill {q([c['prompt_ms'] for c in cs], .5):.0f} ms, "
                     f"decode {q([c['predicted_ms'] for c in cs], .5):.0f} ms (medians)")
    L += ["", "## Memory", "",
          "| process | peak working set GB | private GB |", "|---|---|---|",
          *[f"| {n} | {run[n + '_peak_gb']} | {run[n + '_private_gb']} |" for n in ("llm", "embed", "rerank", "app")],
          f"| **total** | **{sum(run[n + '_peak_gb'] for n in ('llm', 'embed', 'rerank', 'app')):.2f}** | "
          f"**{sum(run[n + '_private_gb'] for n in ('llm', 'embed', 'rerank', 'app')):.2f}** |", "",
          "Peak working set counts the memory-mapped GGUF weights that were touched; private = memory "
          "only this process holds (weights mapped from the file are shared / evictable, not private).", ""]
    fails = [r for r in rows if not r["pass"]]
    if fails:
        L += ["## Failed cases", "", "| qid | family | routed | GPU passed | answer (start) |", "|---|---|---|---|---|"]
        for r in fails:
            g = gpu.get(r["qid"], {})
            L.append(f"| {r['qid']} | {r['family']} | {r['routed']} | {g.get('pass')} | "
                     f"{(r['answer_text'] or r.get('error') or '')[:90].replace('|', '/').replace(chr(10), ' ')} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, default=Path("task3/runtime/llama-b12845"))
    ap.add_argument("--model", type=Path, default=Path("task3/models/qwen3.5-4b-q4km/Qwen3.5-4B-Q4_K_M.gguf"))
    ap.add_argument("--lora", type=Path, default=Path("task3/models/genre-lora/genre-lora-qlora3ep-epoch3-f16.gguf"),
                    help="loaded at scale 0 so RAM = the deployed both-tasks server; '' = no adapter")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=6144, help="per slot (step 5e)")
    ap.add_argument("--checkpoint-step", type=int, default=256)
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--embed-gguf", type=Path,
                    default=Path("task3/models/qwen3-embedding-0.6b/Qwen3-Embedding-0.6B-Q8_0.gguf"))
    ap.add_argument("--rerank-gguf", type=Path,
                    default=Path("task3/models/bge-reranker-base/bge-reranker-base-Q8_0.gguf"))
    ap.add_argument("--embed-threads", type=int, default=4)
    ap.add_argument("--rerank-threads", type=int, default=8, help="the LLM is idle while reranking")
    ap.add_argument("--rerank-depth", type=int, default=20, help="step 5b")
    # step 5c knobs: how much retrieved text goes into the answer prompt, and prompt caching
    ap.add_argument("--k", type=int, default=2, help="retrieved chunks given to the answer model "
                    "(step 5c: 2 with window ±1 = setting C, the CPU default; Task 1 GPU default is 4)")
    ap.add_argument("--window", type=int, default=1, help="neighbour chunks added on each side of a hit")
    ap.add_argument("--prune-top", type=int, default=0,
                    help="T3-2: keep only the best N sentences (+ neighbours) of the answer context; 0 = off")
    ap.add_argument("--server-args", default="--cache-ram 0 --ctx-checkpoints 8",  # step 5e: M2
                    help="extra llama-server flags for the LLM, e.g. '--cache-ram 0 --ctx-checkpoints 8' (step 5e)")
    ap.add_argument("--stream", action="store_true",
                    help="stream the answer call (step 5d) and measure time to first token")
    ap.add_argument("--parallel", type=int, default=2,
                    help="LLM server slots. With 1, the router call evicts the answer prompt's cached "
                         "system prompt (and vice versa); with 2 each keeps its own slot")
    ap.add_argument("--index", default="task1/artifacts/index_shift")
    ap.add_argument("--cases", type=Path, default=Path("task2/artifacts/qa_preservation/cases_40.jsonl"))
    ap.add_argument("--gpu-results", type=Path, default=Path("task2/artifacts/qa_preservation/results_A.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--out", type=Path, default=Path("task3/artifacts/chatbot"))
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.out.mkdir(parents=True, exist_ok=True)
    tag = args.tag + (f"_limit{args.limit}" if args.limit else "")
    res_file = args.out / f"results_{tag}.jsonl"
    if res_file.exists():
        res_file.unlink()  # latency runs are not resumed: a restart changes warm / cold conditions

    from chatbot import Chatbot
    from eval_e2e import Scorer
    from llm_router import LLMRouter
    from rerank import Reranker
    from search import SearchIndex

    cases = [json.loads(l) for l in args.cases.open(encoding="utf-8") if l.strip()]
    if args.limit:
        cases = cases[:args.limit]
    gpu = {r["qid"]: r for r in map(json.loads, args.gpu_results.open(encoding="utf-8"))}

    t0 = time.perf_counter()
    run = {"hardware": smoke.hardware_info(), "threads": args.threads, "model": args.model.name,
           "lora": args.lora.name if str(args.lora) not in ("", ".") else None,
           "embed_threads": args.embed_threads, "rerank_threads": args.rerank_threads,
           "rerank_depth": args.rerank_depth, "power": power_state(), "k": args.k, "window": args.window, "prune_top": args.prune_top,
           "parallel": args.parallel, "cases_file": str(args.cases), "stream": args.stream,
           "server_args": args.server_args, "ctx_per_slot": args.ctx}
    proc = start_server(args)
    url = f"http://127.0.0.1:{args.port}"
    e_url, r_url = f"http://127.0.0.1:{args.port + 2}", f"http://127.0.0.1:{args.port + 3}"
    exe = str(args.bin / f"llama-server{smoke.EXE}")
    small = [
        subprocess.Popen([exe, "-m", str(args.embed_gguf), "--embedding", "--pooling", "last",
                          "-t", str(args.embed_threads), "-c", "2048", "-b", "2048", "-ub", "2048",
                          "--port", str(args.port + 2)],
                         stdout=open(args.out / "embed_server.log", "w", encoding="utf-8"), stderr=subprocess.STDOUT),
        subprocess.Popen([exe, "-m", str(args.rerank_gguf), "--reranking", "-t", str(args.rerank_threads),
                          "-c", "8192", "-np", "16", "-b", "512", "-ub", "512", "--port", str(args.port + 3)],
                         stdout=open(args.out / "rerank_server.log", "w", encoding="utf-8"), stderr=subprocess.STDOUT)]
    try:
        run["server_load_s"] = round(smoke.wait_ready(url, proc, timeout=900), 1)
        smoke.wait_ready(e_url, small[0], timeout=600)
        smoke.wait_ready(r_url, small[1], timeout=600)
        clock = StageClock()
        # wrap at class level, before the objects exist, so every instance is timed
        clock.wrap(SearchIndex, "embed_query", "embed_query")
        clock.wrap(Reranker, "score", "rerank")
        tb = time.perf_counter()
        bot = Chatbot(args.index, f"llamacpp:{url}", rerank=f"llamacpp:{r_url}", embedder=f"llamacpp:{e_url}",
                      rerank_depth=args.rerank_depth, k=args.k, window=args.window,
                      prune_top=args.prune_top or None)
        run["bot_load_s"] = round(time.perf_counter() - tb, 1)
        llm = bot.llm
        plain = llm.generate

        def generate(messages, max_new_tokens=200, on_token=None):
            # the router asks for a short JSON (max_new_tokens 48); answers use 200
            kind = "router" if max_new_tokens <= 64 else "answer"
            t = time.perf_counter()
            out = plain(messages, max_new_tokens, on_token=on_token) if on_token else plain(messages, max_new_tokens)
            tm = llm.last_timings
            clock.llm_calls.append({"kind": kind, "ms": (time.perf_counter() - t) * 1000,
                                    **{k: tm.get(k) or 0 for k in ("prompt_n", "cache_n", "prompt_ms",
                                                                   "predicted_n", "predicted_ms")}})
            return out
        llm.generate = generate
        bot.router = LLMRouter(bot.ix, llm)
        scorer = Scorer(bot.ix, None)

        tw = time.perf_counter()
        bot.ask("What is the story with ID 457580 about?")  # warm-up: loads embedder + reranker lazily
        bot.ask("Who is The Reaper in The Shadows of St. Augustine?")
        run["warmup_s"] = round(time.perf_counter() - tw, 1)

        rows = []
        with res_file.open("w", encoding="utf-8", newline="\n") as f:
            for n, case in enumerate(cases, 1):
                bot.session_story, bot.last_turn = None, None
                clock.reset()
                t = time.perf_counter()
                err, a, timings = None, None, []
                first_tok: list = [None]
                if args.stream:
                    def on_token(piece, _f=first_tok):
                        if _f[0] is None:
                            _f[0] = time.perf_counter()
                    bot.on_token = on_token
                ttft_ms, streamed = None, False
                try:
                    for qq in case["turns"]:
                        first_tok[0] = None
                        t_turn = time.perf_counter()
                        a = bot.ask(qq)
                        timings.append(a.timings)
                        # time to first token of the LAST turn (what the user waits for after asking);
                        # routes without an answer call deliver everything at once → first = full
                        streamed = first_tok[0] is not None
                        ttft_ms = ((first_tok[0] if streamed else time.perf_counter()) - t_turn) * 1000
                    sc = scorer.score(case, a, True)
                except Exception as ex:
                    err, sc = f"{type(ex).__name__}: {ex}", {"pass": False, "route": False}
                stage = collections.Counter()
                for tm in timings:
                    stage.update(dict(tm))
                row = {"qid": case["qid"], "family": case["family"], "turns": case["turns"],
                       "routed": a.intent.route if a else None, "answer_text": a.text if a else None,
                       "ms_total": round((time.perf_counter() - t) * 1000),
                       "ttft_ms": None if ttft_ms is None else round(ttft_ms), "streamed": streamed,
                       "ms_stage": {k: round(v) for k, v in stage.items()},
                       "clock_ms": {k: round(v) for k, v in clock.ms.items()}, "clock_calls": dict(clock.calls),
                       "llm_calls": [{k: (round(v) if isinstance(v, float) else v) for k, v in c.items()}
                                     for c in clock.llm_calls], "error": err, **sc}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                print(f"[{n}/{len(cases)}] {case['qid']} {row['routed']} {row['ms_total'] / 1000:.1f} s "
                      f"(first token {(row['ttft_ms'] or 0) / 1000:.1f} s{'' if streamed else ', not streamed'}) "
                      f"pass={row['pass']} (GPU {gpu.get(case['qid'], {}).get('pass')})", flush=True)
        for name, pr in (("llm", proc), ("embed", small[0]), ("rerank", small[1]), ("app", None)):
            mi = (psutil.Process(pr.pid) if pr else psutil.Process()).memory_info()
            run[f"{name}_peak_gb"] = round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)
            run[f"{name}_private_gb"] = round(getattr(mi, "private", mi.vms) / 2**30, 2)
        run["torch_imported"] = "torch" in sys.modules
        run["power_end"] = power_state()
    finally:
        for pr in (proc, *small):
            pr.terminate()
            try:
                pr.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pr.kill()
    run["wall_s"] = time.perf_counter() - t0
    (args.out / f"run_{tag}.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    report = Path(f"task3/docs/step4_cpu_chatbot_{tag}.md")
    write_report(report, rows, gpu, run)
    print(f"wrote {res_file} and {report}")


if __name__ == "__main__":
    main()
