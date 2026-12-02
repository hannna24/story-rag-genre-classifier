"""Task 3, step 3 — the Task 2 genre classifier on CPU (llama.cpp, same model as the chatbot).

What is deployed
  * base model: Qwen3.5-4B Q4_K_M GGUF — the same file the chatbot uses (step 2)
  * genre adapter: the Task 2 QLoRA adapter (run 2, epoch 3) converted to GGUF with
    llama.cpp's convert_lora_to_gguf.py (f16, 65 MB, 248/248 A/B pairs)
  * ONE llama-server process. The adapter is loaded with --lora-init-without-apply,
    i.e. scale 0 by default (= the plain base model the chatbot needs), and each
    classification request switches it on for itself with "lora": [{"id": 0, "scale": 1}].
    So one copy of the weights serves both tasks — the CPU counterpart of Task 2's
    "adapter on / disable_adapter()" design, with no second model in RAM.

Same prompt and the same decoding rule as on the GPU
  * prompt built from task2/src/prompts.py (system = task + the 99 genres; user = full story
    text, no title; thinking off) through the model's own chat template (--jinja)
  * output constrained to exactly one of the 99 names by a GBNF grammar (the GPU run used a
    token trie; both allow only complete label strings, then stop)
  * full story, no truncation (decided 2026-11-29 — no length sweep)

What is measured (per story): prediction, agreement with the GPU prediction for the same
story, prompt tokens (must equal the GPU's count — a check that the prompt is identical),
tokens served from the prompt cache, prefill / decode time, wall time; plus server peak RAM.

Evaluation set: --subset per_genre (default) = one TEST story per genre, seed 42 (99 stories),
compared with the GPU run's predictions on the SAME stories (paired); --subset all = the 200.

Usage:
  python task3/src/3_cpu_classify.py --limit 2          # code check only
  python task3/src/3_cpu_classify.py                    # 99-story paired test (~1 h)
  python task3/src/3_cpu_classify.py --subset all       # all 200 test stories (~2 h)
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


smoke = _load("smoke", HERE / "1_cpu_smoke_test.py")              # server helpers
sys.path.insert(0, str(ROOT / "task2" / "src"))
import prompts  # noqa: E402  — the one Task 2 prompt
t2eval = _load("t2eval", ROOT / "task2" / "src" / "2_zero_shot.py")  # metrics() as on the GPU


def label_grammar(labels: list[str]) -> str:
    """GBNF: the answer is exactly one label. Longer names first is not needed (GBNF is not
    first-match), but "Mystery" vs "Mystery Thriller" both stay reachable."""
    esc = [l.replace("\\", "\\\\").replace('"', '\\"') for l in labels]
    return "root ::= " + " | ".join(f'"{l}"' for l in esc) + "\n"


def pick_stories(splits: Path, subset: str) -> list[dict]:
    test = [r for r in map(json.loads, splits.open(encoding="utf-8")) if r["split"] == "test"]
    if subset == "all":
        return test
    by_genre: dict[str, list] = collections.defaultdict(list)
    for r in test:
        by_genre[r["genre"]].append(r)
    rng = random.Random(42)
    return [rng.choice(by_genre[g]) for g in sorted(by_genre)]


def start_server(args) -> subprocess.Popen:
    cmd = [str(args.bin / f"llama-server{smoke.EXE}"), "-m", str(args.model),
           "--lora", str(args.lora), "--lora-init-without-apply",
           "-t", str(args.threads), "-c", str(args.ctx), "-np", "1", "--port", str(args.port), "--jinja",
           "--checkpoint-min-step", str(args.checkpoint_step)] + args.server_args.split()
    print("$", " ".join(cmd), flush=True)
    log = open(args.out / "server.log", "w", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def classify(base: str, system: str, story: str, grammar: str) -> dict:
    payload = {"messages": prompts.messages(system, story), "max_tokens": 16, "temperature": 0,
               "grammar": grammar, "cache_prompt": True, "lora": [{"id": 0, "scale": 1.0}],
               "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter()
    r = smoke.post_json(base + "/v1/chat/completions", payload, timeout=1800)
    tm = r.get("timings", {})
    return {"pred": r["choices"][0]["message"]["content"].strip(), "seconds": round(time.perf_counter() - t0, 2),
            "prompt_new": tm.get("prompt_n"), "cached": tm.get("cache_n"),
            "prefill_ms": tm.get("prompt_ms"), "decode_ms": tm.get("predicted_ms"),
            "gen_tokens": tm.get("predicted_n")}


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def write_report(path: Path, rows: list[dict], labels: list[str], run: dict) -> None:
    cpu = t2eval.metrics(rows, labels)
    gpu = t2eval.metrics([{**r, "pred": r["gpu_pred"]} for r in rows], labels)
    agree = sum(r["pred"] == r["gpu_pred"] for r in rows)
    secs = [r["seconds"] for r in rows]
    toks = [r["prompt_tokens"] for r in rows]
    tps = [r["prompt_new"] / (r["prefill_ms"] / 1000) for r in rows if r["prefill_ms"]]
    L = ["# Task 3 · step 3 — genre classifier on CPU (Qwen3.5-4B Q4_K_M + genre LoRA, llama.cpp)", "",
         f"- {run['hardware']['cpu']} — {run['threads']} threads, {run['hardware']['ram_gb']} GB RAM; "
         f"llama.cpp {run['bin']}; wall time {run['wall_s']:.0f} s",
         f"- Stories: {len(rows)} TEST stories ({run['subset']}); full story text, no truncation; "
         "same prompt and label-constrained greedy decoding as the GPU evaluation", "",
         "## Accuracy — CPU vs GPU on the same stories (paired)", "",
         "| | CPU (Q4_K_M base + f16 LoRA) | GPU (bf16 base + LoRA, Task 2) |", "|---|---|---|",
         f"| Accuracy | {cpu['accuracy']:.3f} | {gpu['accuracy']:.3f} |",
         f"| Macro precision | {cpu['macro_precision']:.3f} | {gpu['macro_precision']:.3f} |",
         f"| Macro recall | {cpu['macro_recall']:.3f} | {gpu['macro_recall']:.3f} |",
         f"| Macro F1 | {cpu['macro_f1']:.3f} | {gpu['macro_f1']:.3f} |", "",
         f"Prediction agreement CPU = GPU: **{agree}/{len(rows)} ({agree / len(rows):.1%})**. "
         f"Only CPU right: {sum(r['correct'] and not r['gpu_correct'] for r in rows)}; "
         f"only GPU right: {sum(r['gpu_correct'] and not r['correct'] for r in rows)}. "
         f"Prompt token count equal to the GPU's for {sum(r['prompt_tokens'] == r['gpu_prompt_tokens'] for r in rows)}"
         f"/{len(rows)} stories (identical prompt check).", "",
         "## Latency (seconds per story, sequential, one request at a time)", "",
         "| | median | p95 | max | mean |", "|---|---|---|---|---|",
         f"| Wall time | {pct(secs, .5):.1f} | {pct(secs, .95):.1f} | {max(secs):.1f} | {sum(secs) / len(secs):.1f} |",
         f"| Prompt tokens | {pct(toks, .5):.0f} | {pct(toks, .95):.0f} | {max(toks)} | {sum(toks) / len(toks):.0f} |", "",
         f"Prefill speed median {pct(tps, .5):.1f} tok/s; tokens served from the prompt cache: median "
         f"{pct([r['cached'] or 0 for r in rows], .5)}; server peak working set {run.get('peak_wset_gb')} GB "
         f"(load {run.get('load_s')} s).", ""]
    for pop in ("full", "flash"):
        sub = [r for r in rows if r["population"] == pop]
        if sub:
            L.append(f"- {pop}: {len(sub)} stories, accuracy CPU {sum(r['correct'] for r in sub) / len(sub):.3f} / "
                     f"GPU {sum(r['gpu_correct'] for r in sub) / len(sub):.3f}, median "
                     f"{pct([r['seconds'] for r in sub], .5):.1f} s")
    dis = [r for r in rows if r["pred"] != r["gpu_pred"]]
    if dis:
        L += ["", "## Stories where CPU and GPU disagree", "", "| story | gold | CPU | GPU |", "|---|---|---|---|"]
        L += [f"| {r['story_id']} | {r['gold']} | {r['pred']} | {r['gpu_pred']} |" for r in dis]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, default=Path("task3/runtime/llama-b12845"))
    ap.add_argument("--model", type=Path, default=Path("task3/models/qwen3.5-4b-q4km/Qwen3.5-4B-Q4_K_M.gguf"))
    ap.add_argument("--lora", type=Path, default=Path("task3/models/genre-lora/genre-lora-qlora3ep-epoch3-f16.gguf"))
    ap.add_argument("--subset", choices=["per_genre", "all"], default="per_genre")
    ap.add_argument("--limit", type=int, default=0, help="first N stories only (code check)")
    ap.add_argument("--threads", type=int, default=8, help="prefill dominates and scales to 8 (step 2)")
    ap.add_argument("--ctx", type=int, default=6144, help="longest prompt ≈ 4.6K tokens")
    ap.add_argument("--checkpoint-step", type=int, default=256,
                    help="Qwen3.5 has a recurrent (DeltaNet) state, so a cached prefix can only be "
                         "reused from a saved checkpoint; small spacing lets the shared system prompt "
                         "be reused across stories")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--server-args", default="",
                    help="extra llama-server flags; step 5e's memory setting: '--cache-ram 0 --ctx-checkpoints 8'")
    ap.add_argument("--tag", default="", help="suffix for output names (keeps re-checks apart)")
    ap.add_argument("--labels", type=Path, default=Path("task2/artifacts/splits/labels.json"))
    ap.add_argument("--splits", type=Path, default=Path("task2/artifacts/splits/splits.jsonl"))
    ap.add_argument("--stories", type=Path, default=Path("task1/artifacts/dataset/stories_clean.jsonl"))
    ap.add_argument("--gpu-preds", type=Path,
                    default=Path("task2/artifacts/qlora_3ep/test_epoch_3/predictions_test.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("task3/artifacts/classify"))
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.subset}" + (f"_limit{args.limit}" if args.limit else "") + (f"_{args.tag}" if args.tag else "")
    report = args.report or Path(f"task3/docs/step3_cpu_classify_{tag}.md")

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    system = prompts.system_prompt(labels)
    grammar = label_grammar(labels)
    text = {s["id"]: s["clean"] for s in map(json.loads, args.stories.open(encoding="utf-8")) if s["valid"]}
    gpu = {r["story_id"]: r for r in map(json.loads, args.gpu_preds.open(encoding="utf-8"))}
    todo = pick_stories(args.splits, args.subset)
    if args.limit:
        todo = todo[:args.limit]

    pred_file = args.out / f"predictions_{tag}.jsonl"
    done = {json.loads(l)["story_id"]: json.loads(l) for l in pred_file.open(encoding="utf-8")} \
        if pred_file.exists() else {}
    print(f"{len(todo)} stories, {len(done)} already done (resume)", flush=True)

    t0 = time.perf_counter()
    run = {"hardware": smoke.hardware_info(), "threads": args.threads, "subset": tag, "bin": args.bin.name,
           "server_args": args.server_args,
           "model": args.model.name, "lora": args.lora.name}
    proc = start_server(args)
    base = f"http://127.0.0.1:{args.port}"
    try:
        run["load_s"] = round(smoke.wait_ready(base, proc), 2)
        with pred_file.open("a", encoding="utf-8") as f:
            for i, s in enumerate(todo):
                if s["story_id"] in done:
                    continue
                g = gpu[s["story_id"]]
                r = classify(base, system, text[s["story_id"]], grammar)
                row = {"story_id": s["story_id"], "gold": s["genre"], "population": s["population"], **r,
                       "correct": r["pred"] == s["genre"],
                       "prompt_tokens": (r["prompt_new"] or 0) + (r["cached"] or 0),
                       "gpu_pred": g["pred"], "gpu_correct": g["correct"], "gpu_prompt_tokens": g["prompt_tokens"],
                       "gpu_seconds": g["seconds"]}
                f.write(json.dumps(row) + "\n")
                f.flush()
                done[s["story_id"]] = row
                print(f"[{i + 1}/{len(todo)}] {s['story_id']} gold={s['genre']!r} cpu={r['pred']!r} "
                      f"gpu={g['pred']!r} {r['seconds']} s (new {r['prompt_new']}, cached {r['cached']})", flush=True)
        mi = psutil.Process(proc.pid).memory_info()
        run["peak_wset_gb"] = round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    run["wall_s"] = time.perf_counter() - t0
    rows = [done[s["story_id"]] for s in todo if s["story_id"] in done]
    (args.out / f"run_{tag}.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    write_report(report, rows, labels, run)
    print(f"wrote {pred_file} and {report}")


if __name__ == "__main__":
    main()
