#!/usr/bin/env python3
"""
6_check_synthetic.py — Task 2, enhancement T2-4 (step 1): how does the current classifier see the
generated stories?
=========================================================================================

Before spending hours training on 333 stories written by an LLM, ask the model we already have
(Qwen3.5-4B + the final adapter, run 2 epoch 3) to label them. The prompt, the constrained
decoder and the story text handling are exactly those of 2_zero_shot.py (imported, not copied),
so the numbers compare with the 0.715 measured on the real test stories.

What the result means (read as a report, not a filter)
-----------------------------------------------------
- Accuracy about 0.9 or higher: the generated stories are cleaner / easier than the real ones;
  training on them is unlikely to teach the model much.
- Accuracy about 0.4 or lower: some stories may be off-genre, or the labels overlap too much.
- About 0.6 - 0.8: similar to the real stories, the good case.
A disagreement does NOT prove a story is wrong: many genre names are near-synonyms (Comedy / Humor,
Spy Fiction / Espionage). The disagreement list is for a human to review; nothing is dropped here.

Input: the generated stories (jsonl, one object per line: genre, kind, title, text). Each gets a
synth_id = its line number, so rows can be traced back.

Output (default task2/artifacts/synthetic/check/):
    predictions_synthetic.jsonl   one row per story (appended as it goes; --resume continues)
    report_synthetic.md           accuracy overall / by kind / on the hard genres, per-genre misses,
                                  the disagreement list with the model's confidence

Usage (GPU, Kaggle 2x T4)
-----
    python task2/src/6_check_synthetic.py --limit 5            # quick check first
    python task2/src/6_check_synthetic.py --resume             # all 333 (~40 min on 2x T4)
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "task1" / "src" / "chatbot"))
sys.path.insert(0, str(HERE))
from llm import HFLLM  # noqa: E402
from prompts import END_TOKEN, system_prompt  # noqa: E402

# 2_zero_shot.py starts with a digit, so it cannot be imported by name
_spec = importlib.util.spec_from_file_location("zero_shot", HERE / "2_zero_shot.py")
zs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(zs)


def build_report(rows: list[dict], labels: list[str], run: dict, real_test_accuracy: float) -> str:
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n if n else 0.0
    lines = ["# Task 2 — current classifier on the generated stories (T2-4, step 1)", "",
             f"Model: Qwen3.5-4B + adapter `{run['adapter']}`. Same prompt and constrained decoder as "
             "`2_zero_shot.py`; story text only. Script: `task2/src/6_check_synthetic.py`.", "",
             "| Metric | Value |", "|---|---|",
             f"| Generated stories | {n} |",
             f"| Accuracy | {acc:.3f} |",
             f"| For comparison: real test stories (200) | {real_test_accuracy:.3f} |",
             f"| Genres never predicted | {sum(1 for c in labels if not any(r['pred'] == c for r in rows))} of {len(labels)} |", "",
             "| Kind | Stories | Accuracy |", "|---|---|---|"]
    for kind in ("full", "flash"):
        sub = [r for r in rows if r["kind"] == kind]
        if sub:
            lines.append(f"| {kind} | {len(sub)} | {sum(r['correct'] for r in sub) / len(sub):.3f} |")
    # the 18 genres that got 4 full stories are the ones the plan marked as the most confused
    hard_genres = sorted({r["gold"] for r in rows if sum(1 for x in rows if x["gold"] == r["gold"] and x["kind"] == "full") >= 4})
    hard = [r for r in rows if r["gold"] in hard_genres]
    if hard:
        lines += ["", f"The {len(hard_genres)} genres written with 4 full stories (the ones the model confuses most): "
                      f"{len(hard)} stories, accuracy {sum(r['correct'] for r in hard) / len(hard):.3f}."]
    by_genre = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_genre[r["gold"]][0] += r["correct"]
        by_genre[r["gold"]][1] += 1
    zero = [g for g in labels if g in by_genre and by_genre[g][0] == 0]
    lines += ["", f"Genres where none of the generated stories was labelled correctly: {len(zero)}"
                  + (" — " + ", ".join(zero) if zero else ""), ""]
    wrong = sorted((r for r in rows if not r["correct"]), key=lambda r: r["logp"], reverse=True)
    lines += [f"## Disagreements ({len(wrong)}), most confident first", "",
              "A confident disagreement is the most worth reading; it is not proof that the story is wrong.", "",
              "| synth_id | Kind | Written as | Model says | Confidence (log-prob) | Title |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['synth_id']} | {r['kind']} | {r['gold']} | {r['pred']} | {r['logp']:.2f} | {r['title']} |" for r in wrong]
    secs = sorted(r["seconds"] for r in rows)
    lines += ["", "## Run", "", "| | |", "|---|---|"] + [f"| {k} | {v} |" for k, v in run.items() if k != "adapter"]
    if secs:
        lines.append(f"| Seconds per story | median {secs[len(secs) // 2]:.2f}, max {secs[-1]:.2f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stories", default="task2/artifacts/synthetic/synthetic_stories.jsonl")
    ap.add_argument("--labels", default="task2/artifacts/splits/labels.json")
    ap.add_argument("--adapter", default="task2/artifacts/qlora_3ep/adapters/epoch_3")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--real-test-accuracy", type=float, default=0.715, help="printed for comparison only")
    ap.add_argument("--out", default="task2/artifacts/synthetic/check")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    labels = json.load(open(args.labels, encoding="utf-8"))
    stories = []
    for i, line in enumerate(open(args.stories, encoding="utf-8"), 1):
        if line.strip():
            o = json.loads(line)
            if o["genre"] not in labels:
                raise SystemExit(f"line {i}: genre {o['genre']!r} is not one of the {len(labels)} labels")
            stories.append({**o, "synth_id": i})
    if args.limit:
        stories = stories[:args.limit]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions_synthetic.jsonl"
    done = {}
    if pred_path.exists():
        if args.resume:
            done = {r["synth_id"]: r for r in map(json.loads, open(pred_path, encoding="utf-8"))}
        else:
            pred_path.unlink()

    llm = HFLLM(args.model, args.dtype)
    from peft import PeftModel
    llm.model = PeftModel.from_pretrained(llm.model, args.adapter).eval()
    n_lora = sum(1 for n, _ in llm.model.named_modules() if n.endswith("lora_A"))
    if n_lora == 0:
        raise SystemExit(f"adapter {args.adapter} attached to no layer — would score the base model by mistake")
    print(f"adapter {args.adapter}: {n_lora} LoRA layers", flush=True)
    torch = llm.torch
    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for g in range(gpus):
        torch.cuda.reset_peak_memory_stats(g)
    end_id = llm.tok.convert_tokens_to_ids(END_TOKEN)
    allowed, seq_to_label = zs.build_trie(llm.tok, labels, end_id)
    max_len = max(len(s) for s in seq_to_label)
    system = system_prompt(labels)
    print(f"{len(stories)} stories ({len(done)} already done)", flush=True)

    t0 = time.perf_counter()
    rows = [done[s["synth_id"]] for s in stories if s["synth_id"] in done]
    from tqdm.auto import tqdm
    bar = tqdm(total=len(stories), initial=len(rows), desc="synthetic", unit="story", file=sys.stdout, mininterval=5,
               bar_format="{l_bar}{bar}| {n}/{total} [elapsed {elapsed}, left {remaining}]{postfix}")
    with open(pred_path, "a", encoding="utf-8", newline="\n") as f:
        for s in stories:
            if s["synth_id"] in done:
                continue
            t = time.perf_counter()
            pred, logp, n_in = zs.classify(llm, system, s["text"], allowed, seq_to_label, end_id, max_len)
            row = {"synth_id": s["synth_id"], "gold": s["genre"], "pred": pred, "correct": pred == s["genre"],
                   "logp": round(logp, 4), "prompt_tokens": n_in, "kind": s["kind"], "title": s["title"],
                   "seconds": round(time.perf_counter() - t, 2)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)
            bar.update(1)
            bar.set_postfix_str(f"accuracy so far {sum(x['correct'] for x in rows) / len(rows):.3f}")
    bar.close()

    peak = [torch.cuda.max_memory_allocated(g) / 1e9 for g in range(gpus)]
    run = {"adapter": args.adapter,
           "Model": f"{args.model} ({args.dtype}), thinking off, adapter `{args.adapter}`",
           "Hardware": ", ".join(torch.cuda.get_device_name(g) for g in range(gpus)) or platform.processor(),
           "Wall time, this run (s)": round(time.perf_counter() - t0, 1),
           "Peak VRAM (GB)": " + ".join(f"{p:.2f}" for p in peak)}
    rep = build_report(rows, labels, run, args.real_test_accuracy)
    (out / "report_synthetic.md").write_text(rep, encoding="utf-8", newline="\n")
    print("\n" + rep[:3000])


if __name__ == "__main__":
    main()
