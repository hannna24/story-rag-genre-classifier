#!/usr/bin/env python3
"""
7_score_all_labels.py — Task 2, enhancement T2-2 (step 1): a score for every one of the 99 genres
=============================================================================================

Why: the classifier writes one genre name and we never see how it ranked the other 98. With all
99 scores we can (a) average several adapters, (b) correct genres the model over- or under-uses,
(c) report top-3 accuracy. Nothing is trained; this only re-reads stories with adapters we already have.

How a score is computed (full-sequence log-probability, normalised over the whole vocabulary):
    score(label) = log P(label tokens, then <|im_end|> | prompt)
The prompt is read ONCE; each of the 99 names then re-uses a copy of that state and feeds only its
own few tokens. The prompt, label tokenization and story text are exactly those of 2_zero_shot.py
(imported, not copied), so the numbers compare with the earlier results.

Built-in check (--check N): for the first N stories, the best of the 99 scores should be the same
genre that the constrained greedy decoder of 2_zero_shot.py returns. They can differ rarely (greedy
chooses token by token, this scores whole names); a mass disagreement means a bug.

Output (default task2/artifacts/label_scores/<name>/):
    scores_<split>.jsonl   one row per story: story_id, gold, scores (99 numbers, in labels.json order),
                           prompt_tokens, seconds   (appended as it goes; --resume continues)
    run_<split>.json       hardware, wall time, peak VRAM, adapter, agreement with the constrained decoder

Usage (GPU, Kaggle 2x T4), one adapter per call:
    python task2/src/7_score_all_labels.py --adapter task2/artifacts/qlora_3ep/adapters/epoch_3 \
        --name run2_ep3 --split val --limit 5 --check 5          # speed + correctness test first
    python task2/src/7_score_all_labels.py --adapter ... --name run2_ep3 --split val --resume
The test split is refused unless --allow-test is passed (the plan scores it once, only if validation passes).
"""
from __future__ import annotations

import argparse
import copy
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
from prompts import END_TOKEN, prompt_text, system_prompt  # noqa: E402

# 2_zero_shot.py starts with a digit, so it cannot be imported by name
_spec = importlib.util.spec_from_file_location("zero_shot", HERE / "2_zero_shot.py")
zs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(zs)


def score_story(llm: HFLLM, system: str, story: str, label_ids: list[list[int]], end_id: int) -> tuple[list[float], int]:
    """99 log-probabilities (one per label, in order) and the prompt length in tokens."""
    torch, tok, model = llm.torch, llm.tok, llm.model
    enc = tok(prompt_text(tok, system, story), return_tensors="pt").to(model.device)
    n_in = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model(**enc, use_cache=True)
        first = torch.log_softmax(out.logits[0, -1].float(), -1)   # distribution of the first label token
        past = out.past_key_values
        scores = []
        for ids in label_ids:
            seq = ids + [end_id]
            lp = float(first[seq[0]])
            if len(seq) > 1:
                # the cache is modified in place by a forward pass, so each name works on its own copy
                step = model(input_ids=torch.tensor([seq[:-1]], device=model.device),
                             past_key_values=copy.deepcopy(past), use_cache=True)
                logp = torch.log_softmax(step.logits[0].float(), -1)
                lp += sum(float(logp[j, seq[j + 1]]) for j in range(len(seq) - 1))
            scores.append(lp)
    return scores, n_in


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="task2/artifacts/splits/splits.jsonl")
    ap.add_argument("--labels", default="task2/artifacts/splits/labels.json")
    ap.add_argument("--stories", default="task1/artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true", help="needed for --split test (it is scored once, by the plan)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16"])
    ap.add_argument("--adapter", required=True, help="a trained LoRA adapter dir")
    ap.add_argument("--name", required=True, help="short name of this adapter, used as the output folder")
    ap.add_argument("--limit", type=int, default=None, help="only the first N stories (quick test)")
    ap.add_argument("--check", type=int, default=0, help="also run the constrained decoder on the first N stories")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="task2/artifacts/label_scores")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("refusing to read the test split: the plan scores it once, only if validation reaches the rule. "
                         "Pass --allow-test then.")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    labels = json.load(open(args.labels, encoding="utf-8"))
    text = {s["id"]: s["clean"] for s in map(json.loads, open(args.stories, encoding="utf-8")) if s["valid"]}
    todo = [r for r in map(json.loads, open(args.splits, encoding="utf-8")) if r["split"] == args.split]
    if args.limit:
        todo = todo[:args.limit]

    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"scores_{args.split}.jsonl"
    done = {}
    if path.exists():
        if args.resume:
            done = {r["story_id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}
        else:
            path.unlink()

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
    allowed, seq_to_label = zs.build_trie(llm.tok, labels, end_id)  # also checks no two labels tokenize alike
    max_len = max(len(s) for s in seq_to_label)
    label_ids = [list(llm.tok(lab, add_special_tokens=False)["input_ids"]) for lab in labels]
    system = system_prompt(labels)
    print(f"{len(todo)} stories ({len(done)} already done) · {len(labels)} labels, up to {max_len} tokens", flush=True)

    t0 = time.perf_counter()
    rows = [done[r["story_id"]] for r in todo if r["story_id"] in done]
    agree = checked = 0
    from tqdm.auto import tqdm
    bar = tqdm(total=len(todo), initial=len(rows), desc=f"{args.name} {args.split}", unit="story", file=sys.stdout,
               mininterval=5, bar_format="{l_bar}{bar}| {n}/{total} [elapsed {elapsed}, left {remaining}]{postfix}")
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(todo):
            if r["story_id"] in done:
                continue
            t = time.perf_counter()
            scores, n_in = score_story(llm, system, text[r["story_id"]], label_ids, end_id)
            row = {"story_id": r["story_id"], "gold": r["genre"], "scores": [round(x, 4) for x in scores],
                   "prompt_tokens": n_in, "population": r["population"], "seconds": round(time.perf_counter() - t, 2)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            if i < args.check:
                greedy, _, _ = zs.classify(llm, system, text[r["story_id"]], allowed, seq_to_label, end_id, max_len)
                best = labels[max(range(len(labels)), key=scores.__getitem__)]
                checked += 1
                agree += best == greedy
                print(f"  check {checked}: best-of-99 = {best!r}, constrained greedy = {greedy!r}"
                      f"{'' if best == greedy else '   <-- DIFFERENT'}", flush=True)
            bar.update(1)
            acc = sum(labels[max(range(len(labels)), key=x['scores'].__getitem__)] == x["gold"] for x in rows) / len(rows)
            bar.set_postfix_str(f"accuracy so far {acc:.3f}")
    bar.close()

    peak = [torch.cuda.max_memory_allocated(g) / 1e9 for g in range(gpus)]
    secs = sorted(r["seconds"] for r in rows)
    run = {"adapter": args.adapter, "name": args.name, "split": args.split, "stories": len(rows),
           "hardware": ", ".join(torch.cuda.get_device_name(g) for g in range(gpus)) or platform.processor(),
           "wall_seconds_this_run": round(time.perf_counter() - t0, 1),
           "seconds_per_story_median": secs[len(secs) // 2] if secs else None,
           "peak_vram_gb": [round(p, 2) for p in peak],
           "check_agreement_with_constrained": f"{agree}/{checked}" if checked else None}
    json.dump(run, open(out / f"run_{args.split}.json", "w"), indent=2)
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
