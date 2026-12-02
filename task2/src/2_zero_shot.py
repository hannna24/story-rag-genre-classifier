#!/usr/bin/env python3
"""
2_zero_shot.py — Task 2, stage 0: what Qwen3.5-4B knows about genre before any training
=====================================================================================

The model reads one story and picks one of the 99 genres. No training, no
examples. This is the "before" point on the metrics curve: every later stage
(head on frozen features, LoRA + head) has to beat it to justify training.

How the answer is constrained
-----------------------------
Free generation would produce names that are not labels ("Sci-Fi", "Dark
Fantasy"), and mapping them back to a label would add a second, fuzzy decision
to the measurement. So decoding is constrained to the label set: a token trie is
built from the 99 genre names, and at every step the model may only produce a
token that continues some genre name (or <|im_end|> where a complete name ends —
"Mystery" is itself a label and a prefix of "Mystery Comedy" / "Mystery
Thriller"). Greedy decoding over that trie returns exactly one valid label.

Why not score all 99 names? Exact log-likelihood of every name needs 99
continuations per story (or a cache copied 99 times — awkward with Qwen3.5's
hybrid DeltaNet cache). Constrained greedy costs one pass over the story plus a
few decoding steps. Its known limit: it commits to the first token, so it can
miss a label whose first token scored lower but whose whole name would score
higher. Acceptable for a baseline; the trained classifier (later stages) scores
all 99 classes at once with its head.

Prompt (prompts.py, shared with training)
------
- System: the task and the 99 genres, one per line, in sorted order. It is the
  same for every story, so a CPU deployment can cache it (Task 3).
- User: the story text only — **no title**. The brief asks for genre "from the
  story text", and titles often name the genre outright.
- Thinking off (`enable_thinking=False`), as in Task 1: a reasoning trace would
  multiply the cost per story.

With `--adapter` the same script evaluates a trained QLoRA adapter (3_train_qlora.py):
same prompt, same constrained decoding, only the weights differ. The adapter is
applied to the bf16 base the chatbot uses — the deployed configuration — not to
the 4-bit base it was trained on.

Output (task2/artifacts/zero_shot/):
    predictions_<split>.jsonl   one row per story: gold, predicted, label log-prob,
                                prompt tokens, seconds (appended as it goes;
                                --resume continues a dropped Kaggle session)
    report_<split>.md           accuracy, macro precision / recall / F1, accuracy by
                                population (full / flash), most frequent confusions,
                                hardware, wall time, peak VRAM

Usage (GPU; Kaggle 2x T4 splits the model across both cards)
-----
    python task2/src/2_zero_shot.py --limit 5          # quick check first
    python task2/src/2_zero_shot.py                     # the 200 test stories
    python task2/src/2_zero_shot.py --split val         # the 100 validation stories
    python task2/src/2_zero_shot.py --split val --adapter task2/artifacts/qlora/adapters/epoch_1 \
        --out task2/artifacts/qlora/eval_epoch_1        # a trained epoch
"""
from __future__ import annotations

import argparse
import collections
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "task1" / "src" / "chatbot"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import HFLLM  # noqa: E402  — the same loader as the Task 1 chatbot
from prompts import END_TOKEN, prompt_text, system_prompt  # noqa: E402


# ---------------------------------------------------------------------------- #
# constrained decoding
# ---------------------------------------------------------------------------- #
def build_trie(tok, labels: list[str], end_id: int) -> tuple[dict, dict]:
    """prefix (tuple of token ids) → allowed next token ids; full sequence → label.
    Labels are tokenized as the assistant would write them: at the start of the
    reply, with no leading space."""
    allowed: dict[tuple, set] = collections.defaultdict(set)
    seq_to_label: dict[tuple, str] = {}
    for lab in labels:
        ids = tuple(tok(lab, add_special_tokens=False)["input_ids"])
        if ids in seq_to_label:
            raise ValueError(f"two labels tokenize the same: {lab!r} / {seq_to_label[ids]!r}")
        seq_to_label[ids] = lab
        for i in range(len(ids)):
            allowed[ids[:i]].add(ids[i])
        allowed[ids].add(end_id)  # a complete name may end here
    return dict(allowed), seq_to_label


def classify(llm: HFLLM, system: str, story: str, allowed: dict, seq_to_label: dict, end_id: int,
             max_len: int) -> tuple[str, float, int]:
    """(predicted label, log-prob of the chosen tokens among the allowed ones, prompt tokens)."""
    torch, tok, model = llm.torch, llm.tok, llm.model
    enc = tok(prompt_text(tok, system, story), return_tensors="pt").to(model.device)
    n_in = enc["input_ids"].shape[1]

    def allowed_fn(_batch_id, input_ids):
        nxt = allowed.get(tuple(input_ids[n_in:].tolist()))
        return sorted(nxt) if nxt else [end_id]

    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_len + 1, do_sample=False,
                             prefix_allowed_tokens_fn=allowed_fn, eos_token_id=end_id,
                             pad_token_id=tok.pad_token_id or end_id,
                             output_scores=True, return_dict_in_generate=True)
    gen = out.sequences[0, n_in:].tolist()
    # scores are the masked logits per step: log_softmax over them = probability among allowed tokens
    logp = sum(float(torch.log_softmax(s[0].float(), -1)[t]) for s, t in zip(out.scores, gen))
    if gen and gen[-1] == end_id:
        gen = gen[:-1]
    return seq_to_label.get(tuple(gen), "<invalid>"), logp, n_in


# ---------------------------------------------------------------------------- #
# metrics (plain Python: no scikit-learn needed)
# ---------------------------------------------------------------------------- #
def metrics(rows: list[dict], labels: list[str]) -> dict:
    """Accuracy and macro precision / recall / F1 over the 99 classes. A class never
    predicted has precision 0 (as sklearn's zero_division=0)."""
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        if r["pred"] == r["gold"]:
            tp[r["gold"]] += 1
        else:
            fp[r["pred"]] += 1
            fn[r["gold"]] += 1
    P, R, F = [], [], []
    for c in labels:
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        r = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        P.append(p)
        R.append(r)
        F.append(2 * p * r / (p + r) if p + r else 0.0)
    n = len(labels)
    return {"n": len(rows), "accuracy": sum(tp.values()) / len(rows) if rows else 0.0,
            "macro_precision": sum(P) / n, "macro_recall": sum(R) / n, "macro_f1": sum(F) / n,
            "never_predicted": sum(1 for c in labels if tp[c] + fp[c] == 0)}


def report(rows: list[dict], labels: list[str], split: str, run: dict) -> str:
    m = metrics(rows, labels)
    title = f"Qwen3.5-4B + adapter `{run['adapter']}`" if run.get("adapter") else "zero-shot Qwen3.5-4B"
    lines = [f"# Task 2 — {title}, {split} split", "",
             "Constrained greedy decoding over the 99 genre names; story text only (no title). "
             "Script: `task2/src/2_zero_shot.py`.", "",
             "| Metric | Value |", "|---|---|",
             f"| Stories | {m['n']} |",
             f"| Accuracy | {m['accuracy']:.3f} |",
             f"| Macro precision | {m['macro_precision']:.3f} |",
             f"| Macro recall | {m['macro_recall']:.3f} |",
             f"| Macro F1 | {m['macro_f1']:.3f} |",
             f"| Genres never predicted | {m['never_predicted']} of {len(labels)} |", "",
             "| Population | Stories | Accuracy |", "|---|---|---|"]
    for pop in ("full", "flash"):
        sub = [r for r in rows if r["population"] == pop]
        if sub:
            lines.append(f"| {pop} | {len(sub)} | {sum(r['pred'] == r['gold'] for r in sub) / len(sub):.3f} |")
    conf = collections.Counter((r["gold"], r["pred"]) for r in rows if r["pred"] != r["gold"])
    lines += ["", "Most frequent confusions (gold → predicted):", "", "| Gold | Predicted | Count |", "|---|---|---|"]
    lines += [f"| {g} | {p} | {c} |" for (g, p), c in conf.most_common(15)]
    preds = collections.Counter(r["pred"] for r in rows)
    lines += ["", "Most predicted genres: " + ", ".join(f"{p} ({c})" for p, c in preds.most_common(8))]
    secs = sorted(r["seconds"] for r in rows)
    lines += ["", "## Run", "", "| | |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in run.items() if k != "adapter"]
    if secs:
        lines.append(f"| Seconds per story | median {secs[len(secs) // 2]:.2f}, max {secs[-1]:.2f} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="task2/artifacts/splits/splits.jsonl")
    ap.add_argument("--labels", default="task2/artifacts/splits/labels.json")
    ap.add_argument("--stories", default="task1/artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N stories (quick check)")
    ap.add_argument("--resume", action="store_true", help="skip stories already in the predictions file")
    ap.add_argument("--adapter", default=None, help="a trained LoRA adapter dir (3_train_qlora.py); none = zero-shot")
    ap.add_argument("--out", default="task2/artifacts/zero_shot")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    labels = json.load(open(args.labels, encoding="utf-8"))
    text = {s["id"]: s["clean"] for s in map(json.loads, open(args.stories, encoding="utf-8")) if s["valid"]}
    todo = [r for r in map(json.loads, open(args.splits, encoding="utf-8")) if r["split"] == args.split]
    if args.limit:
        todo = todo[:args.limit]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / f"predictions_{args.split}.jsonl"
    done = {}
    if pred_path.exists():
        if args.resume:
            done = {r["story_id"]: r for r in map(json.loads, open(pred_path, encoding="utf-8"))}
        else:
            pred_path.unlink()

    llm = HFLLM(args.model, args.dtype)
    if args.adapter:
        from peft import PeftModel
        llm.model = PeftModel.from_pretrained(llm.model, args.adapter).eval()
        n_lora = sum(1 for n, _ in llm.model.named_modules() if n.endswith("lora_A"))
        if n_lora == 0:  # module names did not match: this would evaluate the base model by mistake
            raise SystemExit(f"adapter {args.adapter} attached to no layer — check the model class")
        print(f"adapter {args.adapter}: {n_lora} LoRA layers", flush=True)
    torch = llm.torch
    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for i in range(gpus):
        torch.cuda.reset_peak_memory_stats(i)
    end_id = llm.tok.convert_tokens_to_ids(END_TOKEN)
    allowed, seq_to_label = build_trie(llm.tok, labels, end_id)
    max_len = max(len(s) for s in seq_to_label)
    system = system_prompt(labels)
    print(f"{len(todo)} stories ({len(done)} already done) · labels tokenize to ≤ {max_len} tokens", flush=True)

    t0 = time.perf_counter()
    rows = [done[r["story_id"]] for r in todo if r["story_id"] in done]
    from tqdm.auto import tqdm
    bar = tqdm(total=len(todo), initial=len(rows), desc=args.split, unit="story", file=sys.stdout, mininterval=5,
               bar_format="{l_bar}{bar}| {n}/{total} [elapsed {elapsed}, left {remaining}]{postfix}")
    with open(pred_path, "a", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(todo, 1):
            if r["story_id"] in done:
                continue
            t = time.perf_counter()
            pred, logp, n_in = classify(llm, system, text[r["story_id"]], allowed, seq_to_label, end_id, max_len)
            row = {"story_id": r["story_id"], "gold": r["genre"], "pred": pred, "correct": pred == r["genre"],
                   "logp": round(logp, 4), "prompt_tokens": n_in, "population": r["population"],
                   "seconds": round(time.perf_counter() - t, 2)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)
            bar.update(1)
            bar.set_postfix_str(f"accuracy so far {sum(x['correct'] for x in rows) / len(rows):.3f}")
    bar.close()

    peak = [torch.cuda.max_memory_allocated(i) / 1e9 for i in range(gpus)]
    run = {"Model": f"{args.model} ({args.dtype}), thinking off"
                    + (f", adapter `{args.adapter}`" if args.adapter else ", no adapter (zero-shot)"),
           "Hardware": ", ".join(torch.cuda.get_device_name(i) for i in range(gpus)) or platform.processor(),
           "Model load (s)": llm.load_seconds,
           "Wall time, this run (s)": round(time.perf_counter() - t0, 1),
           "Peak VRAM (GB)": " + ".join(f"{p:.2f}" for p in peak) + (f" = {sum(peak):.2f}" if len(peak) > 1 else ""),
           "torch / transformers": f"{torch.__version__} / {__import__('transformers').__version__}"}
    rep = report(rows, labels, args.split, {**run, "adapter": args.adapter} if args.adapter else run)
    (out / f"report_{args.split}.md").write_text(rep, encoding="utf-8", newline="\n")
    print("\n" + rep)


if __name__ == "__main__":
    main()
