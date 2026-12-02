#!/usr/bin/env python3
"""
3_train_qlora.py — Task 2, stage 1: generative QLoRA genre classifier on Qwen3.5-4B
===================================================================================

The model learns to answer the zero-shot prompt (prompts.py) with the right genre
name. Same prompt, same constrained decoding at evaluation (2_zero_shot.py
--adapter): the before/after comparison differs only in the weights.

Why generative QLoRA
--------------------
- **Generative** (the model writes the genre name) rather than a classification
  head: the classifier stays the same causal LM the chatbot uses, with nothing
  added but a LoRA adapter, and the zero-shot baseline is measured with the very
  same prompt and decoding, so "before" and "after" are directly comparable.
- **LoRA, not full fine-tuning**: the 4B base weights never change. The chatbot
  (Task 1) runs on the base with the adapter off, so classification training
  cannot degrade question answering — the adapter is a separate file of a few
  tens of MB. (Evidence that QA is unchanged comes in a later step.)
- **QLoRA (4-bit NF4 base)**: Kaggle's T4s have 15.6 GB and no bf16. A 4-bit base
  (~3 GB) leaves room for full-length stories (up to ~4.1K tokens with the
  prompt) with gradient checkpointing.

Training data
-------------
The 699 training stories of the fixed split (1_make_splits.py), full length, no
augmentation. One example per story: the zero-shot prompt, then the genre name
and <|im_end|>. **Loss on the answer tokens only** (≤ 7 tokens): the model is
taught which genre, not to reproduce the stories.

Memory: only the logits of the answer positions are computed (`logits_to_keep`).
Full logits for a 4K-token story would be 4K × 248K vocabulary ≈ 4 GB in fp32;
the answer needs ≤ 7 positions.

Hyperparameters (standard QLoRA starting point; see the Task 2 write-up)
---------------
    LoRA r 16, alpha 32, dropout 0.05, on every linear layer of the language
    model (attention, Gated DeltaNet and MLP projections; not the vision encoder,
    not lm_head)
    learning rate 2e-4, cosine decay, 3% warmup, AdamW, weight decay 0
    batch 1 per GPU × 8 accumulation × 2 GPUs = 16 stories per optimizer step
    fp16 compute (the T4 has no bf16), LoRA weights in fp32, seed 42

Two epochs now, a third only if needed
--------------------------------------
The learning-rate schedule is planned for `--epochs 3`, and `--stop-after 2`
stops after two. If two are not enough, `--resume --stop-after 3` continues from
the epoch-2 checkpoint (optimizer, scheduler and data order restored) on the
same schedule, so a 3-epoch run in two sittings equals one in a single sitting.
(Planning the schedule for 2 and then adding one would restart the learning rate
from scratch.) The cost: after epoch 2 the learning rate has not fully decayed.

What actually happened (2026-11-28): the Kaggle session ended after epoch 2 and
took the checkpoint (optimizer state) with it, so `--resume` was impossible.
Two ways were weighed:
  A. retrain all 3 epochs from scratch with the same seed (`--stop-after 3`):
     exactly the planned schedule; ~2 h of GPU — **chosen**;
  B. continue from the epoch-2 adapter (`--init-adapter .../epoch_2 --epoch-offset 2
     --epochs 1 --stop-after 1 --lr 9e-5 --warmup 0 --init-scale 1024`): ~40 min,
     but the AdamW moments restart and the schedule tail is an approximation.
The options for B stay in the script (unused). `--init-scale` would also start
fp16 at loss scale 2^10 instead of 2^16, where the first ~12 steps overflowed
and were skipped (grad norm NaN in the log).

Augmentation experiment (`--augment-windows W`, 2026-11-28)
-----------------------------------------------------------
With 7 training stories per genre, the model sees each genre from very few
angles. `--augment-windows 768` adds, for every training story of at least
1.5 × W tokens, consecutive windows of whole paragraphs of about W tokens, each
labelled with the story's genre — next to the full story, which stays in. A last
window shorter than W/2 is merged into the one before. Validation and test are
never augmented: they are scored on whole stories exactly as before, so the
numbers compare directly with the plain runs. At W = 768: 699 stories → 1,489
examples (+790 windows), ~2.5 h for 2 epochs on 2× T4 (estimated from run 2's
3.65 s per 1.65K-token example).
Decision rule fixed before running: adopt only if validation accuracy at epoch 2
beats the plain runs (0.72 / 0.74) by ≥ 5 points — above the 2–6 point run-to-run
spread measured between runs 1 and 2.

Generated stories (`--synthetic FILE`, 2026-11-30, enhancement T2-4)
--------------------------------------------------------------------
333 stories written by an LLM (2 full + 1 flash per genre, 4 full + 1 flash for the 18 most confused
genres) are added to the 699 real training stories: 1,032 examples, 65 optimizer steps per epoch.
Same prompt, same hyperparameters, same seed; only the data differs. Validation and test are never
touched, so the numbers compare directly with the plain run (validation 0.75, test 0.715).
Before training, the current model labelled them (6_check_synthetic.py): 0.541 accuracy, mostly
near-synonym confusions, so the labels look right and the stories sit on the model's weak genres.
Decision rule fixed before running: adopt only if validation accuracy at the best epoch reaches
0.80 (5 points above the plain run's 0.75); the test set is scored once, afterwards.

Outputs (task2/artifacts/qlora/ by default)
-------
    adapters/epoch_N/   the LoRA adapter after each epoch (for evaluation)
    checkpoint-*/       Trainer checkpoints (for --resume)
    train_log.jsonl     loss and learning rate every 5 steps
    run.json            hardware, examples, wall time, peak VRAM per GPU, settings

Usage (Kaggle, 2× T4: one process per GPU)
-----
    torchrun --nproc_per_node 2 task2/src/3_train_qlora.py --limit 32 --stop-after 1 --out task2/artifacts/qlora_trial
    torchrun --nproc_per_node 2 task2/src/3_train_qlora.py --stop-after 2
    torchrun --nproc_per_node 2 task2/src/3_train_qlora.py --stop-after 3 --resume
    torchrun --nproc_per_node 2 task2/src/3_train_qlora.py --augment-windows 768 --epochs 2 --stop-after 2 \
        --out task2/artifacts/qlora_aug768
    torchrun --nproc_per_node 2 task2/src/3_train_qlora.py --synthetic task2/artifacts/synthetic/synthetic_stories.jsonl \
        --stop-after 3 --out task2/artifacts/qlora_synth
    torchrun --nproc_per_node 2 task2/src/3_train_qlora.py --init-adapter task2/artifacts/qlora/adapters/epoch_2 \
        --epoch-offset 2 --epochs 1 --stop-after 1 --lr 9e-5 --warmup 0 --init-scale 1024 \
        --out task2/artifacts/qlora_epoch3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import END_TOKEN, prompt_text, system_prompt  # noqa: E402


def log0(*a) -> None:
    """Print from the first process only (two GPUs would print everything twice)."""
    if int(os.environ.get("RANK", 0)) == 0:
        print(*a, flush=True)


def fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


# ---------------------------------------------------------------------------- #
# data
# ---------------------------------------------------------------------------- #
def build_examples(tok, items: list[tuple[int, str, str]], labels: list[str]) -> list[dict]:
    """items = (story_id, text, genre). Prompt tokens + answer tokens; only the answer is
    scored (see AnswerLossTrainer). The answer is tokenized on its own, exactly as the
    constrained decoder's trie does (2_zero_shot.build_trie)."""
    system = system_prompt(labels)
    end_id = tok.convert_tokens_to_ids(END_TOKEN)
    out = []
    for sid, text, genre in items:
        p = tok(prompt_text(tok, system, text), add_special_tokens=False)["input_ids"]
        a = tok(genre, add_special_tokens=False)["input_ids"] + [end_id]
        out.append({"input_ids": p + a, "n_answer": len(a), "story_id": sid})
    return out


def story_windows(tok, paragraphs: list[str], window: int) -> list[str]:
    """Consecutive windows of whole paragraphs, ~`window` tokens each, for stories of at
    least 1.5 × window tokens (shorter stories get none: one window would be the story).
    Paragraphs are never cut; a last window shorter than window/2 joins the previous one."""
    sizes = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in paragraphs]
    if sum(sizes) < 1.5 * window:
        return []
    wins: list[list[str]] = []
    cur: list[str] = []
    k = 0
    for txt, m in zip(paragraphs, sizes):
        if cur and k + m > window:
            wins.append(cur)
            cur, k = [], 0
        cur.append(txt)
        k += m
    if cur:
        if wins and k < window / 2:
            wins[-1] += cur
        else:
            wins.append(cur)
    return ["\n\n".join(w) for w in wins]


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(batch: list[dict]) -> dict:
    """Batch size is 1 per GPU: whole stories vary from ~400 to ~4.1K tokens, and with
    one story per step there is no padding and the answer is always at the end."""
    assert len(batch) == 1, "use --per-device-batch 1"
    b = batch[0]
    ids = torch.tensor([b["input_ids"]])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "n_answer": torch.tensor([b["n_answer"]])}


# ---------------------------------------------------------------------------- #
# model
# ---------------------------------------------------------------------------- #
def load_4bit(model_id: str, local_rank: int):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16,
                             llm_int8_skip_modules=["lm_head", "visual", "vision"])
    kw = dict(quantization_config=bnb, dtype=torch.float16, device_map={"": local_rank})
    try:  # same class order as the chatbot's loader (src/chatbot/llm.py), so adapter names match at evaluation
        return AutoModelForCausalLM.from_pretrained(model_id, **kw)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(model_id, **kw)


def lora_targets(model) -> list[str]:
    """Full names of every linear layer of the language model. Listed from the loaded
    model rather than hard-coded, because Qwen3.5's Gated DeltaNet layers have their own
    projection names; the vision encoder, lm_head and the multi-token-prediction head
    are left out."""
    import bitsandbytes as bnb
    skip = ("visual", "vision", "lm_head", "mtp")
    names = [n for n, m in model.named_modules()
             if isinstance(m, (bnb.nn.Linear4bit, torch.nn.Linear)) and not any(s in n for s in skip)]
    if not names:
        raise SystemExit("no linear layers found for LoRA")
    return names


# ---------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="task2/artifacts/splits/splits.jsonl")
    ap.add_argument("--labels", default="task2/artifacts/splits/labels.json")
    ap.add_argument("--stories", default="task1/artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--out", default="task2/artifacts/qlora")
    ap.add_argument("--epochs", type=int, default=3, help="epochs the learning-rate schedule is planned for")
    ap.add_argument("--stop-after", type=int, default=2, help="stop after this many epochs (≤ --epochs)")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out")
    ap.add_argument("--init-adapter", default=None,
                    help="start from this trained LoRA adapter instead of a fresh one (fresh optimizer)")
    ap.add_argument("--epoch-offset", type=int, default=0,
                    help="epochs already trained into --init-adapter: names the saved adapters epoch_{offset+N}")
    ap.add_argument("--init-scale", type=float, default=None,
                    help="initial fp16 loss scale (default: torch's 65536)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N training stories (trial run)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=float, default=0.03, help="share of planned steps")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--per-device-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--augment-windows", type=int, default=0,
                    help="add ~N-token paragraph windows of each long training story (0 = off)")
    ap.add_argument("--synthetic", default=None,
                    help="jsonl of generated stories (genre, kind, title, text) added to the training set")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert 1 <= args.stop_after <= args.epochs

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- data
    t_data = time.perf_counter()
    labels = json.load(open(args.labels, encoding="utf-8"))
    stories = {s["id"]: s for s in map(json.loads, open(args.stories, encoding="utf-8")) if s["valid"]}
    rows = [r for r in map(json.loads, open(args.splits, encoding="utf-8")) if r["split"] == "train"]
    if args.limit:
        rows = rows[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    items = [(r["story_id"], stories[r["story_id"]]["clean"], r["genre"]) for r in rows]
    n_windows = 0
    if args.augment_windows:
        for r in rows:
            paras = [p["text"] for p in stories[r["story_id"]]["paragraphs"]]
            for w in story_windows(tok, paras, args.augment_windows):
                items.append((r["story_id"], w, r["genre"]))
                n_windows += 1
        log0(f"augmentation: {len(rows)} full stories + {n_windows} windows of ~{args.augment_windows} tokens")
    n_synth = 0
    if args.synthetic:  # generated stories: ids are negative (-line number), so they can never match a real story
        for ln, line in enumerate(open(args.synthetic, encoding="utf-8"), 1):
            if not line.strip():
                continue
            s = json.loads(line)
            if s["genre"] not in labels:
                raise SystemExit(f"{args.synthetic} line {ln}: genre {s['genre']!r} is not one of the {len(labels)} labels")
            items.append((-ln, s["text"], s["genre"]))
            n_synth += 1
        log0(f"synthetic: {n_synth} generated stories added to {len(rows)} real training stories "
             f"(validation and test stay 100% real)")
    examples = build_examples(tok, items, labels)
    lens = sorted(len(e["input_ids"]) for e in examples)
    steps_per_epoch = math.ceil(len(examples) / (args.per_device_batch * args.grad_accum * world))
    log0(f"{len(examples)} training examples · tokens per example: median {lens[len(lens) // 2]}, max {lens[-1]} · "
         f"{steps_per_epoch} optimizer steps per epoch on {world} GPU(s) · data built in "
         f"{time.perf_counter() - t_data:.0f}s")

    # ---- model
    t_load = time.perf_counter()
    model = load_4bit(args.model, local_rank)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = lora_targets(model)
    if args.init_adapter:  # continue training a saved adapter (its own r / alpha / targets apply)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        log0(f"continuing from adapter {args.init_adapter}")
    else:
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                                 target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    for p in model.parameters():  # LoRA weights in fp32: fp16 updates of small weights underflow
        if p.requires_grad:
            p.data = p.data.float()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    kinds = sorted({t.rsplit(".", 1)[-1] for t in targets})
    log0(f"model loaded in {time.perf_counter() - t_load:.0f}s · LoRA on {len(targets)} layers ({', '.join(kinds)}) · "
         f"trainable {n_train / 1e6:.1f}M of {n_all / 1e6:.0f}M parameters")

    # ---- trainer
    class AnswerLossTrainer(Trainer):
        """Cross-entropy on the answer tokens only, from the last positions' logits only."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.model_accepts_loss_kwargs = False  # one mean loss per story; Trainer divides by accumulation

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            k = int(inputs["n_answer"][0])
            ids = inputs["input_ids"]
            out = model(input_ids=ids, attention_mask=inputs["attention_mask"], logits_to_keep=k + 1)
            logits = out.logits[:, -(k + 1):-1, :].float()  # position t predicts token t + 1
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, -k:].reshape(-1))
            return (loss, out) if return_outputs else loss

    t_start = time.perf_counter()

    class Progress(TrainerCallback):
        """Time left until --stop-after, printed with every log line, and the adapter
        saved under a plain name after each epoch."""

        def on_train_begin(self, a, state, control, **kw):
            self.step0 = state.global_step
            self.t0 = time.perf_counter()
            self.target = steps_per_epoch * args.stop_after

        def on_log(self, a, state, control, logs=None, **kw):
            if not state.is_world_process_zero or not logs or "loss" not in logs:
                return
            done = state.global_step - self.step0
            el = time.perf_counter() - self.t0
            left = el / done * (self.target - state.global_step) if done else float("nan")
            print(f"step {state.global_step}/{self.target}  epoch {state.epoch:.2f}  loss {logs['loss']:.4f}  "
                  f"lr {logs.get('learning_rate', 0):.2e}  elapsed {fmt(el)}  left ~{fmt(left) if done else '?'}",
                  flush=True)
            with open(out / "train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": state.global_step, "epoch": round(state.epoch, 3), **logs}) + "\n")

        def on_epoch_end(self, a, state, control, model=None, **kw):
            ep_run = round(state.epoch)          # epochs of this run
            ep = ep_run + args.epoch_offset      # epochs of training in total (adapter name)
            if state.is_world_process_zero and model is not None:
                model.save_pretrained(out / "adapters" / f"epoch_{ep}")
                print(f"== epoch {ep} done: adapter saved to {out / 'adapters' / f'epoch_{ep}'} "
                      f"({fmt(time.perf_counter() - self.t0)} since start)", flush=True)
            if ep_run >= args.stop_after:
                control.should_training_stop = True
                control.should_save = True  # checkpoint for --resume

    targs = TrainingArguments(
        output_dir=str(out), num_train_epochs=args.epochs, per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=round(args.warmup * steps_per_epoch * args.epochs) if args.warmup == 0
        else max(1, round(args.warmup * steps_per_epoch * args.epochs)), weight_decay=0.0,
        optim="adamw_torch", fp16=True, save_strategy="epoch", seed=args.seed,
        logging_steps=1 if steps_per_epoch * args.stop_after < 20 else 5,  # the trial has only ~2 steps
        data_seed=args.seed, report_to="none", remove_unused_columns=False, dataloader_num_workers=0,
        ddp_find_unused_parameters=False, gradient_checkpointing=False,  # already enabled on the model
        disable_tqdm=True)  # the Progress callback prints one clean line per log instead
    trainer = AnswerLossTrainer(model=model, args=targs, train_dataset=ListDataset(examples), data_collator=collate,
                                callbacks=[Progress()])
    if args.init_scale is not None:
        # the scaler is created with the Trainer and handed to the optimizer in train(), so
        # replacing it here (before train) takes effect
        if getattr(trainer.accelerator, "scaler", None) is None:
            raise SystemExit("--init-scale needs fp16 training (no grad scaler found)")
        trainer.accelerator.scaler = torch.amp.GradScaler("cuda", init_scale=args.init_scale)
        log0(f"fp16 loss scale starts at {args.init_scale:g}")
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    log0(f"training: schedule planned for {args.epochs} epochs, stopping after {args.stop_after}"
         + (" (resuming)" if args.resume else ""))
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    wall = time.perf_counter() - t_start

    # ---- record (each process writes its GPU's peak; process 0 merges)
    peak = torch.cuda.max_memory_allocated(local_rank) / 1e9
    (out / f"peak_rank{local_rank}.json").write_text(json.dumps({"gpu": local_rank, "peak_gb": round(peak, 2)}))
    if world > 1:
        torch.distributed.barrier()
    if int(os.environ.get("RANK", 0)) == 0:
        peaks = [json.loads((out / f"peak_rank{r}.json").read_text())["peak_gb"] for r in range(world)]
        run = {"model": args.model, "quantization": "4-bit NF4, double quant, fp16 compute",
               "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
               "processes": world, "train_stories": len(rows), "train_examples": len(examples),
               "augment_windows": args.augment_windows, "windows_added": n_windows,
               "synthetic_file": args.synthetic, "synthetic_stories_added": n_synth,
               "tokens_per_example": {"median": lens[len(lens) // 2], "max": lens[-1]},
               "lora": {"r": args.rank, "alpha": args.alpha, "dropout": args.dropout, "layers": len(targets),
                        "kinds": kinds, "trainable_params": n_train},
               "optim": {"lr": args.lr, "schedule": "cosine", "warmup_steps": targs.warmup_steps,
                         "effective_batch": args.per_device_batch * args.grad_accum * world,
                         "epochs_planned": args.epochs, "stopped_after": args.stop_after, "resumed": args.resume,
                         "init_adapter": args.init_adapter, "epoch_offset": args.epoch_offset,
                         "init_scale": args.init_scale},
               "steps_per_epoch": steps_per_epoch, "wall_seconds_this_run": round(wall, 1),
               "seconds_per_example_per_epoch": round(wall / (len(examples) * (args.stop_after if not args.resume
                                                                               else 1)), 2),
               "peak_vram_gb_per_gpu": peaks, "seed": args.seed,
               "torch": torch.__version__, "transformers": __import__("transformers").__version__,
               "peft": __import__("peft").__version__}
        name = "run_resume.json" if args.resume else "run.json"
        (out / name).write_text(json.dumps(run, indent=2))
        print(json.dumps(run, indent=2))
        if args.limit:
            per_story = wall / len(examples)
            print(f"\nTRIAL: {per_story:.1f}s per story per epoch (both GPUs together) → "
                  f"one epoch of 699 stories ≈ {fmt(per_story * 699)}, two ≈ {fmt(per_story * 699 * 2)} "
                  f"(excludes ~{fmt(time.perf_counter() - t_load - wall)} loading)")


if __name__ == "__main__":
    main()
