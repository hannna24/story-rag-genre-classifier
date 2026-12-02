#!/usr/bin/env python3
"""Independent checks on a chunk set produced by chunk_stories.py (step 2).

    python src/indexing/verify_chunks.py artifacts/chunks_shift --baseline artifacts/chunks_greedy \
        --stories artifacts/dataset/stories_clean.jsonl

Checks: metadata schema, embed_text = header + text, token limits (with each
model's own tokenizer + special tokens), chunk numbering, exact reconstruction
of every story from its chunks, overlap = whole sentences within budget, no
chunk starting mid-sentence. Exits 1 if any check fails.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("chunks_dir", help="dir with chunks.jsonl (output of chunk_stories.py)")
ap.add_argument("--stories", default="artifacts/dataset/stories_clean.jsonl",
                help="stories_clean.jsonl from prepare_dataset.py (the chunks are rebuilt against it)")
ap.add_argument("--baseline", default=None, help="another chunk dir to compare against (e.g. greedy)")
ap.add_argument("--bert", default="BAAI/bge-small-en-v1.5", help="WordPiece tokenizer: vocab.txt, tokenizer.json or Hub id")
ap.add_argument("--qwen", default="Qwen/Qwen3-Embedding-0.6B", help="Qwen3 tokenizer: tokenizer.json or Hub id")
ap.add_argument("--max-input", type=int, default=512)
ap.add_argument("--hard-max", type=int, default=400)
ap.add_argument("--overlap", type=int, default=48)
args = ap.parse_args()

# reuse the exact tokenizer loader of the pipeline
sys.path.insert(0, str(Path(__file__).resolve().parent))
from story_utils import load_tokenizer  # noqa: E402

nb, nq = load_tokenizer(args.bert), load_tokenizer(args.qwen)

d = Path(args.chunks_dir)
C = [json.loads(l) for l in open(d / "chunks.jsonl", encoding="utf-8")]
S = {s["id"]: s for s in map(json.loads, open(args.stories, encoding="utf-8"))}
failed = False


def ok(cond: bool, msg: str) -> None:
    global failed
    failed |= not cond
    print(("PASS " if cond else "FAIL ") + msg)


ok(len({tuple(c.keys()) for c in C}) == 1, f"one metadata schema for all chunks ({len(C[0])} fields)")
ok(all(c["embed_text"].endswith(c["text"]) for c in C), "embed_text = header + text")
mb = max(nb(c["embed_text"]) + 2 for c in C)   # [CLS] [SEP]
mq = max(nq(c["embed_text"]) + 1 for c in C)   # <|endoftext|>
ok(mb <= args.max_input and mq <= args.max_input,
   f"longest input incl. special tokens: bert {mb}, qwen3 {mq} (limit {args.max_input})")
body = max(max(nb(c["text"]), nq(c["text"])) for c in C)
ok(body <= args.hard_max, f"longest chunk body {body} tokens (hard max {args.hard_max})")

by = collections.defaultdict(list)
for c in C:
    by[c["story_id"]].append(c)
ok(all([x["chunk_index"] for x in cs] == list(range(len(cs))) and all(x["n_chunks"] == len(cs) for x in cs)
       for cs in by.values()), "chunk_index / n_chunks consistent per story")
ok(set(by) == {i for i, s in S.items() if s["valid"]}, f"every valid story is chunked ({len(by)}), invalid ones are not")

ws = lambda t: re.sub(r"\s+", " ", t)
rebuilt, mismatch, ov_tok, ov_bad, ws_only = 0, [], [], 0, 0
for sid, cs in by.items():
    main = [c for c in cs if not c["is_appendix"]]
    blocks = []
    for k, c in enumerate(main):
        parts = c["text"].split("\n\n")
        if k and c["para_start"] == main[k - 1]["para_end"]:  # chunk opens with overlap
            ov = parts[0]
            if not ws(main[k - 1]["text"]).endswith(ws(ov)):
                ov_bad += 1
            ws_only += not main[k - 1]["text"].endswith(ov)
            ov_tok.append(max(nb(ov), nq(ov)))
            ov_bad += not re.match(r"[\"'(\[]?[A-Z0-9]", ov)
            parts = parts[1:]
        blocks += parts
    if "\n\n".join(blocks) == S[sid]["clean"]:
        rebuilt += 1
    else:
        mismatch.append(sid)
ok(not mismatch, f"every story rebuilt exactly from its chunks: {rebuilt}/{len(by)} {mismatch[:5]}")
ok(bool(ov_tok) and max(ov_tok) <= args.overlap and ov_bad == 0,
   f"overlaps: {len(ov_tok)}, max {max(ov_tok) if ov_tok else 0} tokens (budget {args.overlap}), "
   f"copied whole sentences: {ov_bad == 0}")
ok(sum(c["text"][:1].islower() for c in C) == 0, "no chunk starts mid-sentence")
print(f"INFO overlaps where a list line break became a space (whitespace only): {ws_only}")

if args.baseline:
    B = [json.loads(l) for l in open(Path(args.baseline) / "chunks.jsonl", encoding="utf-8")]
    ok(B[0].keys() == C[0].keys(), "same metadata schema as baseline")
    bb = collections.defaultdict(list)
    for c in B:
        bb[c["story_id"]].append(c["text"])
    same = sum(1 for sid in by if [c["text"] for c in by[sid]] == bb[sid])
    bset = {c["text"] for c in B}
    print(f"INFO vs baseline: {len(C)} vs {len(B)} chunks; stories chunked identically {same}/{len(by)}; "
          f"chunks identical {sum(c['text'] in bset for c in C)}/{len(C)}")
sys.exit(1 if failed else 0)
