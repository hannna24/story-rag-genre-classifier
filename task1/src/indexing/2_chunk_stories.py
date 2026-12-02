#!/usr/bin/env python3
"""
chunk_stories.py — Task 1 / indexing step 2: chunk the prepared stories
======================================================================

Reads the output of step 1 (artifacts/dataset/stories_clean.jsonl) and packs each
valid story into token-safe chunks:

* whole paragraphs packed to ~--target tokens, never more than --hard-max;
  a paragraph bigger than the target is split into sentences, never mid-sentence;
* the next chunk starts with the last 1–2 sentences of the previous one (≤ --overlap);
* a chapter heading starts a new chunk (if the current one is ≥ half full) and
  becomes the chunk's `section`; stories ≤ 1.25 × target stay one chunk;
* `embed_text` = "Title / Genre / Section" header + text, checked with every
  candidate model's own tokenizer (incl. special tokens and document prefix):
  the run fails if any chunk would be truncated by a model with ≥ 512 tokens.

Cut points (--boundary):
    shift  (default) cut a full chunk at the biggest topic shift between
           paragraphs, found with a tiny static embedder (--shift-model);
    greedy (original) cut right where the chunk fills up.
    Both modes share every rule above; shift can only make a chunk smaller.
    Passing --shift-model with either mode adds a greedy-vs-shift comparison.

Usage
-----
    python src/indexing/chunk_stories.py --stories artifacts/dataset/stories_clean.jsonl \
        --tokenizer bert=BAAI/bge-small-en-v1.5 --tokenizer qwen3=Qwen/Qwen3-Embedding-0.6B \
        --boundary shift --shift-model minishlab/potion-base-8M --out artifacts/chunks_shift

Outputs (in --out)
------------------
    chunks.jsonl         chunks for the selected config
    chunk_stats.json     all numbers behind the report
    chunking_report.md   size sweep, selected config + verification, cut-point comparison
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find story_utils from any cwd
from story_utils import (APPENDIX_SECTION, MODELS, describe, load_tokenizer, make_header, md_table,
                         split_paragraphs, split_sentences)


# --------------------------------------------------------------------------- #
# Topic-shift detector (shift mode only)                                      #
# --------------------------------------------------------------------------- #
def load_static_embedder(spec: str) -> Callable[[list[str]], np.ndarray]:
    """Model2Vec static embedder used only to *find topic shifts* between
    paragraphs (shift-aware cut points). Default: minishlab/potion-base-8M —
    8M params, a vocab lookup + mean pool, embeds all 18.5k paragraphs in seconds
    on CPU. spec = a directory with model.safetensors + (tokenizer.json | vocab.txt),
    or a Hub id (downloaded with huggingface_hub)."""
    from safetensors.numpy import load_file
    from tokenizers import BertWordPieceTokenizer, Tokenizer

    p = Path(spec)
    if not p.exists():
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(spec, allow_patterns=["model.safetensors", "tokenizer.json", "vocab.txt"]))
    table = next(iter(load_file(str(p / "model.safetensors")).values())).astype(np.float32)
    if (p / "tokenizer.json").exists():
        tok = Tokenizer.from_file(str(p / "tokenizer.json"))
    else:
        tok = BertWordPieceTokenizer(str(p / "vocab.txt"), lowercase=True)
    if tok.get_vocab_size() != table.shape[0]:
        sys.exit(f"shift model: tokenizer vocab {tok.get_vocab_size()} != embedding rows {table.shape[0]}")

    def embed(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), table.shape[1]), np.float32)
        for i, enc in enumerate(tok.encode_batch(texts, add_special_tokens=False)):
            if enc.ids:
                out[i] = table[enc.ids].mean(0)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

    return embed


# --------------------------------------------------------------------------- #
# Chunking                                                                    #
# --------------------------------------------------------------------------- #
@dataclass
class Piece:
    text: str
    para: int            # paragraph index within the story
    section: str | None
    tokens: int



def join_pieces(pieces: list[Piece]) -> str:
    out = ""
    for i, pc in enumerate(pieces):
        if i == 0:
            out = pc.text
        elif pc.para == pieces[i - 1].para:
            out += " " + pc.text
        else:
            out += "\n\n" + pc.text
    return out


def to_pieces(units, count, target: int, hard_max: int) -> list[Piece]:
    """Paragraph -> one piece if it fits the target, else sentences, else word windows."""
    pieces: list[Piece] = []
    for pi, (sec, para) in enumerate(units):
        t = count(para)
        if t <= target:
            pieces.append(Piece(para, pi, sec, t))
            continue
        for sent in split_sentences(para):
            st = count(sent)
            if st <= hard_max:
                pieces.append(Piece(sent, pi, sec, st))
                continue
            words = sent.split()  # pathological run-on sentence: window by words
            buf: list[str] = []
            for w in words:
                if buf and count(" ".join(buf + [w])) > target:
                    pieces.append(Piece(" ".join(buf), pi, sec, count(" ".join(buf))))
                    buf = []
                buf.append(w)
            if buf:
                pieces.append(Piece(" ".join(buf), pi, sec, count(" ".join(buf))))
    return pieces


def _shift_cut(cur: list[Piece], n_overlap: int, nxt: Piece, adj, min_fresh: float) -> int:
    """How many pieces of `cur` to keep in the chunk being closed (shift mode).

    Candidate cut k = between cur[k-1] and cur[k] (k == len(cur): between
    cur[-1] and the piece that did not fit, i.e. the greedy cut). A candidate
    must (a) fall on a paragraph boundary and (b) leave >= min_fresh fresh
    (non-overlap) tokens in the chunk. The candidate with the lowest
    paragraph-to-paragraph similarity wins (a section change counts as -1,
    the strongest shift); ties go to the later cut. No candidate -> greedy cut.
    """
    best_k, best_sim = len(cur), None
    fresh = 0
    for k in range(n_overlap + 1, len(cur) + 1):
        fresh += cur[k - 1].tokens + (1 if k - 1 > n_overlap else 0)
        left, right = cur[k - 1], (cur[k] if k < len(cur) else nxt)
        if right.para == left.para or fresh < min_fresh:
            continue
        sim = -1.0 if right.section != left.section else float(adj[left.para])
        if best_sim is None or sim <= best_sim:
            best_k, best_sim = k, sim
    return best_k


def chunk_story(units, count, target: int, hard_max: int, overlap: int,
                min_tokens: int | None = None, boundary: str = "greedy",
                adj=None, min_frac: float = 0.5) -> list[list[Piece]]:
    """Token-budgeted packing.

    * fills a chunk with whole paragraphs up to `target` tokens;
    * a paragraph bigger than `target` is split into sentences;
    * the next chunk starts with the trailing sentences of the previous one,
      up to `overlap` tokens (sentence overlap, never a cut word);
    * prefers to start a new chunk at a chapter/section boundary;
    * merges a tiny last chunk back into the previous one if it fits.
    `count` must return tokens *without* special tokens.

    Where to cut when a chunk is full:
    * boundary="greedy" (v1): right before the piece that no longer fits;
    * boundary="shift": at the paragraph boundary with the biggest topic shift
      (lowest adj[a] = cos(paragraph a, paragraph a+1)) among cuts that keep
      >= min_frac * target fresh tokens. The pieces after the cut are fed back
      into the next chunk, so the limits and rules above apply unchanged and a
      chunk can only get smaller than in greedy mode, never larger.
    """
    min_tokens = target // 4 if min_tokens is None else min_tokens
    pieces = to_pieces(units, count, target, hard_max)
    # A story only slightly longer than the target (the flash-fiction stories,
    # 125-285 tokens) is one scene: keep it whole instead of a 200 + 80 split.
    if sum(p.tokens for p in pieces) + len(pieces) <= int(target * 1.25):
        return [pieces] if pieces else []
    chunks: list[list[Piece]] = []
    cur: list[Piece] = []
    cur_tok = 0
    n_overlap = 0  # how many leading pieces of `cur` are overlap copies

    def overlap_tail(prev: list[Piece]) -> list[Piece]:
        if overlap <= 0 or not prev:
            return []
        tail: list[Piece] = []
        tok = 0
        last = prev[-1]
        sents = split_sentences(last.text)
        for s in reversed(sents):
            st = count(s)
            if tok + st > overlap:
                break
            tail.insert(0, Piece(s, last.para, last.section, st))
            tok += st
        return tail if len(tail) < len(sents) or len(prev) > 1 else []

    use_shift = boundary == "shift" and adj is not None
    i = 0
    while i < len(pieces):
        pc = pieces[i]
        sep = 1 if cur else 0  # "\n\n" / " " between pieces (BPE counts it)
        has_fresh = len(cur) > n_overlap  # never close a chunk that is only overlap
        section_break = has_fresh and pc.section != cur[-1].section and cur_tok >= target // 2
        if has_fresh and (cur_tok + sep + pc.tokens > target or section_break):
            keep = len(cur)
            if use_shift and not section_break:
                keep = _shift_cut(cur, n_overlap, pc, adj, min_frac * target)
            emitted, carried = cur[:keep], cur[keep:]
            chunks.append(emitted)
            i -= len(carried)  # re-feed the pieces after the cut (0 in greedy mode)
            cur = [] if section_break else overlap_tail(emitted)
            cur_tok = sum(p.tokens for p in cur) + max(len(cur) - 1, 0)
            if cur and cur_tok + 1 + pieces[i].tokens > hard_max:
                cur, cur_tok = [], 0
            n_overlap = len(cur)
            continue
        cur.append(pc)
        cur_tok += sep + pc.tokens
        i += 1
    if cur:
        fresh = cur[n_overlap:]  # drop the overlap copies before merging back
        if chunks and fresh and cur_tok < min_tokens:
            merged = chunks[-1] + fresh
            if sum(p.tokens for p in merged) + len(merged) <= hard_max:
                chunks[-1] = merged
                cur = []
        if cur:
            chunks.append(cur)
    return chunks



# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stories", default="artifacts/dataset/stories_clean.jsonl",
                    help="output of prepare_dataset.py")
    ap.add_argument("--tokenizer", action="append", default=[],
                    help="KEY=PATH_OR_HUB_ID, e.g. bert=BAAI/bge-small-en-v1.5 qwen3=Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--out", default="artifacts/chunks_shift")
    ap.add_argument("--target", type=int, default=256, help="target chunk body size in tokens")
    ap.add_argument("--hard-max", type=int, default=400, help="never exceed this many body tokens")
    ap.add_argument("--overlap", type=int, default=48, help="sentence overlap budget in tokens")
    ap.add_argument("--sweep", default="128:24,192:32,256:48,384:64,512:64",
                    help="target:overlap pairs to simulate for the report")
    ap.add_argument("--boundary", choices=["shift", "greedy"], default="shift",
                    help="where to cut a full chunk: 'shift' = at the biggest topic shift between "
                         "paragraphs (needs --shift-model); 'greedy' = original, right where it fills up")
    ap.add_argument("--shift-model", default=None,
                    help="Model2Vec dir or Hub id for topic-shift detection, e.g. minishlab/potion-base-8M. "
                         "If given, the report also compares greedy vs shift on the selected config.")
    ap.add_argument("--min-frac", type=float, default=0.5,
                    help="shift mode: a chunk keeps at least this fraction of --target fresh tokens")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles/pipes default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.boundary == "shift" and not args.shift_model:
        sys.exit("--boundary shift needs --shift-model (or use --boundary greedy)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- load step-1 output ----------------------------------- #
    all_recs = [json.loads(line) for line in open(args.stories, encoding="utf-8")]
    if not all_recs or "paragraphs" not in all_recs[0]:
        sys.exit(f"{args.stories} has no `paragraphs` field — run prepare_dataset.py first")
    recs = [r for r in all_recs if r["valid"]]
    for r in recs:
        r["units"] = [(p["section"], p["text"]) for p in r["paragraphs"]]
    report: list[str] = ["# Chunking report\n",
                         f"Input: `{args.stories}` ({len(recs)} valid of {len(all_recs)} stories)\n"]
    stats: dict = {"input": args.stories}

    tokenizers = dict(spec.split("=", 1) for spec in args.tokenizer)
    if not tokenizers:
        sys.exit("pass at least one --tokenizer KEY=PATH (bert=..., qwen3=...)")
    counters = {k: load_tokenizer(v) for k, v in tokenizers.items()}
    models = [m for m in MODELS if m.tokenizer in counters]

    # ---------------- 1. chunking sweep ------------------------------------ #
    def count_max(text: str) -> int:  # size chunks by the *larger* count of all tokenizers
        return max(c(text) for c in counters.values())

    def boundary_metrics(story_pieces) -> dict:
        """Where do the cuts fall relative to topic shifts? (needs r['adj'])"""
        sharp = aligned = n_cuts = n_trans = mid_para = 0
        weakest, cut_sims = [], []
        for r, chs in story_pieces:
            adj = r.get("adj")
            if adj is None or not len(adj):
                continue
            cuts = set()
            for a, b in zip(chs, chs[1:]):
                L, a_text = a[-1].para, join_pieces(a)
                if any(p.para == L and p.text not in a_text for p in b):
                    mid_para += 1  # paragraph continues in the next chunk
                else:
                    cuts.add(L)
            for k, ch in enumerate(chs):
                start = ch[0].para + (1 if k and chs[k - 1][-1].para == ch[0].para else 0)
                inner = [float(adj[x]) for x in range(start, ch[-1].para)]
                if inner:
                    weakest.append(min(inner))
            cut_sims += [float(adj[x]) for x in cuts]
            if len(adj) >= 6:  # stories with >= 7 paragraphs
                thr = np.percentile(adj, 15)
                s = {x for x in range(len(adj)) if adj[x] <= thr}
                sharp, aligned = sharp + len(s), aligned + len(s & cuts)
                n_cuts, n_trans = n_cuts + len(cuts & set(range(len(adj)))), n_trans + len(adj)
        if not sharp:
            return {}
        return {"sharp_shifts": sharp, "sharp_shifts_on_boundary": aligned,
                "pct_sharp_on_boundary": round(100 * aligned / sharp, 1),
                "pct_expected_by_chance": round(100 * n_cuts / n_trans, 1),
                "mean_weakest_link_inside_chunk": round(float(np.mean(weakest)), 3),
                "mean_similarity_at_cuts": round(float(np.mean(cut_sims)), 3),
                "mid_paragraph_cuts": mid_para}

    def integrity_metrics(story_pieces) -> dict:
        """Sentence integrity + overlap rule, measured on the produced chunks."""
        end_bad, start_bad, with_ov, without_ov = [], [], 0, 0
        for r, chs in story_pieces:
            for k, ch in enumerate(chs):
                body = join_pieces(ch)
                last = k == len(chs) - 1
                if not re.search(r"[.!?…\"')\]]$", body) and not (last and "ending_truncated" in r["flags"]):
                    end_bad.append(f"{r['id']}_{k:02d}")
                if body[:1].islower():
                    start_bad.append(f"{r['id']}_{k:02d}")
                if k:
                    # overlap = the chunk opens with sentence(s) copied from the end of the previous one
                    ov = []
                    for p in ch:
                        if p.para == chs[k - 1][-1].para and p.text in chs[k - 1][-1].text:
                            ov.append(p.text)
                        else:
                            break
                    if ov and join_pieces(chs[k - 1]).endswith(" ".join(ov)):
                        with_ov += 1
                    else:
                        without_ov += 1
        return {"chunks_ending_mid_sentence": end_bad, "chunks_starting_mid_sentence": start_bad,
                "boundaries_with_sentence_overlap": with_ov, "boundaries_without_overlap": without_ov}

    def run_config(target: int, overlap: int, hard_max: int, boundary: str):
        rows, total, per_story, body_tok, worst = [], 0, [], [], {m.name: 0 for m in models}
        overflow = {m.name: 0 for m in models}
        story_pieces = []
        for r in recs:
            units = list(r["units"])
            story_chunks = chunk_story(units, count_max, target, hard_max, overlap,
                                       boundary=boundary, adj=r.get("adj"), min_frac=args.min_frac)
            story_pieces.append((r, list(story_chunks)))
            if r["appendix"]:
                app_units = [(APPENDIX_SECTION, p)
                             for p in split_paragraphs(r["appendix"])]
                story_chunks += chunk_story(app_units, count_max, target, hard_max, 0)
            per_story.append(len(story_chunks))
            for ci, ch in enumerate(story_chunks):
                body = join_pieces(ch)
                header = make_header(r["title"], r["genre"], [p.section for p in ch])
                body_tok.append(count_max(body))
                for m in models:
                    n = m.special_tokens + counters[m.tokenizer](m.doc_prefix + header + body)
                    worst[m.name] = max(worst[m.name], n)
                    overflow[m.name] += n > m.max_tokens
                rows.append({"chunk_id": f"{r['id']}_{ci:02d}", "story_id": r["id"], "row": r["row"],
                             "title": r["title"], "genre": r["genre"], "chunk_index": ci,
                             "n_chunks": len(story_chunks),
                             "section": next((p.section for p in ch if p.section), None),
                             "is_appendix": ch[0].section == APPENDIX_SECTION,
                             "para_start": ch[0].para, "para_end": ch[-1].para,
                             "text": body, "embed_text": header + body,
                             **{f"tokens_{k}": c(header + body) for k, c in counters.items()}})
            total += len(story_chunks)
        return rows, {"boundary": boundary, "target": target, "overlap": overlap, "hard_max": hard_max,
                      "total_chunks": total, "chunks_per_story": describe(per_story),
                      "body_tokens": describe(body_tok), "max_input_tokens": worst, "overflowing_chunks": overflow,
                      "boundary_metrics": boundary_metrics(story_pieces),
                      "integrity": integrity_metrics(story_pieces)}

    # paragraph-to-paragraph similarity for topic-shift detection
    embedder = load_static_embedder(args.shift_model) if args.shift_model else None
    if embedder:
        for r in recs:
            texts = [p for _, p in r["units"]]
            V = embedder(texts) if texts else np.zeros((0, 1), np.float32)
            r["adj"] = (V[:-1] * V[1:]).sum(1) if len(texts) > 1 else np.zeros(0, np.float32)
    stats["boundary_mode"] = {"boundary": args.boundary, "shift_model": args.shift_model, "min_frac": args.min_frac}

    sweep = []
    for pair in args.sweep.split(","):
        t, o = (int(x) for x in pair.split(":"))
        _, s = run_config(t, o, max(args.hard_max, int(t * 1.5)), args.boundary)
        sweep.append(s)
    stats["chunk_sweep"] = sweep
    report.append(f"\n## 1. Chunking sweep (boundary={args.boundary}; paragraph-aware, sentence overlap, "
                  "header on every chunk)\n")
    sw_rows = []
    for s in sweep:
        row = {"target": s["target"], "overlap": s["overlap"], "chunks": s["total_chunks"],
               "chunks/story (med/max)": f"{s['chunks_per_story']['median']}/{s['chunks_per_story']['max']}",
               "body tok (med/p95/max)": f"{s['body_tokens']['median']}/{s['body_tokens']['p95']}/{s['body_tokens']['max']}"}
        for m in models:
            row[f"{m.name} ({m.max_tokens})"] = (f"max {s['max_input_tokens'][m.name]}"
                                                 + (f", {s['overflowing_chunks'][m.name]} over" if s['overflowing_chunks'][m.name] else ", ok"))
        sw_rows.append(row)
    report.append(md_table(sw_rows, list(sw_rows[0].keys())))

    # ---------------- 2. selected config + verification -------------------- #
    chunks, sel = run_config(args.target, args.overlap, args.hard_max, args.boundary)
    stats["selected"] = sel
    must_fit = [m for m in models if m.max_tokens >= 512]
    failures = {m.name: sel["overflowing_chunks"][m.name] for m in must_fit if sel["overflowing_chunks"][m.name]}
    # coverage check: every paragraph of every story is in at least one chunk
    covered = {(c["story_id"], p) for c in chunks if not c["is_appendix"]
               for p in range(c["para_start"], c["para_end"] + 1)}
    missing = sum(1 for r in recs for p in range(len(r["units"])) if (r["id"], p) not in covered)
    stats["selected"]["uncovered_paragraphs"] = missing
    report.append(f"\n## 2. Selected configuration: boundary={args.boundary}, target={args.target}, "
                  f"overlap={args.overlap}, hard_max={args.hard_max}"
                  + (f", min_frac={args.min_frac}" if args.boundary == "shift" else "") + "\n")
    report.append(f"- chunks: **{sel['total_chunks']}** (median {sel['chunks_per_story']['median']} per story, "
                  f"max {sel['chunks_per_story']['max']})")
    report.append(f"- body tokens: median {sel['body_tokens']['median']}, p95 {sel['body_tokens']['p95']}, "
                  f"max {sel['body_tokens']['max']}")
    for m in models:
        report.append(f"- {m.name}: longest input {sel['max_input_tokens'][m.name]} / {m.max_tokens} tokens"
                      f" → {'OK' if not sel['overflowing_chunks'][m.name] else str(sel['overflowing_chunks'][m.name]) + ' chunks would be TRUNCATED'}")
    report.append(f"- paragraphs not covered by any chunk: {missing}")
    integ = sel["integrity"]
    report.append(f"- chunks starting mid-sentence: {len(integ['chunks_starting_mid_sentence'])}; "
                  f"ending mid-sentence (excl. stories whose text is cut off): "
                  f"{len(integ['chunks_ending_mid_sentence'])} {integ['chunks_ending_mid_sentence'][:5]}")
    report.append(f"- boundaries with 1–2 sentence overlap: {integ['boundaries_with_sentence_overlap']}; "
                  f"without (chapter break, or last sentence > overlap budget): {integ['boundaries_without_overlap']}")
    report.append(f"\nVerification: {'PASSED' if not failures and not missing else 'FAILED ' + json.dumps(failures)} "
                  "(every chunk re-tokenised with each ≥512-token model's tokenizer, incl. prefix + header + special tokens).\n")

    # ---------------- 3. greedy vs shift on the selected config ------------- #
    if embedder:
        other = "greedy" if args.boundary == "shift" else "shift"
        _, alt = run_config(args.target, args.overlap, args.hard_max, other)
        stats["comparison"] = {args.boundary: sel, other: alt}
        report.append(f"\n## 3. Cut-point comparison on the selected config (topic shifts measured with "
                      f"`{args.shift_model}`)\n")
        cmp_rows = []
        for name, s in ((args.boundary, sel), (other, alt)):
            bm, it = s["boundary_metrics"], s["integrity"]
            cmp_rows.append({
                "boundary": name + (" (selected)" if name == args.boundary else ""),
                "chunks": s["total_chunks"],
                "per story med/max": f"{s['chunks_per_story']['median']}/{s['chunks_per_story']['max']}",
                "body tok p5/med/p95/max": f"{s['body_tokens']['p5']}/{s['body_tokens']['median']}/"
                                           f"{s['body_tokens']['p95']}/{s['body_tokens']['max']}",
                "longest input (bert/qwen3)": "/".join(str(s["max_input_tokens"][m.name]) for m in models
                                                       if m.name in ("bge-small-en-v1.5", "Qwen3-Embedding-0.6B")),
                "sharp shifts on a boundary": f"{bm.get('pct_sharp_on_boundary')}% (chance {bm.get('pct_expected_by_chance')}%)",
                "weakest link inside chunk": bm.get("mean_weakest_link_inside_chunk"),
                "similarity at cuts": bm.get("mean_similarity_at_cuts"),
                "mid-paragraph cuts": bm.get("mid_paragraph_cuts"),
                "overlap / no-overlap boundaries": f"{it['boundaries_with_sentence_overlap']}/{it['boundaries_without_overlap']}",
            })
        report.append(md_table(cmp_rows, list(cmp_rows[0].keys())))
        report.append("\nSharp shift = the 15% lowest paragraph-to-paragraph similarities within each story "
                      "(stories with ≥7 paragraphs). Higher 'weakest link' = less mixed context inside a chunk.\n")

    # ---------------- write ------------------------------------------------ #
    with open(out / "chunks.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "chunk_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8", newline="\n")
    (out / "chunking_report.md").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(report))
    if failures or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
