#!/usr/bin/env python3
"""
prepare_dataset.py — Task 1 / indexing step 1: load, validate and clean the dataset
==================================================================================

1. Validation : schema, nulls, empty strings, duplicate ids / titles / stories,
                near-duplicates (word 5-gram Jaccard), genre balance and the
                100-slot genre cycle, encoding problems, generation artefacts.
2. Cleaning   : drops the prompt-only record (valid=false), strips stray chat
                tokens, "The End" markers and indentation, folds typographic
                quotes, moves sets of alternative twist endings to an appendix,
                turns headings into section labels, keeps list items / letters
                with their intro line, flags endings that are cut off.
3. Lengths    : characters, words, paragraphs, and (with --tokenizer) tokens per
                story / paragraph / sentence, per generation batch, and whether a
                whole story would fit each candidate embedding model.

Usage
-----
    python src/indexing/prepare_dataset.py --csv data/1k_stories_100_genre.csv \
        --tokenizer bert=BAAI/bge-small-en-v1.5 --tokenizer qwen3=Qwen/Qwen3-Embedding-0.6B \
        --out artifacts/dataset
Without --csv the dataset is read from the Hugging Face Hub; --tokenizer is optional.

Outputs (in --out)
------------------
    stories_clean.jsonl   one record per story — raw + clean text, `paragraphs`
                          (section label + text, the unit chunk_stories.py packs),
                          valid flag, problem flags, token counts. Input of every later step.
    dataset_stats.json    all numbers behind the report
    dataset_report.md     human-readable report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find story_utils from any cwd
from story_utils import (ALT_TWIST_RE, CHAT_TOKEN_RE, END_MARKER_RE, HF_CSV, META_RE, MODELS, MOJIBAKE_RE,
                         PROMPT_LEAK_RE, TRAILING_END_RE, clean_heading, describe, is_heading, load_tokenizer,
                         make_header, md_table, normalise_text, split_inline_heading, split_paragraphs,
                         split_sentences)


# --------------------------------------------------------------------------- #
# Cleaning                                                                    #
# --------------------------------------------------------------------------- #
def clean_story(raw: str, title: str) -> dict:
    """Return clean text, section structure, appendix and flags for one story."""
    flags: list[str] = []
    valid = True
    if PROMPT_LEAK_RE.search(raw):
        # the record contains the generation prompt instead of (or inside) a story
        flags.append("prompt_leak_INVALID")
        valid = False
    s = normalise_text(raw)
    if CHAT_TOKEN_RE.search(s):
        flags.append("chat_template_tokens")
        s = CHAT_TOKEN_RE.sub("", s)
    if MOJIBAKE_RE.search(s):
        flags.append("mojibake")
    if re.search(r"\n {2,}\S", s):
        flags.append("indented_paragraphs")
    if re.search(r"\"[^\"]{3,300}[,.!?]\"", s):
        flags.append("has_dialogue")
    paras = split_paragraphs(s)

    # Title repeated as the first line?
    if paras and paras[0].strip(' "*#').lower().rstrip(".:") == title.strip().lower():
        paras = paras[1:]
        flags.append("title_repeated_in_text")
    if paras and re.match(r"^\s*title\s*:", paras[0], re.I):
        paras = paras[1:]
        flags.append("title_label_line")

    # "The End" markers are dropped. Text after them is KEPT: in this dataset it
    # is an epilogue / frame-story close / the story's single twist.
    kept, end_pos = [], None
    for p in paras:
        if END_MARKER_RE.match(p):
            end_pos = len(kept) if end_pos is None else end_pos
            continue
        kept.append(p)
    if end_pos is not None:
        flags.append("end_marker")
    paras = kept

    # A *set* of >=2 labelled alternative twists is moved to the appendix.
    alt = [i for i, p in enumerate(paras) if ALT_TWIST_RE.match(p)]
    appendix_paras: list[str] = []
    if len(alt) >= 2:
        appendix_paras, paras = paras[alt[0]:], paras[:alt[0]]
        flags.append("alternative_twists_appendix")
    if end_pos is not None and len(paras) > end_pos:
        flags.append("text_after_end_marker")
    # "... happily ever after. The end." inline at the end of the last paragraph
    if paras and TRAILING_END_RE.search(paras[-1]) and len(paras[-1].split()) > 3:
        paras[-1] = TRAILING_END_RE.sub("", paras[-1]).rstrip()
        flags.append("end_marker_inline")

    # Headings -> section labels
    sections: list[tuple[str | None, str]] = []  # (section, paragraph)
    current = None
    n_head = 0
    for p in paras:
        if is_heading(p):
            current = clean_heading(p)
            n_head += 1
            continue
        head, p = split_inline_heading(p)
        if head:
            current = head
            n_head += 1
        if p:
            sections.append((current, p))
    if n_head:
        flags.append("has_headings")

    # A paragraph that introduces the next one ("The team consisted of five
    # members:" / a letter's "Dear John,") is glued to it, so no chunk ends on
    # a dangling colon and a list or letter is never separated from its intro.
    merged: list[tuple[str | None, str]] = []
    for sec, p in sections:
        if merged and merged[-1][0] == sec and re.search(r"[:,]$", merged[-1][1]):
            merged[-1] = (sec, merged[-1][1] + "\n" + p)
        else:
            merged.append((sec, p))
    sections = merged

    body = [p for _, p in sections]
    if any(META_RE.search(p) for p in body):
        flags.append("meta_commentary")
    if body and not re.search(r"[.!?…\"')\]]$", body[-1]):
        flags.append("ending_truncated")

    clean = "\n\n".join(body)
    appendix = "\n\n".join(appendix_paras)
    return {"clean": clean, "units": sections, "appendix": appendix, "valid": valid,
            "n_headings": n_head, "flags": flags,
            "meta_sentences": [m.group(0) for p in body for m in [META_RE.search(p)] if m]}


# --------------------------------------------------------------------------- #
# Near-duplicate detection                                                    #
# --------------------------------------------------------------------------- #
def near_duplicates(texts: list[str], n: int = 5, threshold: float = 0.5):
    from scipy import sparse

    rows, cols = [], []
    for i, t in enumerate(texts):
        w = re.findall(r"\w+", t.lower())
        sh = {int(hashlib.md5(" ".join(w[k:k + n]).encode()).hexdigest()[:12], 16) % (1 << 24)
              for k in range(max(len(w) - n + 1, 1))}
        rows.extend([i] * len(sh))
        cols.extend(sh)
    X = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(texts), 1 << 24))
    X.data[:] = 1
    inter = (X @ X.T).toarray()
    size = np.asarray(X.sum(1)).ravel()
    jac = inter / (size[:, None] + size[None, :] - inter + 1e-9)
    np.fill_diagonal(jac, 0)
    iu = np.triu_indices(len(texts), 1)
    order = np.argsort(-jac[iu])[:10]
    top = [(int(iu[0][k]), int(iu[1][k]), float(jac[iu][k])) for k in order]
    dups = [(i, j, s) for i, j, s in top if s >= threshold]
    return dups, top



# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None, help="local CSV (default: read from the HF Hub)")
    ap.add_argument("--tokenizer", action="append", default=[],
                    help="optional KEY=PATH_OR_HUB_ID (e.g. bert=BAAI/bge-small-en-v1.5) to report lengths in "
                         "tokens and whole-story fit per embedding model")
    ap.add_argument("--out", default="artifacts/dataset")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles/pipes default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- load ------------------------------------------------- #
    df = pd.read_csv(args.csv or HF_CSV)
    report: list[str] = ["# Dataset validation report\n", f"Source: `{args.csv or HF_CSV}`\n"]
    stats: dict = {}
    tokenizers = dict(spec.split("=", 1) for spec in args.tokenizer)
    counters = {k: load_tokenizer(v) for k, v in tokenizers.items()}
    models = [m for m in MODELS if m.tokenizer in counters]

    # ---------------- 1. schema & integrity -------------------------------- #
    df = df.rename(columns=str.strip)
    expected = ["id", "title", "story", "genre"]
    missing_cols = [c for c in expected if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in expected]
    if missing_cols:
        sys.exit(f"missing columns: {missing_cols}")
    nulls = df[expected].isna().sum().to_dict()
    empties = {c: int((df[c].astype(str).str.strip() == "").sum()) for c in ["title", "story", "genre"]}
    ids_numeric = pd.to_numeric(df["id"], errors="coerce")
    dup_ids = int(df["id"].duplicated().sum())
    dup_titles = df[df["title"].str.strip().str.lower().duplicated(keep=False)][["id", "title", "genre"]]
    dup_stories = int(df["story"].str.strip().duplicated().sum())
    g_raw = df["genre"].value_counts()
    g_norm = df["genre"].str.strip().str.lower().value_counts()
    genre_variants = {k: sorted(df.loc[df["genre"].str.strip().str.lower() == k, "genre"].unique())
                      for k in g_norm.index
                      if len(df.loc[df["genre"].str.strip().str.lower() == k, "genre"].unique()) > 1}
    stats["integrity"] = {
        "rows": len(df), "columns": list(df.columns), "missing_cols": missing_cols,
        "extra_cols": extra_cols, "nulls": {k: int(v) for k, v in nulls.items()}, "empty_strings": empties,
        "id_non_numeric": int(ids_numeric.isna().sum()), "id_min": int(ids_numeric.min()),
        "id_max": int(ids_numeric.max()), "duplicate_ids": dup_ids,
        "duplicate_titles": dup_titles.to_dict("records"), "duplicate_story_texts": dup_stories,
        "n_genres": int(g_raw.size), "n_genres_normalised": int(g_norm.size),
        "stories_per_genre": {"min": int(g_raw.min()), "max": int(g_raw.max())},
        "genre_case_variants": genre_variants,
        "title_whitespace_issues": int((df["title"] != df["title"].str.strip()).sum()),
        "genre_whitespace_issues": int((df["genre"] != df["genre"].str.strip()).sum()),
    }
    report.append("## 1. Schema & integrity\n")
    report.append(md_table([{"check": k, "result": json.dumps(v) if not isinstance(v, (int, str)) else v}
                            for k, v in stats["integrity"].items() if k != "duplicate_titles"],
                           ["check", "result"]))
    if len(dup_titles):
        report.append("\nDuplicate titles (case-insensitive) — title lookups must disambiguate:\n\n"
                      + md_table(dup_titles.to_dict("records"), ["id", "title", "genre"]))
    report.append(f"\nID range is {stats['integrity']['id_min']}–{stats['integrity']['id_max']}: ids are "
                  "random 4–6 digit numbers, not row numbers, so a query like 'story with ID 523' must be "
                  "answered with a 'no such id' message (or explicitly interpreted as row 523).\n")

    # ---------------- 2. cleaning ------------------------------------------ #
    # genre list structure: the generator cycled over a 100-slot genre list
    cyclic = all(df["genre"].iat[i] == df["genre"].iat[i % 100] for i in range(len(df))) if len(df) >= 100 else False
    if cyclic:
        slots = df["genre"].iloc[:100]
        dup_slots = {g: [i for i, x in enumerate(slots) if x == g] for g in slots[slots.duplicated()].unique()}
        stats["integrity"]["genre_slots_duplicated"] = dup_slots
        report.append(f"Rows follow a 100-slot genre cycle (genre(row) == genre(row % 100) for all rows). "
                      f"Slots sharing one label: {dup_slots} → **{g_raw.size} distinct classes**, not 100.\n")

    all_recs = []
    for idx, r in df.iterrows():
        title = str(r["title"]).strip()
        tflags = ["chat_tokens_in_title"] if CHAT_TOKEN_RE.search(title) else []
        title = CHAT_TOKEN_RE.sub("", title).strip()
        c = clean_story(str(r["story"]), title)
        c["flags"] += tflags
        all_recs.append({"row": int(idx), "id": int(r["id"]), "title": title,
                         "genre": str(r["genre"]).strip(), "batch": int(idx) // 100,
                         "story_raw": str(r["story"]), **c})
    recs = [r for r in all_recs if r["valid"]]  # everything below uses valid stories only
    flag_counts = Counter(f for rec in all_recs for f in rec["flags"])
    stats["flags"] = dict(flag_counts)
    stats["flag_ids"] = {f: [r["id"] for r in all_recs if f in r["flags"]] for f in flag_counts
                         if f not in ("indented_paragraphs", "has_dialogue", "has_headings", "end_marker")}
    report.append("\n## 2. Text quality & generation artefacts\n")
    report.append(md_table([{"flag": k, "stories": v,
                             "ids (≤12)": ", ".join(map(str, stats["flag_ids"].get(k, [])[:12]))}
                            for k, v in flag_counts.most_common()], ["flag", "stories", "ids (≤12)"]))
    invalid = [r for r in all_recs if not r["valid"]]
    if invalid:
        report.append("\n**Invalid records (excluded from the index, kept in metadata):**\n")
        for r in invalid:
            report.append(f"- id {r['id']} *{r['title']}* ({r['genre']}): `{r['story_raw'][:220]!r}…`")
    for r in [r for r in all_recs if r["appendix"]]:
        report.append(f"\nAlternative-twist appendix, id {r['id']} *{r['title']}*: `{r['appendix'][:150]!r}…`")
    after = [r for r in recs if "text_after_end_marker" in r["flags"]]
    if after:
        report.append("\nText after a 'The End' marker — kept as part of the story (epilogue/twist):\n")
        for r in after:
            report.append(f"- id {r['id']}: `{r['clean'][-140:]!r}`")
    metas = Counter(s.lower() for r in recs for s in r["meta_sentences"])
    if metas:
        report.append("\nMeta-commentary phrases found inside the narrative (flagged, not removed):\n")
        for k, v in metas.most_common(10):
            report.append(f"- `{k}` × {v}")
    trunc = [r for r in recs if "ending_truncated" in r["flags"]]
    if trunc:
        report.append(f"\nEndings cut off mid-sentence ({len(trunc)} stories; keep, but tell the LLM the text ends abruptly):\n")
        for r in trunc:
            report.append(f"- id {r['id']}: `…{r['clean'][-90:]!r}`")

    dups, top = near_duplicates([r["clean"] for r in recs])
    stats["near_duplicates"] = {"pairs_jaccard_ge_0.5": [(recs[i]["id"], recs[j]["id"], round(s, 3)) for i, j, s in dups],
                                "top10": [(recs[i]["id"], recs[j]["id"], round(s, 3)) for i, j, s in top]}
    report.append(f"\nNear-duplicate stories (word 5-gram Jaccard ≥ 0.5): **{len(dups)}** pairs. "
                  f"Highest pair similarity: {top[0][2]:.3f}.\n")

    # ---------------- 3. lengths in tokens ---------------------------------- #
    report.append("\n## 3. Lengths\n")
    chars = [len(r["clean"]) for r in recs]
    words = [len(r["clean"].split()) for r in recs]
    paras = [len(r["units"]) for r in recs]
    stats["story_chars"] = describe(chars)
    stats["story_words"] = describe(words)
    stats["paragraphs_per_story"] = describe(paras)
    len_rows = [{"measure": "characters", **describe(chars)}, {"measure": "words", **describe(words)},
                {"measure": "paragraphs", **describe(paras)}]
    all_paras = [p for r in recs for _, p in r["units"]]
    all_sents = [s for p in all_paras for s in split_sentences(p)]
    for key, cnt in counters.items():
        story_tok = cnt.batch([r["clean"] for r in recs])
        for r, t in zip(recs, story_tok):
            r[f"tokens_{key}"] = t
        p_tok = cnt.batch(all_paras)
        s_tok = cnt.batch(all_sents)
        stats[f"story_tokens_{key}"] = describe(story_tok)
        stats[f"paragraph_tokens_{key}"] = describe(p_tok)
        stats[f"sentence_tokens_{key}"] = describe(s_tok)
        stats[f"chars_per_token_{key}"] = round(sum(chars) / sum(story_tok), 2)
        len_rows += [{"measure": f"story tokens ({key})", **describe(story_tok)},
                     {"measure": f"paragraph tokens ({key})", **describe(p_tok)},
                     {"measure": f"sentence tokens ({key})", **describe(s_tok)}]
    report.append(md_table(len_rows, ["measure", "n", "mean", "min", "p5", "p25", "median", "p75", "p95", "p99", "max"]))
    if counters:
        report.append("\nChars per token: " + ", ".join(f"{k} {stats[f'chars_per_token_{k}']}" for k in counters))

        # per generation batch (100 rows = one pass over the genre list)
        k0 = next(iter(counters))
        b_rows = []
        for b in sorted({r["batch"] for r in recs}):
            rs = [r for r in recs if r["batch"] == b]
            t = [r[f"tokens_{k0}"] for r in rs]
            b_rows.append({"rows": f"{b * 100}-{b * 100 + 99}", "stories": len(rs), "median tok": int(np.median(t)),
                           "min": min(t), "max": max(t), "median paras": int(np.median([len(r["units"]) for r in rs])),
                           "with headings": sum("has_headings" in r["flags"] for r in rs),
                           "with dialogue": sum("has_dialogue" in r["flags"] for r in rs)})
        stats["batches"] = b_rows
        report.append(f"\n\n### By generation batch ({k0} tokens)\n")
        report.append(md_table(b_rows, list(b_rows[0].keys())))

        # whole-story fit per model (title/genre header + prefix + specials)
        fit_rows = []
        for m in models:
            cnt = counters[m.tokenizer]
            need = [m.special_tokens + cnt(m.doc_prefix + make_header(r["title"], r["genre"], []) + r["clean"]) for r in recs]
            over = sum(n > m.max_tokens for n in need)
            lost = [max(n - m.max_tokens, 0) / n for n in need]
            fit_rows.append({"model": m.name, "max_seq_len": m.max_tokens, "stories_truncated": over,
                             "pct_truncated": f"{100 * over / len(recs):.1f}%",
                             "mean_text_lost_if_whole_story": f"{100 * np.mean(lost):.1f}%"})
        stats["whole_story_fit"] = fit_rows
        report.append("\n\n### Embedding a whole story as one vector — would it be truncated?\n")
        report.append(md_table(fit_rows, list(fit_rows[0].keys())))

    # ---------------- write ------------------------------------------------ #
    with open(out / "stories_clean.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in all_recs:
            rr = {k: v for k, v in r.items() if k != "units"}
            rr["sections"] = list(dict.fromkeys(s for s, _ in r["units"] if s))  # story order
            rr["paragraphs"] = [{"section": s, "text": p} for s, p in r["units"]]
            f.write(json.dumps(rr, ensure_ascii=False) + "\n")
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8", newline="\n")
    (out / "dataset_report.md").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(report))
    print(f"\nwrote {out / 'stories_clean.jsonl'}: {len(all_recs)} stories, {len(recs)} valid")


if __name__ == "__main__":
    main()
