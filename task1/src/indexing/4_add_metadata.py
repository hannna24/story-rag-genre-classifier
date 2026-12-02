#!/usr/bin/env python3
"""
4_add_metadata.py — Task 1 / indexing step 4: enrich every chunk with metadata
==============================================================================

Reads a chunk set from step 2 (2_chunk_stories.py) and the prepared stories from
step 1 (1_prepare_dataset.py), and writes the same chunks with extra fields that
retrieval and answering use. All existing chunk fields are kept unchanged — in
particular `embed_text` (what gets embedded) is NOT modified; the new fields are
metadata for filtering, keyword matching and context assembly. Nothing here needs
a GPU or a model.

Fields added to every chunk
---------------------------
Navigation (small-to-big context, "what happens next")
    prev_chunk_id, next_chunk_id   neighbours in the same story (main text and the
                                   alternative-endings appendix are linked separately)
    position                       whole | beginning | middle | end | appendix
    relative_position              0.0–1.0 through the main text (null for appendix)
    n_story_chunks                 main-text chunks in the story (n_chunks also counts appendix)
    overlap_chars                  leading characters repeated from the previous chunk,
                                   so context assembly can strip the duplicate
Story-level (copied from step 1 so a chunk is self-describing — vector-store
filters only see fields stored on the chunk record itself)
    story_type                     full_story | flash_fiction (rows 900–999 were generated as flash fiction)
    story_n_paragraphs, story_tokens_qwen3
    story_ending_truncated         the story's source text stops mid-sentence
    story_has_alternative_endings  the story has an appendix of alternative twists
Content
    n_words, n_sentences
    has_dialogue                   quoted speech in the chunk
    ends_mid_sentence              this chunk's text stops mid-sentence (cut-off source text)
    entities                       named characters / places / organisations in the chunk
    first_mentions                 entities that appear for the first time in the story here

How entities are found (no model, deterministic)
------------------------------------------------
A capitalised word is a name in a story if it appears capitalised in mid-sentence at
least once and never in lower case anywhere in that story ("Thorn", "Eldoria"; not
"Hope" if "hope" also occurs). Adjacent name words, titles ("Dr.", "Captain") and
connectors ("of", "the") join into one span ("Captain Reynolds", "Kingdom of
Eldoria", "New York"). Per chunk, a shorter form ("Hart") is listed only where it
appears outside a longer one ("Dr. Hart"). The story cards (a later step) will add
LLM-written character lists with roles; this pass is the cheap, reproducible baseline.
Known trade-off: names that are also common words ("Hope", "Harmony") are missed
when the lower-case word also occurs in the story — precision over recall.

Usage
-----
    python src/indexing/4_add_metadata.py --chunks-dir artifacts/chunks_shift \\
        --stories artifacts/dataset/stories_clean.jsonl
    python src/indexing/4_add_metadata.py --chunks-dir artifacts/chunks_greedy \\
        --stories artifacts/dataset/stories_clean.jsonl

Outputs (in --out, default = <chunks-dir>_meta, e.g. artifacts/chunks_shift_meta)
--------------------------------------------------------------------------------
A separate directory, so the step-2 chunk sets (incl. the greedy baseline) are never
written to.
    chunks_meta.jsonl        every chunk: original fields + the fields above (input of indexing)
    story_entities.jsonl     per story: entities with mention counts, first paragraph and chunk ids
    metadata_stats.json      numbers behind the report
    metadata_report.md       human-readable report
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find story_utils from any cwd
from story_utils import describe, md_table, split_paragraphs, split_sentences  # noqa: E402

# --------------------------------------------------------------------------- #
# Entity extraction                                                           #
# --------------------------------------------------------------------------- #
WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
CONNECTORS = {"of", "the", "de", "la", "le", "von", "van", "del", "da", "du"}
TITLES = {"Mr", "Mrs", "Ms", "Dr", "Prof", "Professor", "Captain", "Capt", "King", "Queen", "Lord", "Lady",
          "Sir", "Prince", "Princess", "Detective", "Agent", "General", "Commander", "Lieutenant", "Lt",
          "Sergeant", "Sgt", "Officer", "Doctor", "Master", "Elder", "Chief", "Inspector", "Father", "Mother",
          "Sister", "Brother", "Uncle", "Aunt", "Emperor", "Empress", "Duke", "Duchess", "Count", "Countess",
          "Baron", "Admiral", "Colonel", "Major", "Mayor", "Sheriff", "Saint", "St"}
ABBREV_TITLE_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Capt|Lt|Sgt|St)\.$")
STOP = {"I", "I'm", "I'll", "I've", "I'd", "OK", "Ok", "Twist", "Chapter", "Epilogue", "Prologue"}
HYPHEN_LOWER_RE = re.compile(r"-[a-z]")  # "AI-driven", "Earth-like" are not names
DIALOGUE_RE = re.compile(r"\"[^\"]{3,300}[,.!?]\"")
END_PUNCT_RE = re.compile(r"[.!?…\"')\]]$")


def _tokens(sentence: str) -> list[tuple[str, int, int, bool]]:
    """(word without possessive, start, end, sentence_initial) for each word."""
    out = []
    for i, m in enumerate(WORD_RE.finditer(sentence)):
        word = re.sub(r"'s?$", "", m.group())
        before = sentence[:m.start()].rstrip()
        opening_quote = bool(before) and before[-1] in "\"'(“" and (len(before) < 2 or before[-2].isspace())
        initial = (i == 0 or opening_quote or before.endswith(":")
                   or (re.search(r"[.!?][\"')]*$", before) is not None and not ABBREV_TITLE_RE.search(before)))
        out.append((word, m.start(), m.start() + len(word), initial))
    return out


def _sentences(paragraphs: list[str]) -> list[str]:
    return [s for p in paragraphs for line in p.split("\n") for s in split_sentences(line)]


def story_entities(paragraphs: list[str]) -> collections.Counter:
    """Named entities of one story with their mention counts (surface forms as written)."""
    sents = _sentences(paragraphs)
    toks = [_tokens(s) for s in sents]
    cap_mid, lower = collections.Counter(), collections.Counter()
    for ts in toks:
        for w, _, _, ini in ts:
            if w[:1].isupper():
                cap_mid[w] += not ini
            else:
                lower[w.lower()] += 1
    names = {w for w, n in cap_mid.items()
             if n and w not in STOP and len(w) > 1 and not lower[w.lower()] and not HYPHEN_LOWER_RE.search(w)}

    counts: collections.Counter = collections.Counter()
    for s, ts in zip(sents, toks):
        # candidate words: confirmed names, titles before a capitalised word, connectors, and any
        # other capitalised word in mid-sentence ("New" in "New York", "Great" in "Great Library")
        cand = []
        for k, (w, _, _, ini) in enumerate(ts):
            nxt = ts[k + 1][0] if k + 1 < len(ts) else ""
            cand.append(w in names or w in CONNECTORS
                        or (w in TITLES and nxt[:1].isupper())
                        or (w[:1].isupper() and not ini and w not in STOP and not HYPHEN_LOWER_RE.search(w)))
        k = 0
        while k < len(ts):
            if not cand[k] or ts[k][0] in CONNECTORS:
                k += 1
                continue
            j = k  # extend over adjacent candidates (separated by spaces, or ". " after "Dr")
            while j + 1 < len(ts) and cand[j + 1] and re.fullmatch(r"\.?\s+", s[ts[j][2]:ts[j + 1][1]]):
                j += 1
            run = list(ts[k:j + 1])
            while run and (run[-1][0] in CONNECTORS or (run[-1][0] in TITLES and run[-1][0] not in names)):
                run.pop()
            if any(t[0] in names for t in run):  # keep the run only if it contains a confirmed name
                counts[s[run[0][1]:run[-1][2]]] += 1
            k = j + 1
    return counts


def entities_in(text: str, entities: list[str]) -> list[str]:
    """Entities occurring in `text`, in order of first appearance; a shorter form only
    counts where it occurs outside a longer entity ("Hart" inside "Dr. Hart" does not)."""
    covered: list[tuple[int, int]] = []
    first: dict[str, int] = {}
    for e in sorted(entities, key=len, reverse=True):
        for m in re.finditer(rf"(?<![\w-]){re.escape(e)}(?![\w-])", text):
            if any(a <= m.start() and m.end() <= b for a, b in covered):
                continue
            covered.append((m.start(), m.end()))
            first.setdefault(e, m.start())
    return sorted(first, key=first.get)


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks-dir", default="artifacts/chunks_shift", help="output dir of 2_chunk_stories.py")
    ap.add_argument("--stories", default="artifacts/dataset/stories_clean.jsonl", help="output of 1_prepare_dataset.py")
    ap.add_argument("--out", default=None,
                    help="where to write (default: <chunks-dir>_meta, so the chunk set itself is never written to)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles/pipes default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    chunks_dir = Path(args.chunks_dir)
    out = Path(args.out) if args.out else chunks_dir.with_name(chunks_dir.name + "_meta")
    if out.resolve() == chunks_dir.resolve():
        sys.exit("--out must differ from --chunks-dir (step-2 chunk sets are never written to)")
    out.mkdir(parents=True, exist_ok=True)

    chunks = [json.loads(line) for line in open(chunks_dir / "chunks.jsonl", encoding="utf-8")]
    stories = {s["id"]: s for s in map(json.loads, open(args.stories, encoding="utf-8"))}
    by_story: dict[int, list[dict]] = collections.defaultdict(list)
    for c in chunks:
        by_story[c["story_id"]].append(c)

    enriched: list[dict] = []
    story_records = []
    repeated_names: collections.Counter = collections.Counter()
    for sid, cs in by_story.items():
        st = stories[sid]
        main_paras = [p["text"] for p in st["paragraphs"]]
        app_paras = split_paragraphs(st["appendix"]) if st["appendix"] else []
        ents = story_entities(main_paras + app_paras)
        names = list(ents)
        repeated_names.update(set(names))
        first_para: dict[str, int] = {}
        for pi, p in enumerate(main_paras):
            for e in entities_in(p, names):
                first_para.setdefault(e, pi)

        main = [c for c in cs if not c["is_appendix"]]
        app = [c for c in cs if c["is_appendix"]]
        ent_chunks: dict[str, list[str]] = collections.defaultdict(list)
        for group in (main, app):
            for k, c in enumerate(group):
                prev = group[k - 1] if k else None
                text = c["text"]
                overlap = 0
                if prev is not None and c["para_start"] == prev["para_end"]:
                    head = text.split("\n\n")[0]
                    if re.sub(r"\s+", " ", prev["text"]).endswith(re.sub(r"\s+", " ", head)) and "\n\n" in text:
                        overlap = len(head) + 2
                fresh_from = c["para_start"] + (1 if overlap else 0)
                if c["is_appendix"]:
                    position, rel = "appendix", None
                elif len(group) == 1:
                    position, rel = "whole", 0.0
                else:
                    rel = round(k / (len(group) - 1), 3)
                    position = "beginning" if k == 0 else "end" if k == len(group) - 1 else "middle"
                chunk_ents = entities_in(text, names)
                for e in chunk_ents:
                    ent_chunks[e].append(c["chunk_id"])
                first_mentions = [] if c["is_appendix"] else [
                    e for e in chunk_ents if fresh_from <= first_para.get(e, -1) <= c["para_end"]]
                n_sent = sum(len(split_sentences(line)) for line in re.split(r"\n+", text) if line.strip())
                enriched.append({
                    **c,
                    "prev_chunk_id": prev["chunk_id"] if prev else None,
                    "next_chunk_id": group[k + 1]["chunk_id"] if k + 1 < len(group) else None,
                    "position": position,
                    "relative_position": rel,
                    "n_story_chunks": len(main),
                    "overlap_chars": overlap,
                    "story_type": "flash_fiction" if st["batch"] == 9 else "full_story",
                    "story_n_paragraphs": len(main_paras),
                    "story_tokens_qwen3": st.get("tokens_qwen3"),
                    "story_ending_truncated": "ending_truncated" in st["flags"],
                    "story_has_alternative_endings": bool(st["appendix"]),
                    "n_words": len(text.split()),
                    "n_sentences": n_sent,
                    "has_dialogue": bool(DIALOGUE_RE.search(text)),
                    "ends_mid_sentence": not END_PUNCT_RE.search(text),
                    "entities": chunk_ents,
                    "first_mentions": first_mentions,
                })
        story_records.append({
            "story_id": sid, "title": st["title"], "genre": st["genre"],
            "entities": [{"name": e, "mentions": n, "first_paragraph": first_para.get(e),
                          "chunk_ids": ent_chunks.get(e, [])} for e, n in ents.most_common()],
        })

    # keep the original chunk order
    order = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    enriched.sort(key=lambda c: order[c["chunk_id"]])

    # ---------------- consistency checks ----------------------------------- #
    ids = {c["chunk_id"]: c for c in enriched}
    problems = []
    if [c["chunk_id"] for c in enriched] != [c["chunk_id"] for c in chunks]:
        problems.append("chunk order changed")
    if any({k: e[k] for k in c} != c for e, c in zip(enriched, chunks)):
        problems.append("an original field changed")
    for c in enriched:
        if c["next_chunk_id"] and ids[c["next_chunk_id"]]["prev_chunk_id"] != c["chunk_id"]:
            problems.append(f"prev/next mismatch at {c['chunk_id']}")
        if any(e not in c["text"] for e in c["entities"]):
            problems.append(f"entity not in text at {c['chunk_id']}")
        if c["overlap_chars"] and c["text"][c["overlap_chars"] - 2:c["overlap_chars"]] != "\n\n":
            problems.append(f"overlap boundary wrong at {c['chunk_id']}")

    # ---------------- report ----------------------------------------------- #
    main_chunks = [c for c in enriched if not c["is_appendix"]]
    n = len(enriched)
    pct = lambda k: f"{100 * k / n:.1f}%"  # noqa: E731
    pos = collections.Counter(c["position"] for c in enriched)
    ent_per_chunk = [len(c["entities"]) for c in enriched]
    ent_per_story = [len(r["entities"]) for r in story_records]
    stats = {
        "chunks": n, "stories": len(by_story), "positions": dict(pos),
        "story_types": dict(collections.Counter(c["story_type"] for c in enriched)),
        "chunks_with_dialogue": sum(c["has_dialogue"] for c in enriched),
        "chunks_ending_mid_sentence": [c["chunk_id"] for c in enriched if c["ends_mid_sentence"]],
        "chunks_with_overlap": sum(c["overlap_chars"] > 0 for c in enriched),
        "overlap_chars": describe([c["overlap_chars"] for c in enriched if c["overlap_chars"]]),
        "n_words": describe([c["n_words"] for c in enriched]),
        "n_sentences": describe([c["n_sentences"] for c in enriched]),
        "entities_per_chunk": describe(ent_per_chunk),
        "entities_per_story": describe(ent_per_story),
        "chunks_with_entities": sum(1 for k in ent_per_chunk if k),
        "chunks_with_first_mentions": sum(1 for c in main_chunks if c["first_mentions"]),
        "names_in_most_stories": repeated_names.most_common(20),
        "problems": problems,
    }
    rep = ["# Chunk metadata report\n", f"Chunks: `{chunks_dir / 'chunks.jsonl'}` · "
           f"stories: `{args.stories}`\n",
           f"{n} chunks from {len(by_story)} stories. Consistency checks: "
           f"{'PASSED' if not problems else 'FAILED — ' + '; '.join(problems[:5])}.\n",
           "## Field summary\n",
           md_table([
               {"field": "position", "values": ", ".join(f"{k} {v}" for k, v in pos.most_common())},
               {"field": "story_type", "values": ", ".join(f"{k} {v}" for k, v in stats["story_types"].items())},
               {"field": "has_dialogue", "values": f"{stats['chunks_with_dialogue']} chunks ({pct(stats['chunks_with_dialogue'])})"},
               {"field": "overlap_chars > 0", "values": f"{stats['chunks_with_overlap']} chunks, median "
                                                         f"{stats['overlap_chars'].get('median')} chars"},
               {"field": "ends_mid_sentence", "values": f"{len(stats['chunks_ending_mid_sentence'])} chunks "
                                                         f"{stats['chunks_ending_mid_sentence'][:12]}"},
               {"field": "story_ending_truncated", "values": f"{sum(c['story_ending_truncated'] for c in enriched)} chunks"},
               {"field": "story_has_alternative_endings", "values": f"{sum(c['story_has_alternative_endings'] for c in enriched)} chunks"},
               {"field": "n_words (median / max)", "values": f"{stats['n_words']['median']} / {stats['n_words']['max']}"},
               {"field": "n_sentences (median / max)", "values": f"{stats['n_sentences']['median']} / {stats['n_sentences']['max']}"},
               {"field": "entities per chunk (median / p95 / max)",
                "values": f"{stats['entities_per_chunk']['median']} / {stats['entities_per_chunk']['p95']} / "
                          f"{stats['entities_per_chunk']['max']}; {stats['chunks_with_entities']} chunks "
                          f"({pct(stats['chunks_with_entities'])}) have at least one"},
               {"field": "entities per story (median / max)",
                "values": f"{stats['entities_per_story']['median']} / {stats['entities_per_story']['max']}"},
               {"field": "first_mentions", "values": f"{stats['chunks_with_first_mentions']} main-text chunks introduce a new entity"},
           ], ["field", "values"]),
           "\n## Names shared by many stories\n",
           "The same names recur across these generated stories, so a name alone often does not identify a "
           "story — retrieval should combine names with title/genre and the question's other words.\n",
           md_table([{"name": k, "stories": v} for k, v in repeated_names.most_common(20)], ["name", "stories"]),
           "\n## Examples\n"]
    for sid in list(by_story)[:3] + [r["story_id"] for r in story_records if stories[r["story_id"]]["batch"] == 9][:1]:
        r = next(x for x in story_records if x["story_id"] == sid)
        rep.append(f"- **{r['title']}** ({r['genre']}): " + ", ".join(
            f"{e['name']} ×{e['mentions']}" for e in r["entities"][:12]))
    c = next(c for c in enriched if c["position"] == "middle" and c["has_dialogue"] and c["first_mentions"])
    rep.append("\nOne chunk's added fields:\n\n```json\n" + json.dumps(
        {k: v for k, v in c.items() if k not in ("text", "embed_text")}, indent=1, ensure_ascii=False) + "\n```\n")

    # ---------------- write ------------------------------------------------ #
    with open(out / "chunks_meta.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for c in enriched:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(out / "story_entities.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in story_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "metadata_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    (out / "metadata_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(rep))
    print(f"\nwrote {out / 'chunks_meta.jsonl'}: {n} chunks")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
