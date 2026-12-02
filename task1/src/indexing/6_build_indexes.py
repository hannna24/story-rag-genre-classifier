#!/usr/bin/env python3
"""
6_build_indexes.py — Task 1 / indexing step 6: build the search indexes
====================================================================

Turns the prepared stories (step 1) and the enriched chunks (step 3) into the
three indexes the chatbot searches. No database server: everything is files in
`--out`, because at this size exact search is both simpler and fast (measured:
1.5 ms per question over 8,036 vectors of 1,024 dimensions on 2 CPU cores).

What it writes
--------------
    stories.db        SQLite: stories, chunks, entities, chunk_entities.
                      Answers lookups and counts that search cannot: "story
                      with ID 457580", "how many Fantasy stories", "which
                      stories mention Thorn". Built into Python.
    bm25/             bm25s keyword index over every chunk (header + body).
                      Proper names are what tell these formulaic stories apart.
    chunk_vectors.npy one row per chunk, L2-normalised float32 (dot product = cosine)
    story_vectors.npy one row per story, same encoder: its story card (step 5) when
                      --cards is given, else the whole story text as a stand-in
    cards.jsonl       copy of the story cards, so search.py can serve "summarise X"
    *_ids.json        the ids, in the row order of the matching .npy
    index_meta.json   model, dimensions, counts, source files — so src/retrieval/search.py
                      can refuse a query model that does not match the index

Why the parts are split
-----------------------
The SQLite and BM25 parts need no model and build in seconds on any laptop; the
vectors need the embedding model and a GPU to be quick. So either part can be
built alone (`--skip-embeddings` / `--only-embeddings`) and the results copied
together: typically the metadata locally, the vectors on Colab.

Usage
-----
    # everything (needs the embedding model)
    python src/indexing/6_build_indexes.py --chunks artifacts/chunks_shift_meta/chunks_meta.jsonl \
        --stories artifacts/dataset/stories_clean.jsonl --out artifacts/index

    # laptop: metadata + keyword index only (seconds, no model)
    python src/indexing/6_build_indexes.py --skip-embeddings ...

    # Colab: just the vectors, onto an index dir that already has the rest
    python src/indexing/6_build_indexes.py --only-embeddings --device cuda ...

Embedding backends (--embedder)
-------------------------------
    sentence-transformers:<hub id>   default, Qwen/Qwen3-Embedding-0.6B
    static:<dir or hub id>           Model2Vec static vectors (e.g.
                                     minishlab/potion-base-8M): no torch, CPU-only,
                                     much weaker — for plumbing tests and as a
                                     Task 3 latency baseline, not for final numbers.
"""
from __future__ import annotations

import os

# bm25s imports JAX at import time when JAX is installed (Kaggle and Colab images ship
# it), and JAX then reserves ~75% of GPU 0 for itself. Measured: "14.5 GB in use, 7.2 GB
# by PyTorch" and out-of-memory for the LLM (Kaggle, 2× T4, 2026-11-27); the same cause
# explains the earlier Colab out-of-memory errors while embedding stories and
# reranking. BM25 needs no GPU, so JAX is pinned to the CPU before bm25s is imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find story_utils / chunk_stories from any cwd
import importlib.util  # noqa: E402
# 2_chunk_stories.py starts with a digit, so a plain `import` cannot name it: load it by path.
_spec = importlib.util.spec_from_file_location("chunk_stories", Path(__file__).resolve().parent / "2_chunk_stories.py")
_chunk_stories = sys.modules["chunk_stories"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_chunk_stories)
load_static_embedder = _chunk_stories.load_static_embedder  # shared with step 2

# Qwen3-Embedding asks for an instruction on *queries* only; documents go in bare.
# Keeping the string here means search.py can reuse the exact same wording.
QUERY_INSTRUCTION = ("Instruct: Given a question about a short story, retrieve the passage "
                     "of the story that answers it\nQuery: ")

SCHEMA = """
CREATE TABLE stories (
    story_id INTEGER PRIMARY KEY, row INTEGER, title TEXT, title_lower TEXT, genre TEXT,
    story_type TEXT, valid INTEGER, n_paragraphs INTEGER, n_chunks INTEGER,
    tokens_qwen3 INTEGER, n_words INTEGER, ending_truncated INTEGER,
    has_alternative_endings INTEGER, flags TEXT, sections TEXT, text TEXT, appendix TEXT
);
CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY, story_id INTEGER REFERENCES stories(story_id),
    chunk_index INTEGER, n_chunks INTEGER, n_story_chunks INTEGER, section TEXT,
    is_appendix INTEGER, position TEXT, relative_position REAL,
    prev_chunk_id TEXT, next_chunk_id TEXT, para_start INTEGER, para_end INTEGER,
    overlap_chars INTEGER, n_words INTEGER, n_sentences INTEGER, has_dialogue INTEGER,
    ends_mid_sentence INTEGER, tokens_qwen3 INTEGER, text TEXT, embed_text TEXT
);
CREATE TABLE entities (
    story_id INTEGER REFERENCES stories(story_id), name TEXT, name_lower TEXT,
    mentions INTEGER, first_paragraph INTEGER
);
CREATE TABLE chunk_entities (
    chunk_id TEXT REFERENCES chunks(chunk_id), story_id INTEGER, name TEXT, name_lower TEXT,
    is_first_mention INTEGER
);
CREATE INDEX idx_stories_genre ON stories(genre);
CREATE INDEX idx_stories_title ON stories(title_lower);
CREATE INDEX idx_chunks_story ON chunks(story_id, chunk_index);
CREATE INDEX idx_entities_name ON entities(name_lower);
CREATE INDEX idx_chunk_entities_name ON chunk_entities(name_lower);
CREATE INDEX idx_chunk_entities_chunk ON chunk_entities(chunk_id);
"""


def build_sqlite(db_path: Path, stories: list[dict], chunks: list[dict], story_entities: list[dict]) -> dict:
    """One row per story, chunk and entity mention. Invalid stories are kept with
    valid=0 so the chatbot can say *why* a record has no text, instead of 'not found'."""
    db_path.unlink(missing_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    by_story: dict[int, list[dict]] = {}
    for c in chunks:
        by_story.setdefault(c["story_id"], []).append(c)
    def q(table: str) -> str:  # placeholders straight from the schema, never hand-counted
        n = len(con.execute(f"SELECT * FROM {table} LIMIT 0").description)
        return f"INSERT INTO {table} VALUES ({','.join('?' * n)})"

    con.executemany(
        q("stories"),
        [(s["id"], s["row"], s["title"], s["title"].lower(), s["genre"],
          "flash_fiction" if s["batch"] == 9 else "full_story", int(s["valid"]),
          len(s["paragraphs"]), len(by_story.get(s["id"], [])), s.get("tokens_qwen3"),
          len(s["clean"].split()), int("ending_truncated" in s["flags"]),
          int(bool(s["appendix"])), json.dumps(s["flags"]), json.dumps(s["sections"]),
          s["clean"], s["appendix"]) for s in stories])
    con.executemany(
        q("chunks"),
        [(c["chunk_id"], c["story_id"], c["chunk_index"], c["n_chunks"], c["n_story_chunks"],
          c["section"], int(c["is_appendix"]), c["position"], c["relative_position"],
          c["prev_chunk_id"], c["next_chunk_id"], c["para_start"], c["para_end"],
          c["overlap_chars"], c["n_words"], c["n_sentences"], int(c["has_dialogue"]),
          int(c["ends_mid_sentence"]), c["tokens_qwen3"], c["text"], c["embed_text"])
         for c in chunks])
    con.executemany(
        q("entities"),
        [(r["story_id"], e["name"], e["name"].lower(), e["mentions"], e["first_paragraph"])
         for r in story_entities for e in r["entities"]])
    con.executemany(
        q("chunk_entities"),
        [(c["chunk_id"], c["story_id"], e, e.lower(), int(e in c["first_mentions"]))
         for c in chunks for e in c["entities"]])
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("stories", "chunks", "entities", "chunk_entities")}
    con.close()
    return counts


def build_bm25(out: Path, chunks: list[dict]) -> int:
    """Keyword index over header + body, so a title or genre word also matches."""
    import bm25s
    import Stemmer

    stemmer = Stemmer.Stemmer("english")
    corpus = [c["embed_text"] for c in chunks]
    tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=stemmer, show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=False)
    retriever.save(str(out / "bm25"))
    (out / "bm25" / "chunk_ids.json").write_text(
        json.dumps([c["chunk_id"] for c in chunks]), encoding="utf-8", newline="\n")
    return len(corpus)


def load_embedder(spec: str, device: str | None, fp16: bool):
    """Return (encode(texts, batch_size) -> np.ndarray of L2-normalised float32, name, dim)."""
    kind, _, ref = spec.partition(":")
    if kind == "static":
        embed = load_static_embedder(ref)  # already normalised
        dim = int(embed(["probe"]).shape[1])
        return (lambda texts, batch_size: embed(texts).astype(np.float32)), f"static:{ref}", dim
    if kind != "sentence-transformers":
        sys.exit(f"unknown --embedder backend {kind!r} (use sentence-transformers: or static:)")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(ref, device=device)
    # fp16 on a GPU halves activation memory and is ~2-3x faster on a T4 (no bf16 there);
    # the vectors are L2-normalised float32 afterwards either way
    if fp16 and str(model.device).startswith("cuda"):
        model.half()
    dim = (model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension")
           else model.get_sentence_embedding_dimension())

    def encode(texts: list[str], batch_size: int) -> np.ndarray:
        return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=True).astype(np.float32)

    return encode, f"sentence-transformers:{ref}", dim


def _truncate(v: np.ndarray, dim: int | None) -> np.ndarray:
    """Matryoshka: keep the first `dim` dimensions and renormalise."""
    if not dim:
        return v
    v = v[:, :dim].copy()
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", default="artifacts/chunks_shift_meta/chunks_meta.jsonl",
                    help="output of 4_add_metadata.py")
    ap.add_argument("--stories", default="artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--entities", default=None, help="default: story_entities.jsonl beside --chunks")
    ap.add_argument("--out", default="artifacts/index")
    ap.add_argument("--cards", default=None,
                    help="story cards from step 5 (cards.jsonl); embedded as the story vectors")
    ap.add_argument("--embedder", default="sentence-transformers:Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: let the library decide)")
    ap.add_argument("--batch-size", type=int, default=16, help="chunks per batch (≤ 327 tokens each)")
    ap.add_argument("--story-batch-size", type=int, default=2,
                    help="stories per batch: a whole story is up to 3,630 tokens, so 32 of them "
                         "ran a 15 GB T4 out of memory; cards are short and fine at 2 too")
    ap.add_argument("--no-fp16", action="store_true", help="keep the embedder in float32 on GPU")
    ap.add_argument("--dim", type=int, default=None,
                    help="truncate vectors to this many dimensions (Matryoshka) and renormalise")
    ap.add_argument("--skip-embeddings", action="store_true", help="SQLite + BM25 only (no model needed)")
    ap.add_argument("--only-embeddings", action="store_true", help="vectors only, into an existing index dir")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks_path = Path(args.chunks)
    ent_path = Path(args.entities) if args.entities else chunks_path.with_name("story_entities.jsonl")

    chunks = [json.loads(l) for l in open(chunks_path, encoding="utf-8")]
    stories = [json.loads(l) for l in open(args.stories, encoding="utf-8")]
    valid = [s for s in stories if s["valid"]]
    report: dict = {"chunks_file": str(chunks_path), "stories_file": str(args.stories),
                    "n_chunks": len(chunks), "n_stories": len(stories), "n_valid_stories": len(valid)}

    if not args.only_embeddings:
        story_entities = [json.loads(l) for l in open(ent_path, encoding="utf-8")]
        t = time.perf_counter()
        report["sqlite_rows"] = build_sqlite(out / "stories.db", stories, chunks, story_entities)
        report["sqlite_seconds"] = round(time.perf_counter() - t, 2)
        t = time.perf_counter()
        report["bm25_documents"] = build_bm25(out, chunks)
        report["bm25_seconds"] = round(time.perf_counter() - t, 2)
        print(f"sqlite: {report['sqlite_rows']} in {report['sqlite_seconds']}s · "
              f"bm25: {report['bm25_documents']} chunks in {report['bm25_seconds']}s")

    if not args.skip_embeddings:
        encode, name, dim = load_embedder(args.embedder, args.device, fp16=not args.no_fp16)
        # Story vectors come from the story cards (step 5): ~200 words of plot, cast and
        # themes, which is what theme / "find me a story" queries match. Without cards, or
        # for a story whose card failed, the whole story stands in (3,630 tokens at most,
        # inside Qwen3-Embedding's 32k limit); the split is recorded in index_meta.json.
        cards: dict[int, dict] = {}
        if args.cards:
            cards = {c["story_id"]: c for c in map(json.loads, open(args.cards, encoding="utf-8"))
                     if c.get("ok")}
            with open(out / "cards.jsonl", "w", encoding="utf-8", newline="\n") as f:
                for s in valid:
                    if s["id"] in cards:
                        f.write(json.dumps(cards[s["id"]], ensure_ascii=False) + "\n")
        story_texts = [cards[s["id"]]["card_text"] if s["id"] in cards
                       else f"Title: {s['title']}\nGenre: {s['genre']}\n\n{s['clean']}" for s in valid]
        n_from_cards = sum(s["id"] in cards for s in valid)
        report |= {"story_vectors_source": {"cards": n_from_cards, "full_text": len(valid) - n_from_cards},
                   "cards_file": args.cards}
        print(f"story vectors: {n_from_cards} from cards, {len(valid) - n_from_cards} from full text")
        # chunks first, saved at once: if the stories then fail (e.g. out of GPU memory),
        # the long chunk pass is not lost
        t = time.perf_counter()
        cv = _truncate(encode([c["embed_text"] for c in chunks], args.batch_size), args.dim)
        report["embed_chunks_seconds"] = round(time.perf_counter() - t, 2)
        np.save(out / "chunk_vectors.npy", cv)
        (out / "chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]),
                                            encoding="utf-8", newline="\n")
        print(f"chunk vectors saved: {cv.shape} in {report['embed_chunks_seconds']}s")
        t = time.perf_counter()
        sv = _truncate(encode(story_texts, args.story_batch_size), args.dim)
        report["embed_stories_seconds"] = round(time.perf_counter() - t, 2)
        report["embed_seconds"] = round(report["embed_chunks_seconds"] + report["embed_stories_seconds"], 2)
        dim = args.dim or dim
        np.save(out / "story_vectors.npy", sv)
        (out / "story_ids.json").write_text(json.dumps([s["id"] for s in valid]),
                                            encoding="utf-8", newline="\n")
        try:
            import torch
            if torch.cuda.is_available():
                report["embed_device"] = torch.cuda.get_device_name(0)
                report["embed_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                report["embed_fp16"] = not args.no_fp16
        except ImportError:
            pass
        # a static model averages its tokens, so a long instruction would drown the query:
        # the prefix is for the trained encoders only
        report |= {"embedder": name, "dim": int(dim),
                   "query_instruction": "" if name.startswith("static") else QUERY_INSTRUCTION,
                   "chunk_vectors": list(cv.shape), "story_vectors": list(sv.shape),
                   "vectors_mb": round((cv.nbytes + sv.nbytes) / 1e6, 1)}
        print(f"vectors: {cv.shape} chunks + {sv.shape} stories with {name} "
              f"in {report['embed_seconds']}s ({report['vectors_mb']} MB)")

    meta_path = out / "index_meta.json"
    if meta_path.exists():  # keep the half written by the other run
        report = json.loads(meta_path.read_text(encoding="utf-8")) | report
    meta_path.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"index written to {out}")


if __name__ == "__main__":
    main()
