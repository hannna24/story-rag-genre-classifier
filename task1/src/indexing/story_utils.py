"""
story_utils.py — helpers shared by the indexing steps
====================================================
Used by prepare_dataset.py (step 1) and chunk_stories.py (step 2), so both steps
split paragraphs/sentences, count tokens and build chunk headers identically.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

HF_CSV = "hf://datasets/FareedKhan/1k_stories_100_genre/1k_stories_100_genre.csv"


# --------------------------------------------------------------------------- #
# Candidate embedding models                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EmbedModel:
    name: str
    tokenizer: str       # key of the tokenizer family (--tokenizer KEY=...)
    max_tokens: int      # max_seq_length the model is actually run with
    special_tokens: int  # tokens the model adds around the text
    doc_prefix: str      # prefix the model expects on *documents* (not queries)


# max_tokens = the value sentence-transformers uses by default for each model.
MODELS: list[EmbedModel] = [
    EmbedModel("all-MiniLM-L6-v2", "bert", 256, 2, ""),
    EmbedModel("bge-small-en-v1.5", "bert", 512, 2, ""),
    EmbedModel("bge-base-en-v1.5", "bert", 512, 2, ""),
    EmbedModel("e5-base-v2", "bert", 512, 2, "passage: "),
    EmbedModel("nomic-embed-text-v1.5", "bert", 8192, 2, "search_document: "),
    EmbedModel("Qwen3-Embedding-0.6B", "qwen3", 32768, 1, ""),
]



# --------------------------------------------------------------------------- #
# Tokenizers                                                                  #
# --------------------------------------------------------------------------- #
def load_tokenizer(spec: str) -> Callable[[str], int]:
    """Return a function text -> number of tokens (without special tokens).

    spec can be:
      * a WordPiece vocab.txt  (BERT-uncased family: bge, e5, MiniLM, nomic, gte)
      * a tokenizer.json       (any HF fast tokenizer, e.g. Qwen3)
      * a Hub model id         (downloads tokenizer.json from the Hub)
    """
    from tokenizers import BertWordPieceTokenizer, Tokenizer

    p = Path(spec)
    if p.suffix == ".txt" and p.exists():
        tok = BertWordPieceTokenizer(str(p), lowercase=True)
    elif p.suffix == ".json" and p.exists():
        tok = Tokenizer.from_file(str(p))
    else:
        tok = Tokenizer.from_pretrained(spec)
    tok.no_truncation()  # we want true lengths, never silently cut
    cache: dict[str, int] = {}

    def count(text: str) -> int:
        n = cache.get(text)
        if n is None:
            n = cache[text] = len(tok.encode(text, add_special_tokens=False).ids)
        return n

    def count_batch(texts: list[str]) -> list[int]:
        return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]

    count.batch = count_batch  # type: ignore[attr-defined]
    return count


# --------------------------------------------------------------------------- #
# Cleaning                                                                    #
# --------------------------------------------------------------------------- #
QUOTE_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                           " ": " ", "​": "", "﻿": ""})
MOJIBAKE_RE = re.compile(r"(â€|Ã[\x80-\xbf]|Â[\x80-\xbf ])")
END_MARKER_RE = re.compile(r"^\s*\**\s*the\s+end\s*[.!]?\s*\**\s*$", re.I)
TRAILING_END_RE = re.compile(r"\s*\bthe\s+end\s*[.!]?\s*$", re.I)
# Generation leftovers found in this dataset (see validation_report.md):
#  * one record whose "story" is the generation prompt itself (system + user turn);
#  * stray ChatML tokens (<|im_start|>, "<|im_end|") inside 4 stories / 1 title;
#  * the prompt asked to "end with either a good, bad, or suspenseful twist", so
#    2 stories append a *set* of alternative endings ("Good Twist: … Bad Twist: …
#    Suspenseful Twist: …") and 6 stories end with a single "Twist:" section.
#    A set of alternatives is moved to an appendix; a single "Twist:" is the real
#    ending and stays in the story (as a section).
CHAT_TOKEN_RE = re.compile(r"<\|?im_(?:start|end)\|?>?|<\|endoftext\|>|</?s>(?=<\|)|^s>")
PROMPT_LEAK_RE = re.compile(r"(?i)you are an? (?:uncensored )?ai\b|write a (?:very )?long story of genre"
                            r"|<\|im_start\|>\s*(?:user|system)")
ALT_TWIST_RE = re.compile(r"^\s*\**\s*(good|bad|suspenseful|happy|sad|dark|unexpected|surprise)\s+twist\s*\**\s*:", re.I)
TWIST_LABEL_RE = re.compile(r"^\s*\**\s*(?:the\s+)?twist\s*\**\s*:\s*", re.I)
LIST_ITEM_RE = re.compile(r"^\s*(\d+[.)]|[-•*])\s+")
APPENDIX_SECTION = "Alternative twist endings (generated variants, not the main plot)"
HEADING_RE = re.compile(
    r"^\s*(#+\s*)?\**\s*(chapter\s+([0-9]+|[ivxlc]+|[a-z]+)|part\s+([0-9]+|[ivxlc]+|[a-z]+)|"
    r"story\s+([0-9]+|[ivxlc]+)(?=\s*:)|"
    r"prologue|epilogue|act\s+([0-9]+|[ivxlc]+|[a-z]+)|conclusion|introduction)\b", re.I)
MD_HEADING_RE = re.compile(r"^\s*(#{1,6}\s+|\*\*.+\*\*\s*$)")
ROMAN_HEADING_RE = re.compile(r"^\s*[IVXLC]{1,6}\.\s+[A-Z][^.!?]*$")  # "V. The Crystal Caverns"
META_RE = re.compile(
    r"\b((good|bad|suspenseful)\s+twist|(this|the)\s+(story|tale)\s+(concluded|concludes|ends|ended)"
    r"|in\s+this\s+(story|tale)|as\s+an\s+ai)\b", re.I)


def normalise_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s).translate(QUOTE_MAP)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return s


def split_paragraphs(s: str) -> list[str]:
    """Split on blank lines. Inside a block, a single "\\n" is either
    * a heading line ("Chapter 1: …\\n    In the small town…") -> own paragraph,
    * a list item ("2. Lt. Jura, …")                           -> keep the line break,
    * a soft wrap                                               -> join with a space."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n", s):
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in block.split("\n")]
        buf: list[str] = []

        def flush() -> None:
            if buf:
                sep = "\n" if any(LIST_ITEM_RE.match(b) for b in buf) else " "
                out.append(sep.join(buf))
                buf.clear()

        for ln in lines:
            if not ln:
                continue
            if is_heading(ln) or (TWIST_LABEL_RE.match(ln) and not TWIST_LABEL_RE.sub("", ln)):
                flush()
                out.append(ln)
            else:
                buf.append(ln)
        flush()
    return out


def is_heading(p: str) -> bool:
    """'Chapter 3: The Storm', 'Epilogue:', '## Part II', '**The Return**'."""
    words = len(p.split())
    if words > 15:
        return False
    if MD_HEADING_RE.match(p) or (words <= 10 and ROMAN_HEADING_RE.match(p)):
        return True
    if HEADING_RE.match(p):
        return words <= 12 or not re.search(r"[.!?][\"']?$", p)
    return False


def split_inline_heading(p: str) -> tuple[str | None, str]:
    """'Epilogue: Years later, ...' -> ('Epilogue', 'Years later, ...');
    'Twist: The Unforeseen Challenge' -> ('Twist: The Unforeseen Challenge', '');
    'Twist: The villain was ...'      -> ('Twist', 'The villain was ...')."""
    if TWIST_LABEL_RE.match(p):
        rest = TWIST_LABEL_RE.sub("", p).strip()
        if not rest or (len(rest.split()) <= 8 and not re.search(r"[.!?][\"']?$", rest)):
            return ("Twist: " + rest).strip(": "), ""
        return "Twist", rest
    m = HEADING_RE.match(p)
    if m:
        head, sep, rest = p.partition(":")
        if sep and len(head.split()) <= 10 and len(rest.split()) > 8:
            return clean_heading(head), rest.strip()
    return None, p


def clean_heading(p: str) -> str:
    return re.sub(r"^[#\s*]+|[*\s]+$", "", p).rstrip(":").strip()



# --------------------------------------------------------------------------- #
# Sentence splitting (regex; corpus is clean LLM prose with little dialogue)  #
# --------------------------------------------------------------------------- #
ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "capt", "lt", "col", "gen",
          "sgt", "mt", "vs", "etc", "e.g", "i.e", "no", "rev", "fr", "hon", "gov", "pres"}
SENT_BOUNDARY = re.compile(r"[.!?…]+[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    out, start = [], 0
    for m in SENT_BOUNDARY.finditer(text):
        prev = re.search(r"([\w.]+?)[.!?…]+[\"')\]]*\s+$", text[start:m.end()])
        if prev and prev.group(1).lower().rstrip(".") in ABBREV:
            continue
        out.append(text[start:m.end()].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out



# --------------------------------------------------------------------------- #
# Chunk header (also used to size whole-story inputs in step 1)               #
# --------------------------------------------------------------------------- #
def make_header(title: str, genre: str, sections: list[str]) -> str:
    h = f"Title: {title}\nGenre: {genre}"
    secs = list(dict.fromkeys(s for s in sections if s))  # distinct, in order
    if secs:
        h += "\nSection: " + (secs[0] if len(secs) == 1 else f"{secs[0]} – {secs[-1]}")
    return h + "\n\n"


# --------------------------------------------------------------------------- #
# Stats helpers                                                               #
# --------------------------------------------------------------------------- #
def describe(a) -> dict:
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return {}
    q = np.percentile(a, [0, 5, 25, 50, 75, 95, 99, 100])
    return {"n": int(a.size), "mean": round(float(a.mean()), 1), "min": int(q[0]), "p5": int(q[1]),
            "p25": int(q[2]), "median": int(q[3]), "p75": int(q[4]), "p95": int(q[5]),
            "p99": int(q[6]), "max": int(q[7])}


def md_table(rows: list[dict], cols: list[str]) -> str:
    out = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    for r in rows:
        out += "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n"
    return out
