#!/usr/bin/env python3
"""
make_questions.py — Task 1 / step 6a: build the retrieval test set
==================================================================

Every question is tied to the **paragraph** it was drawn from, not to a chunk id.
That is the whole point: the shift and greedy chunk sets cut the same stories in
different places, so a gold chunk id would not mean the same thing in both. A
paragraph index does, so one test set scores every chunk set, every embedder and
every retrieval mode on equal terms. A hit counts when its paragraph range covers
the gold paragraph (see eval_retrieval.py).

Two sources, and they are not equal
-----------------------------------
--mode rules  (no model, runs anywhere, seconds)
    Questions built from the paragraph's own words. Honest warning: these reward
    lexical overlap, so BM25 flatters itself here. Use them as a smoke test and
    for a rough chunk-set comparison, not as the headline number.

--mode llm    (Qwen3.5-4B, GPU, minutes)
    The model reads the paragraph and writes a question a reader would ask,
    told not to reuse the paragraph's phrasing. This is the measurement that counts.

Run both: a configuration that wins on `rules` but loses on `llm` is a
configuration that only matches words.

Sampling is stratified over story type (full story / flash fiction) and position
in the story, so the set is not all opening paragraphs. Seed is fixed.

Usage
-----
    python src/eval/make_questions.py --mode rules --n 200 --out artifacts/eval/questions_rules.jsonl
    python src/eval/make_questions.py --mode llm --n 200 --model Qwen/Qwen3.5-4B \
        --out artifacts/eval/questions_llm.jsonl          # Colab

Output (one JSON object per line)
---------------------------------
    qid, question, question_type, source, story_id, title, genre, story_type,
    gold_paragraph, gold_chunk_ids (in the chunk set used for sampling), answer_span
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "indexing"))
from story_utils import split_sentences  # noqa: E402

STOP = set("""a an the and or but if then than that this these those of in on at by for with about
into over after before between from to as is are was were be been being it its it's he she they them
his her their there here who whom which what when where why how not no nor so too very can will just
had has have do does did would could should may might must i you we our your my me him us one two
all any both each few more most other some such only own same s t don now""".split())
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]+")

LLM_SYSTEM = (
    "You write test questions for a story search engine. You are given one paragraph from a short "
    "story. Write ONE question that this paragraph answers.\n"
    "Rules:\n"
    "- The answer must be in this paragraph, not guessable from the title alone.\n"
    "- Do not reuse more than three words in a row from the paragraph. Ask it in your own words.\n"
    "- Ask about what happens, who does it, or why — the things a reader asks.\n"
    "- Never mention 'the paragraph', 'the passage' or 'the text'. Ask about the story itself.\n"
    "- One sentence, ending in a question mark. Output only the question."
)

# --paraphrase: the plain LLM set still copies most of its words from the paragraph
# (158 of 170 clean questions fell in the "lexical" split), which flatters keyword
# search. This prompt asks for the same kind of question with the wording changed.
# One character name is allowed: without any anchor, a question about one of 999
# near-identical generated stories has no single right answer, and that would measure
# the dataset, not retrieval. The overlap actually achieved is recorded per question.
LLM_SYSTEM_PARAPHRASE = (
    "You write test questions for a story search engine. You are given one paragraph from a short "
    "story. Write ONE question that this paragraph answers, phrased the way a reader would ask it "
    "from memory, in completely different words.\n"
    "Rules:\n"
    "- The answer must be in this paragraph, not guessable from the title alone.\n"
    "- You may use ONE character name from the paragraph so the question points at this story. "
    "Apart from that name, do not reuse the paragraph's nouns, verbs or adjectives: use synonyms "
    "and describe things in your own way (e.g. 'the old wizard' -> 'the elderly spellcaster').\n"
    "- Do not use the story title.\n"
    "- Ask about what happens, who does it, or why.\n"
    "- Never mention 'the paragraph', 'the passage' or 'the text'.\n"
    "- One sentence, ending in a question mark. Output only the question."
)


def overlap(question: str, paragraph: str) -> float:
    """Share of the question's content words that also occur in the gold paragraph:
    1.0 = every word copied, 0.0 = fully reworded."""
    qw = set(content_words(question))
    return round(len(qw & set(content_words(paragraph))) / max(len(qw), 1), 3)


def content_words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text) if w.lower() not in STOP and len(w) > 2]


def sample_paragraphs(stories: list[dict], chunks_by_story: dict, n: int, rng: random.Random,
                      min_words: int = 35) -> list[dict]:
    """Stratified over story type and position, so the set is not all openings."""
    pool: list[dict] = []
    for s in stories:
        paras = s["paragraphs"]
        for i, p in enumerate(paras):
            if len(p["text"].split()) < min_words:
                continue
            rel = 0.0 if len(paras) == 1 else i / (len(paras) - 1)
            pool.append({
                "story_id": s["id"], "title": s["title"], "genre": s["genre"],
                "story_type": "flash_fiction" if s["batch"] == 9 else "full_story",
                "gold_paragraph": i, "text": p["text"], "section": p["section"],
                "band": "opening" if rel <= 0.33 else "middle" if rel <= 0.66 else "closing",
            })
    buckets: dict[tuple, list[dict]] = collections.defaultdict(list)
    for p in pool:
        buckets[(p["story_type"], p["band"])].append(p)
    for v in buckets.values():
        rng.shuffle(v)
    # proportional to bucket size, but every bucket gets at least a few
    total = sum(len(v) for v in buckets.values())
    picked: list[dict] = []
    for key, v in sorted(buckets.items()):
        want = max(3, round(n * len(v) / total))
        picked += v[:want]
    rng.shuffle(picked)
    picked = picked[:n]
    # one question per story where possible: drop duplicates beyond the first
    seen: set[int] = set()
    unique = [p for p in picked if not (p["story_id"] in seen or seen.add(p["story_id"]))]
    if len(unique) >= n * 0.9:
        picked = unique[:n]
    for p in picked:
        covering = [c for c in chunks_by_story.get(p["story_id"], [])
                    if not c["is_appendix"] and c["para_start"] <= p["gold_paragraph"] <= c["para_end"]]
        p["gold_chunk_ids"] = [c["chunk_id"] for c in covering]
        # names the metadata step already found, minus anything in the title:
        # "what happens to Manor?" in "The Haunting of Willowbrook Manor" tests nothing
        title_words = {w.lower() for w in WORD_RE.findall(p["title"])}
        p["entities"] = [e for c in covering for e in c["entities"]
                         if e in p["text"] and not {w.lower() for w in WORD_RE.findall(e)} <= title_words]
    return picked


def rule_questions(picked: list[dict], df: collections.Counter, n_docs: int,
                   rng: random.Random) -> list[dict]:
    """Three shapes, so the eval can show which kind of query each method handles.
    All three are built from the paragraph's words — they favour keyword search."""
    out = []
    for i, p in enumerate(picked):
        sents = [s for s in split_sentences(p["text"]) if len(s.split()) >= 8]
        kind = ("sentence", "keywords", "entity")[i % 3]
        words = content_words(p["text"])
        rare = sorted(set(words), key=lambda w: (df[w], w))[:8]
        if kind == "sentence" and sents:
            q, span = rng.choice(sents), None
        elif kind == "entity":
            # a character or place the metadata step found in this paragraph —
            # the kind of proper noun a reader actually asks about
            if not p["entities"]:
                kind, q = "keywords", " ".join(rare)
            else:
                longest = max(p["entities"], key=lambda e: (len(e.split()), -df[e.split()[0].lower()]))
                q = f"In \"{p['title']}\", what happens to {longest}?"
            span = None
        else:
            kind, q, span = "keywords", " ".join(rare), None
        out.append({
            "qid": f"r{i:04d}", "question": q.strip(), "question_type": kind, "source": "rules",
            "story_id": p["story_id"], "title": p["title"], "genre": p["genre"],
            "story_type": p["story_type"], "gold_paragraph": p["gold_paragraph"],
            "gold_chunk_ids": p["gold_chunk_ids"], "answer_span": span,
            "names_story": kind == "entity",
        })
    return out


def llm_questions(picked: list[dict], model_id: str, batch_size: int, max_new_tokens: int,
                  paraphrase: bool = False, seed: int = 42) -> list[dict]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        sys.exit(f"--mode llm needs transformers and torch on a GPU machine ({e}).\n"
                 "On Colab: pip install -U transformers accelerate. Locally: use --mode rules.")

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="auto")
    model.eval()
    torch.manual_seed(seed)  # sampling is on, so fix the seed for a reproducible set
    system = LLM_SYSTEM_PARAPHRASE if paraphrase else LLM_SYSTEM
    qtype, prefix = ("llm_paraphrase", "p") if paraphrase else ("llm", "l")
    out = []
    for start in range(0, len(picked), batch_size):
        batch = picked[start:start + batch_size]
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": f"Story title: {p['title']}\nGenre: {p['genre']}\n\n"
                                         f"Paragraph:\n{p['text']}"}],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=False) for p in batch]  # thinking off: we want one line, fast
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                 temperature=0.7, top_p=0.8, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for p, g, n in zip(batch, gen, enc["input_ids"]):
            text = tok.decode(g[len(n):], skip_special_tokens=True)
            text = re.sub(r"</?think>.*?(?=\S)", "", text, flags=re.S).strip().strip('"')
            q = next((ln.strip() for ln in text.splitlines() if ln.strip().endswith("?")), text.strip())
            out.append({
                "qid": f"{prefix}{len(out):04d}", "question": q, "question_type": qtype, "source": "llm",
                "story_id": p["story_id"], "title": p["title"], "genre": p["genre"],
                "story_type": p["story_type"], "gold_paragraph": p["gold_paragraph"],
                "gold_chunk_ids": p["gold_chunk_ids"], "answer_span": None,
                "names_story": p["title"].lower() in q.lower(),
                "overlap": overlap(q, p["text"]),
            })
        print(f"  {len(out)}/{len(picked)}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["rules", "llm"], default="rules")
    ap.add_argument("--stories", default="artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--chunks", default="artifacts/chunks_shift_meta/chunks_meta.jsonl",
                    help="only used to record which chunks cover the gold paragraph")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--paraphrase", action="store_true",
                    help="--mode llm only: ask for reworded questions (one character name allowed); "
                         "default output questions_llm_paraphrase.jsonl")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.paraphrase and args.mode != "llm":
        sys.exit("--paraphrase needs --mode llm")
    stem = f"questions_{args.mode}" + ("_paraphrase" if args.paraphrase else "")
    out_path = Path(args.out or f"artifacts/eval/{stem}.jsonl")
    if out_path.exists() and not args.overwrite:
        sys.exit(f"{out_path} already exists — pass --out <new file> or --overwrite "
                 "(a question set is evidence; replacing it by accident loses the numbers behind a report)")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stories = [json.loads(l) for l in open(args.stories, encoding="utf-8")]
    stories = [s for s in stories if s["valid"]]
    chunks_by_story: dict[int, list[dict]] = collections.defaultdict(list)
    for line in open(args.chunks, encoding="utf-8"):
        c = json.loads(line)
        chunks_by_story[c["story_id"]].append(c)

    rng = random.Random(args.seed)
    picked = sample_paragraphs(stories, chunks_by_story, args.n, rng)
    print(f"sampled {len(picked)} paragraphs from {len({p['story_id'] for p in picked})} stories")

    if args.mode == "rules":
        df: collections.Counter = collections.Counter()
        n_docs = 0
        for s in stories:
            for p in s["paragraphs"]:
                n_docs += 1
                df.update(set(content_words(p["text"])))
        qs = rule_questions(picked, df, n_docs, rng)
    else:
        qs = llm_questions(picked, args.model, args.batch_size, args.max_new_tokens,
                           paraphrase=args.paraphrase, seed=args.seed)

    qs = [q for q in qs if q["gold_chunk_ids"] and len(q["question"].split()) >= 3]
    if args.mode == "llm":
        # the first LLM set had ~30 of 200 outputs that were statements, not questions; drop them
        n_before = len(qs)
        qs = [q for q in qs if q["question"].strip().endswith("?")]
        print(f"dropped {n_before - len(qs)} outputs that are not questions")
        ov = sorted(q["overlap"] for q in qs)
        if ov:
            print(f"word overlap with the gold paragraph: median {ov[len(ov) // 2]:.2f}, "
                  f"{sum(o <= 0.5 for o in ov)} of {len(ov)} at or below 0.5")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    kinds = collections.Counter(q["question_type"] for q in qs)
    print(f"wrote {len(qs)} questions to {out_path}  {dict(kinds)}")
    for q in qs[:4]:
        print(f"  [{q['question_type']}] {q['question'][:110]}")
        print(f"      → story {q['story_id']} para {q['gold_paragraph']} chunks {q['gold_chunk_ids']}")


if __name__ == "__main__":
    main()
