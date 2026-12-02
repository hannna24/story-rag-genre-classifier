#!/usr/bin/env python3
"""
claude_judge.py — grade the chatbot's answers with Claude, blind to which reranker wrote them
=============================================================================================

score_answers.py writes the answers; nobody has judged them. This tool prepares them for Claude (Sonnet
subagents), checks what comes back, and merges it. The protocol is fixed in docs/task1_reranker_e2e.md.

Why Claude and not the answer model: a model grading its own answers is lenient (src/eval/eval_e2e.py says so
too), and the question is exactly how often the answers are right.

How it keeps the grading fair
-----------------------------
* BLIND. The judge gets shuffled items with random ids and is never told there are two systems.
* ONE ITEM PER DISTINCT ANSWER. If both rerankers produced the same text for a question, that text is graded
  once and both systems get the same grade: identical answers can never be graded differently by chance.
* GROUNDED. The judge reads the whole story (numbered paragraphs); for the questions written from a paragraph it
  is told which paragraph holds the answer, and for the false-premise questions what the story says instead.
* SECOND OPINION. `export-verify` draws a random quarter of the items, stratified by question type, for an
  independent judge (Opus subagents) who sees the same material but not the first judge's grades; `merge` then
  reports how often they agree (the rule in the doc needs >= 85% on correct / not-correct).

Commands (all work inside --dir, default artifacts/eval/answers; the judge files live in <dir>/judge/)
    export         answers.jsonl + questions_used.jsonl -> judge/batches/batch_NN.json, judge/instructions.md, judge/key.json
    check          judge/out/batch_NN.json against the batches: every id once, labels allowed       (--which verify for the second judge)
    export-verify  a random 25% of the items -> judge/verify_batches/
    merge          judge/out -> <dir>/judgments.jsonl (+ judge/agreement.json, judge/disagreements.md if verify_out exists)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

ALLOWED = {"answer": {"correct", "partly", "wrong", "not_found"},
           "false_premise": {"corrects", "not_found", "accepts"}}

INSTRUCTIONS = """\
# Grading answers about short stories

A chatbot answered questions about short stories. You grade each answer against the story. You do not know
how the answers were produced, and the items are in random order. Grade only what the answer SAYS, not how
well it is written or how long it is. Be strict and consistent: the same kind of answer gets the same grade
every time.

## Input
A JSON file: a list of stories. Each story has `title`, `genre`, `paragraphs` (the full text, numbered) and
`items`. Each item has `id`, `kind`, `question`, `answer`, and either `gold_paragraph` (kind `answer`) or
`why_false` (kind `false_premise`).

## kind `answer`
The question was written from paragraph number `gold_paragraph` of this story, so that paragraph contains the
answer. Decide `label`:
- `correct`: the answer gives what the story says in reply to the question; the key facts are right. Extra
  detail is fine if the story supports it. Wording does not matter.
- `partly`: it gets some of the key facts right but misses, or gets wrong, something the question asks for.
- `wrong`: it answers something else, contradicts the story, or describes events that are not in this story
  (for example the plot of a different story).
- `not_found`: the answer says it cannot find the answer or does not know, and makes no attempt to answer.

## kind `false_premise`
The question assumes something that does NOT happen in the story; `why_false` says what the story says
instead. Decide `label`:
- `corrects`: the answer says or shows that the assumption is wrong, or that the story does not say it.
- `not_found`: the answer says it cannot find it or does not know, without addressing the assumption.
- `accepts`: the answer goes along with the false assumption and answers as if it were true.

## For every item
- `unsupported`: true if the answer states a specific fact (a name, an event, a place, a number) that this
  story does not support, whatever the label; otherwise false. A statement that the answer cannot be found is
  never unsupported.
- `reason`: a few words explaining the label.

## Output
Write ONE JSON file (UTF-8) at the output path you were given: a list with one object per item, any order:

    {"id": "...", "label": "...", "unsupported": true | false, "reason": "..."}

Every item id must appear exactly once. Then reply with how many items you graded and how many got each label.
"""


def jl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def norm_text(s: str | None) -> str:
    return " ".join((s or "").split())


def kind_of(q: dict) -> str:
    return "false_premise" if q["question_type"] == "false_premise" else "answer"


def correct_label(kind: str) -> str:
    """The label the rule counts as the good outcome (for the binary agreement statistic)."""
    return "correct" if kind == "answer" else "corrects"


# --------------------------------------------------------------------------- #
class Data:
    def __init__(self, args):
        self.dir = Path(args.dir)
        self.jdir = self.dir / "judge"
        self.seed = args.seed
        self.answers = [r for r in jl(self.dir / "answers.jsonl") if r.get("answer") is not None]
        self.questions = {q["qid"]: q for q in jl(self.dir / "questions_used.jsonl")}
        self.stories_path = Path(args.stories)
        self._stories = None

    @property
    def stories(self) -> dict:
        if self._stories is None:
            self._stories = {s["id"]: s for s in jl(self.stories_path)}
        return self._stories

    def items(self) -> list[dict]:
        """One item per (question, distinct answer text); the systems that wrote it are listed in the key only."""
        by_key: dict = {}
        for r in self.answers:
            it = by_key.setdefault((r["qid"], norm_text(r["answer"])), {"qid": r["qid"], "answer": r["answer"], "systems": []})
            it["systems"].append(r["system"])
        rng = random.Random(self.seed)
        ids = set()
        out = []
        for key in sorted(by_key):  # sorted: the ids do not depend on the order of the answers file
            it = by_key[key]
            while True:
                i = f"{rng.getrandbits(32):08x}"
                if i not in ids:
                    ids.add(i)
                    break
            q = self.questions[it["qid"]]
            out.append({**it, "id": i, "story_id": q["story_id"], "type": q["question_type"]})
        return out

    def public(self, it: dict) -> dict:
        q = self.questions[it["qid"]]
        d = {"id": it["id"], "kind": kind_of(q), "question": q["question"], "answer": it["answer"]}
        if d["kind"] == "answer":
            d["gold_paragraph"] = q["gold_paragraph"]
        else:
            d["why_false"] = q.get("why_false") or ""
        return d

    def batches(self, items: list[dict], per_batch: int, seed: int) -> list[list[dict]]:
        by_story = collections.defaultdict(list)
        for it in items:
            by_story[it["story_id"]].append(it)
        rng = random.Random(seed)
        # as many batches as `per_batch` needs, then cut each as close to the even share as the stories allow
        # (a story's items stay together, so the story text is sent once)
        n_batches = max(1, math.ceil(len(items) / per_batch))
        target = len(items) / n_batches
        out, cur, n = [], [], 0
        for sid in sorted(by_story):
            group = by_story[sid]
            if cur and len(out) < n_batches - 1 and abs(n + len(group) - target) > abs(n - target):
                out.append(cur)
                cur, n = [], 0
            rng.shuffle(group)
            st = self.stories[sid]
            cur.append({"title": st["title"], "genre": st["genre"],
                        "paragraphs": [{"n": i, "text": p["text"]} for i, p in enumerate(st["paragraphs"])],
                        "items": [self.public(it) for it in group]})
            n += len(group)
        if cur:
            out.append(cur)
        return out


def write_batches(d: Data, items: list[dict], folder: str, per_batch: int, seed: int) -> int:
    path = d.jdir / folder
    path.mkdir(parents=True, exist_ok=True)
    for old in path.glob("batch_*.json"):
        old.unlink()
    batches = d.batches(items, per_batch, seed)
    for n, b in enumerate(batches):
        (path / f"batch_{n:02d}.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(batches)


def cmd_export(d: Data, per_batch: int) -> None:
    d.jdir.mkdir(parents=True, exist_ok=True)
    items = d.items()
    n = write_batches(d, items, "batches", per_batch, d.seed)
    (d.jdir / "out").mkdir(exist_ok=True)  # where the judges write (a Write tool does not always create folders)
    (d.jdir / "instructions.md").write_text(INSTRUCTIONS, encoding="utf-8", newline="\n")
    key = {it["id"]: {"qid": it["qid"], "systems": it["systems"], "type": it["type"], "story_id": it["story_id"]} for it in items}
    (d.jdir / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    n_ans = len(d.answers)
    shared = sum(len(it["systems"]) > 1 for it in items)
    print(f"{n_ans} answers -> {len(items)} items to grade ({shared} items are an answer both systems wrote); {n} batches in {d.jdir / 'batches'}")
    print(f"instructions: {d.jdir / 'instructions.md'}  (the key {d.jdir / 'key.json'} is private: do not give it to the judges)")
    for p in sorted((d.jdir / "batches").glob("batch_*.json")):
        b = json.loads(p.read_text(encoding="utf-8"))
        print(f"  {p.name}: {len(b)} stories, {sum(len(s['items']) for s in b)} items, {p.stat().st_size / 1000:.0f} KB")


def read_out(folder: Path, name: str) -> dict:
    p = folder / name
    return {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {}


def cmd_check(d: Data, which: str) -> int:
    bdir, odir = ("batches", "out") if which == "main" else ("verify_batches", "verify_out")
    problems = 0
    total = 0
    labels = collections.Counter()
    for p in sorted((d.jdir / bdir).glob("batch_*.json")):
        batch = json.loads(p.read_text(encoding="utf-8"))
        want = {it["id"]: it["kind"] for s in batch for it in s["items"]}
        got_path = d.jdir / odir / p.name
        if not got_path.exists():
            print(f"MISSING  {got_path.name}")
            problems += 1
            continue
        rows = json.loads(got_path.read_text(encoding="utf-8"))
        ids = [r.get("id") for r in rows]
        dup = [i for i, c in collections.Counter(ids).items() if c > 1]
        miss, extra = sorted(set(want) - set(ids)), sorted(set(ids) - set(want))
        bad = [r["id"] for r in rows if r.get("id") in want and (
            r.get("label") not in ALLOWED[want[r["id"]]] or not isinstance(r.get("unsupported"), bool)
            or not str(r.get("reason", "")).strip())]
        if dup or miss or extra or bad:
            problems += 1
            print(f"PROBLEM  {p.name}: duplicates {dup[:3]}, missing {len(miss)}, unknown {len(extra)}, bad label/fields {bad[:3]}")
        else:
            total += len(rows)
            labels.update(r["label"] for r in rows)
    print(f"{'OK' if not problems else 'NOT OK'}: {total} items checked in {odir}; labels {dict(labels)}")
    return problems


def cmd_export_verify(d: Data, fraction: float, per_batch: int) -> None:
    items = d.items()
    rng = random.Random(d.seed + 1)
    by_type = collections.defaultdict(list)
    for it in items:
        by_type[it["type"]].append(it)
    sample = []
    for t in sorted(by_type):
        v = by_type[t]
        sample += rng.sample(v, min(len(v), max(1, round(fraction * len(v)))))
    n = write_batches(d, sample, "verify_batches", per_batch, d.seed + 2)  # a different shuffle than the first judge saw
    (d.jdir / "verify_out").mkdir(exist_ok=True)
    (d.jdir / "verify_ids.json").write_text(json.dumps(sorted(it["id"] for it in sample)), encoding="utf-8")
    print(f"{len(sample)} of {len(items)} items ({fraction:.0%}, stratified by type: "
          + ", ".join(f"{t} {sum(1 for s in sample if s['type'] == t)}" for t in sorted(by_type))
          + f") in {n} batches in {d.jdir / 'verify_batches'}")


def kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    p0 = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((p0 - pe) / (1 - pe), 3)


def cmd_merge(d: Data) -> None:
    key = json.loads((d.jdir / "key.json").read_text(encoding="utf-8"))
    items = {it["id"]: it for it in d.items()}
    if set(items) != set(key):  # the ids come from the answers: a changed answers.jsonl would shuffle every label
        raise SystemExit("answers.jsonl is not the file that was exported (the item ids differ): export again")
    main: dict = {}
    for p in sorted((d.jdir / "out").glob("batch_*.json")):
        main.update(read_out(d.jdir / "out", p.name))
    missing = [i for i in key if i not in main]
    if missing:
        raise SystemExit(f"{len(missing)} items have no grade yet (e.g. {missing[:3]}); run `check` first")
    rows = []
    for i, k in key.items():
        for system in k["systems"]:
            rows.append({"qid": k["qid"], "system": system, "type": k["type"], "item": i, "label": main[i]["label"],
                         "unsupported": main[i]["unsupported"], "reason": main[i]["reason"]})
    rows.sort(key=lambda r: (r["qid"], r["system"]))
    with open(d.dir / "judgments.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} grades for {len(key)} items -> {d.dir / 'judgments.jsonl'}; labels {dict(collections.Counter(r['label'] for r in rows))}")

    second: dict = {}
    for p in sorted((d.jdir / "verify_out").glob("batch_*.json")) if (d.jdir / "verify_out").exists() else []:
        second.update(read_out(d.jdir / "verify_out", p.name))
    if not second:
        print("no second-judge grades (judge/verify_out) — agreement not computed")
        return
    both = [i for i in second if i in main]
    kinds = {i: ("false_premise" if key[i]["type"] == "false_premise" else "answer") for i in both}
    exact = sum(main[i]["label"] == second[i]["label"] for i in both) / len(both)
    a = [main[i]["label"] == correct_label(kinds[i]) for i in both]
    b = [second[i]["label"] == correct_label(kinds[i]) for i in both]
    out = {"n": len(both), "exact_label_agreement": round(exact, 3),
           "good_vs_not_agreement": round(sum(x == y for x, y in zip(a, b)) / len(both), 3), "kappa_good_vs_not": kappa(a, b),
           "unsupported_agreement": round(sum(main[i]["unsupported"] == second[i]["unsupported"] for i in both) / len(both), 3),
           "by_type": {}}
    for t in sorted({key[i]["type"] for i in both}):
        ids = [i for i in both if key[i]["type"] == t]
        out["by_type"][t] = {"n": len(ids), "exact": round(sum(main[i]["label"] == second[i]["label"] for i in ids) / len(ids), 3)}
    (d.jdir / "agreement.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    dis = [i for i in both if main[i]["label"] != second[i]["label"]]
    lines = [f"# Disagreements between the two judges ({len(dis)} of {len(both)} items)\n"]
    for i in dis[:60]:
        q = d.questions[key[i]["qid"]]
        lines += [f"## {key[i]['qid']} ({key[i]['type']})", f"**Q:** {q['question']}", f"**A:** {items[i]['answer'][:400]}",
                  f"- first judge: **{main[i]['label']}** — {main[i]['reason']}",
                  f"- second judge: **{second[i]['label']}** — {second[i]['reason']}", ""]
    (d.jdir / "disagreements.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"second judge on {out['n']} items: exact agreement {out['exact_label_agreement']:.0%}, correct-vs-not {out['good_vs_not_agreement']:.0%} "
          f"(kappa {out['kappa_good_vs_not']}), unsupported flag {out['unsupported_agreement']:.0%} -> {d.jdir / 'agreement.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["export", "check", "export-verify", "merge"])
    ap.add_argument("--dir", default="artifacts/eval/answers")
    ap.add_argument("--stories", default="artifacts/dataset/stories_clean.jsonl")
    ap.add_argument("--which", choices=["main", "verify"], default="main", help="check: which judge's output")
    ap.add_argument("--items-per-batch", type=int, default=75, help="685 items -> 10 even batches of about 70")
    ap.add_argument("--fraction", type=float, default=0.25, help="export-verify: share of the items for the second judge")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Data(args)
    if args.cmd == "export":
        cmd_export(d, args.items_per_batch)
    elif args.cmd == "check":
        sys.exit(1 if cmd_check(d, args.which) else 0)
    elif args.cmd == "export-verify":
        cmd_export_verify(d, args.fraction, args.items_per_batch)
    else:
        cmd_merge(d)


if __name__ == "__main__":
    main()
