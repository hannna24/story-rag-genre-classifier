"""
prune.py — sentence-level pruning of the answer context (Task 3, T3-2; OFF by default)
=====================================================================================
Why: the answer model reads ~830 context tokens per detail question and prompt reading is the biggest
CPU cost (16 s). Step 5c cut whole chunks (k 4 → 2); this cuts sentences inside the chunks that remain.

Rule: score each sentence by the summed IDF of the question's content words it contains (IDF over all
chunks), keep the `top_m` best sentences plus the sentence on each side of them (pronouns and "he said"
need their neighbour), in the original order, with paragraph breaks kept. Passages that would end up
empty are kept whole, so the model never gets a blank passage.

Measured offline (task3/docs/step8_prune_context.md): top 8 removes 43% of the context tokens and keeps
the gold paragraph intact in 91% of questions. Whether answers stay as good is decided by the LLM run on
the 21 detail cases, not by that proxy. Task 1 (GPU) never enables it: Chatbot(prune_top=None) is the default.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "indexing"))
from story_utils import split_sentences  # noqa: E402

STOP = set("""a an the of and or to in on at by for with from as is are was were be been being it its this that these
those he she they them his her their him who whom whose what which when where why how did do does done has have had not
no yes can could would should will shall may might about into over after before than then there here also any some
all each both more most other such only own same so too very s t just you your i we our us me my""".split())


def _words(s: str) -> list[str]:
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP and len(w) > 1]


class ContextPruner:
    def __init__(self, ix, top_m: int):
        self.top_m = top_m
        self.df: dict[str, int] = {}
        self.n = 0
        for (t,) in ix.db.execute("SELECT text FROM chunks"):
            self.n += 1
            for w in set(_words(t)):
                self.df[w] = self.df.get(w, 0) + 1

    def _idf(self, w: str) -> float:
        return math.log((self.n + 1) / (self.df.get(w, 0) + 1)) + 1.0

    def prune(self, texts: list[str], question: str) -> list[str]:
        qw = set(_words(question))
        units = []  # [passage, paragraph, sentence, score]
        for pi, text in enumerate(texts):
            for pj, para in enumerate(re.split(r"\n\s*\n", text)):
                for sent in split_sentences(para):
                    units.append([pi, pj, sent, sum(self._idf(w) for w in set(_words(sent)) if w in qw)])
        best = sorted(range(len(units)), key=lambda i: -units[i][3])[:self.top_m]
        keep = {j for i in best for j in (i - 1, i, i + 1) if 0 <= j < len(units)}
        out = []
        for pi, text in enumerate(texts):
            paras, cur = [], None
            for i, (a, b, sent, _) in enumerate(units):
                if a != pi or i not in keep:
                    continue
                if b != cur:
                    paras.append([])
                    cur = b
                paras[-1].append(sent)
            kept = "\n\n".join(" ".join(p) for p in paras)
            out.append(kept if kept.strip() else text)
        return out
