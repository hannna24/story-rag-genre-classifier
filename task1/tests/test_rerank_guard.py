"""The reranker's fp16 overflow guard (src/retrieval/rerank.py), with fake models: no GPU, no download.

On a T4 (no bf16) some models return NaN for a whole fp16 batch; a ranking built from NaN scores is silently wrong.
`Reranker._predict` must then reload the model in fp32 and score again, once, and report the precision it ended on.

Run: python -m unittest discover -s tests
"""
from __future__ import annotations

import math
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "retrieval"))
from rerank import Reranker  # noqa: E402


class FakeModel:
    """Stands in for a sentence-transformers CrossEncoder: fixed scores, or NaN."""

    def __init__(self, scores):
        self.scores, self.calls = scores, 0

    def predict(self, pairs, batch_size=8, show_progress_bar=False):
        self.calls += 1
        return list(self.scores[:len(pairs)])


def make(model, dtype):
    r = Reranker.__new__(Reranker)  # skip __init__: it would load a real model
    r.kind, r.spec, r.ref = "cross-encoder", "cross-encoder:fake/model", "fake/model"
    r.batch_size, r.device, r.dtype, r.model = 8, "cpu", dtype, model
    return r


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.reloaded = []
        fp32 = FakeModel([0.9, 0.1, 0.5])
        fake_module = types.SimpleNamespace(CrossEncoder=lambda ref, device=None, max_length=512: (self.reloaded.append(ref), fp32)[1])
        self._saved = sys.modules.get("sentence_transformers")
        sys.modules["sentence_transformers"] = fake_module  # what `from sentence_transformers import CrossEncoder` finds

    def tearDown(self):
        if self._saved is None:
            sys.modules.pop("sentence_transformers", None)
        else:
            sys.modules["sentence_transformers"] = self._saved

    def test_nan_in_fp16_reloads_in_fp32_and_rescores(self):
        r = make(FakeModel([float("nan")] * 3), "fp16")
        out = r.score("q", ["a", "b", "c"])
        self.assertEqual(out, [0.9, 0.1, 0.5])
        self.assertEqual(r.dtype, "fp32")
        self.assertEqual(self.reloaded, ["fake/model"])

    def test_inf_counts_as_overflow_too(self):
        r = make(FakeModel([1.0, float("inf"), 0.0]), "fp16")
        self.assertTrue(all(math.isfinite(s) for s in r.score("q", ["a", "b", "c"])))
        self.assertEqual(r.dtype, "fp32")

    def test_finite_fp16_scores_are_kept_and_nothing_is_reloaded(self):
        m = FakeModel([0.2, 0.8, 0.4])
        r = make(m, "fp16")
        self.assertEqual(r.score("q", ["a", "b", "c"]), [0.2, 0.8, 0.4])
        self.assertEqual(r.dtype, "fp16")
        self.assertEqual(self.reloaded, [])
        self.assertEqual(m.calls, 1)

    def test_fp32_is_never_reloaded(self):
        r = make(FakeModel([float("nan")] * 3), "fp32")  # nothing to fall back to: the NaNs are returned as they are
        out = r.score("q", ["a", "b", "c"])
        self.assertTrue(all(math.isnan(s) for s in out))
        self.assertEqual(self.reloaded, [])

    def test_empty_input(self):
        self.assertEqual(make(FakeModel([]), "fp16").score("q", []), [])


if __name__ == "__main__":
    unittest.main()
