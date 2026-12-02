"""Story expansion (src/retrieval/story_expansion.py) and its analysis (src/eval/analyze_story_expansion.py), on made-up data:
no index, no model, no GPU. The point is the RULE: it must say yes when an arm really helps and no in each of the ways it can fail
(too small a gain, original questions hurt, one split negative, the control not reproduced), because the real run is expensive and
a wrong verdict would be found only after it.

Run: python -m unittest discover -s tests
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "retrieval"), str(ROOT / "src" / "eval")]
import analyze_hard_set as ah  # noqa: E402
import analyze_story_expansion as ase  # noqa: E402
import story_expansion as se  # noqa: E402

CHUNKS_PER_STORY = 6
E_MAX, A_MAX = 5, 10  # what score_story_expansion.py scores
HELPED_PAIRS = (0, 20, 40, 70, 90)  # of 106 pairs: three in the selection (< 61), two in the held-out part
GOLD_PARA = 2  # chunk i covers paragraphs 2i and 2i+1, so the gold chunk of every story is index 1


class FakeIndex(ah.Index):
    """The parts of the real index the analysis uses (spans, neighbours, tokens); `covers` and `window` are the real ones."""

    def __init__(self):
        self.spans, self.tok, self.prev, self.next = {}, {}, {}, {}
        for sid in list(range(1000, 1100)) + list(range(2000, 2110)):  # 1000s: distractors and the adaptive search's wrong stories; 2000s: gold stories
            for i in range(CHUNKS_PER_STORY):
                cid = f"{sid}_{i:02d}"
                self.spans[cid] = (sid, 2 * i, 2 * i + 1)
                self.tok[cid] = 250
                self.prev[cid] = f"{sid}_{i - 1:02d}" if i else None
                self.next[cid] = f"{sid}_{i + 1:02d}" if i < CHUNKS_PER_STORY - 1 else None


IX = FakeIndex()
BY_STORY = se.chunks_by_story(IX.spans)
DISTRACTORS = [f"{1030 + k}_00" for k in range(4)]


def default_dials(i: int, t: str) -> dict:
    return {"gold_in_pool": t == "original", "story_low": False, "gte_finds": True, "adaptive_finds": False, "flood": False}


def make_rows(n_pairs: int = 20, dials=default_dials, n_selection: int | None = None) -> tuple[list[dict], dict]:
    """Records in the format score_story_expansion.py writes, built with the same story_expansion functions the scorer uses.
    Returns (rows, saved_gte) where saved_gte = the control's own pool scores (a perfect reproduction)."""
    n_selection = n_pairs * 3 // 5 if n_selection is None else n_selection
    rows, saved = [], {}
    for i in range(n_pairs):
        sid = 2000 + i
        for t in ase.TYPES:
            d = {**default_dials(i, t), **dials(i, t)}
            pool = [f"{sid}_00", f"{sid}_02", f"{sid}_03"] + ([f"{sid}_01"] if d["gold_in_pool"] else []) + DISTRACTORS
            low = d["story_low"]
            pool_scores = []
            for c in pool:
                if c in DISTRACTORS:
                    pool_scores.append(0.30)
                elif c == f"{sid}_01":
                    pool_scores.append(0.10 if low else 0.95)
                else:
                    pool_scores.append(0.10 if low else 0.80)
            e_stories = se.story_order(dict(zip(pool, pool_scores)), IX.spans)[:E_MAX]
            a_stories = ([sid] if d["adaptive_finds"] else []) + [1040 + k for k in range(10)]
            a_stories = a_stories[:A_MAX]
            extra = se.new_chunks(pool, e_stories + a_stories, BY_STORY)
            extra_scores = []
            for c in extra:
                if c == f"{sid}_01":
                    extra_scores.append(0.97 if d["gte_finds"] else 0.10)
                elif d["flood"] and IX.spans[c][0] != sid:
                    extra_scores.append(0.99)
                else:
                    extra_scores.append(0.20)
            qid = f"q{i:03d}{t[:2]}"
            rows.append({"qid": qid, "split": "selection" if i < n_selection else "held-out", "set": t, "pair_id": f"p{i}",
                         "story_id": sid, "gold_paragraph": GOLD_PARA, "pool": pool, "pool_scores": pool_scores, "extra": extra,
                         "extra_scores": extra_scores, "e_stories": e_stories, "a_stories": a_stories, "a_conf": 1.1, "a_weight": 5.0,
                         "ms_pool": 400.0, "ms_extra": 100.0, "warm": True})
            saved[qid] = dict(zip(pool, pool_scores))
    return rows, saved


def hard_help(**kw):
    """Dials: on the hard questions the gold chunk is outside the pool (T misses it), the rest as given."""
    return lambda i, t: ({"gold_in_pool": False, **kw} if t != "original" else {})


def analyse(rows, saved, expected=None, matching_adaptive=True):
    """analyse() with the adaptive-reproduction numbers set to what the made-up data gives (the real ones are the 318-question report)."""
    expected = len(rows) if expected is None else expected
    earlier = {}
    for t in ase.TYPES:
        sub = [r for r in rows if r["set"] == t]
        earlier[t] = (round(100 * sum(r["a_stories"][:1] == [r["story_id"]] for r in sub) / len(sub)),
                      round(100 * sum(r["story_id"] in r["a_stories"][:5] for r in sub) / len(sub)))
    with mock.patch.dict(ase.ADAPTIVE_EARLIER, earlier if matching_adaptive else {}, clear=False):
        return ase.analyse(rows, IX, saved, expected)


class HelpersTest(unittest.TestCase):
    def test_chunks_by_story_reading_order_and_no_appendix(self):
        spans = {"7_02": (7, 4, 5), "7_00": (7, 0, 1), "7_01": (7, 2, 3), "8_00": (8, 0, 1)}  # an appendix chunk is simply absent
        self.assertEqual(se.chunks_by_story(spans), {7: ["7_00", "7_01", "7_02"], 8: ["8_00"]})

    def test_story_order_best_chunk_and_stable_ties(self):
        spans = {"1_00": (1, 0, 1), "1_01": (1, 2, 3), "2_00": (2, 0, 1), "3_00": (3, 0, 1), "9_00": (9, 0, 1)}
        scores = {"2_00": 0.5, "1_00": 0.2, "1_01": 0.9, "3_00": 0.5, "x_99": 0.99}  # x_99 is not in spans (an appendix chunk)
        self.assertEqual(se.story_order(scores, spans), [1, 2, 3])  # story 1 by its best chunk; the 0.5 tie keeps story 2 (seen first)

    def test_new_chunks_skips_the_ones_we_have_and_never_repeats(self):
        by = {1: ["1_00", "1_01", "1_02"], 2: ["2_00", "2_01"]}
        self.assertEqual(se.new_chunks(["1_01"], [1, 2, 1], by), ["1_00", "1_02", "2_00", "2_01"])
        self.assertEqual(se.new_chunks([], [99], by), [])

    def test_ranked_is_stable(self):
        self.assertEqual(se.ranked(["a", "b", "c", "d"], {"a": 0.5, "b": 0.9, "c": 0.5, "d": 0.7}), ["b", "d", "a", "c"])

    def test_expand_adds_the_best_stories_only(self):
        pool = ["1000_00", "1030_00"]
        got = se.expand(pool, {"1000_00": 0.9, "1030_00": 0.1}, IX.spans, BY_STORY, 1)
        self.assertEqual(got[:2], pool)
        self.assertEqual({IX.spans[c][0] for c in got[2:]}, {1000})
        self.assertEqual(len(got), 2 + CHUNKS_PER_STORY - 1)  # the 5 other chunks of story 1000 (1000_00 was already there)


class RuleTest(unittest.TestCase):
    def test_e_helps_and_a_does_not(self):
        rows, saved = make_rows(20, hard_help())
        r = analyse(rows, saved)
        self.assertTrue(r["integrity"]["ok"], r["integrity"])
        self.assertTrue(r["verdicts"]["E3"]["beats"], r["verdicts"]["E3"])
        self.assertFalse(r["verdicts"]["A5"]["beats"])
        self.assertEqual(r["goes_forward"], "E3")
        self.assertEqual(r["table"]["T"]["hard"]["hit5"], 0.0)  # the gold chunk was never in the pool
        self.assertEqual(r["table"]["E3"]["hard"]["hit5"], 1.0)
        self.assertEqual(r["table"]["E3"]["original"]["hit5"], 1.0)
        self.assertEqual(r["table"]["A5"]["hard"]["hit5"], 0.0)

    def test_both_help_equally_goes_to_e(self):
        rows, saved = make_rows(20, hard_help(adaptive_finds=True))
        r = analyse(rows, saved)
        self.assertTrue(r["verdicts"]["E3"]["beats"] and r["verdicts"]["A5"]["beats"])
        self.assertFalse(r["a_vs_e"]["beats"])
        self.assertEqual(r["goes_forward"], "E3")  # the simpler arm wins a tie

    def test_a_alone_helps_when_gte_ranks_the_right_story_low(self):
        rows, saved = make_rows(20, hard_help(adaptive_finds=True, story_low=True))
        r = analyse(rows, saved)
        self.assertFalse(r["verdicts"]["E3"]["beats"])  # the gold story is gte's 5th: E3 never reads it
        self.assertTrue(r["verdicts"]["A5"]["beats"])
        self.assertEqual(r["goes_forward"], "A5")
        self.assertEqual(r["table"]["E5"]["hard"]["hit5"], 1.0)  # the exploratory E5 does reach it

    def test_a_better_than_e_both_beat_t(self):
        # E reaches the gold story on half of the hard questions, A on all of them: A beats E by the rule and goes forward
        rows, saved = make_rows(40, lambda i, t: {} if t == "original" else {"gold_in_pool": False, "adaptive_finds": True, "story_low": i % 2 == 0})
        r = analyse(rows, saved)
        self.assertTrue(r["verdicts"]["E3"]["beats"] and r["verdicts"]["A5"]["beats"])
        self.assertTrue(r["a_vs_e"]["beats"], r["a_vs_e"])
        self.assertEqual(r["goes_forward"], "A5")

    def test_no_gain_no_verdict(self):
        rows, saved = make_rows(20, hard_help(gte_finds=False))  # the new chunks exist but gte does not like them
        r = analyse(rows, saved)
        self.assertFalse(r["verdicts"]["E3"]["beats"])
        self.assertFalse(r["verdicts"]["A5"]["beats"])
        self.assertEqual(r["goes_forward"], "none")

    def test_small_gain_below_five_points_fails(self):
        # 106 pairs: E3 helps on 10 of the 212 hard questions (+4.7 points) — below the +5 bar even though p is tiny
        def dials(i, t):
            if t == "original":
                return {}
            helped = i in HELPED_PAIRS  # 5 pairs x 2 hard phrasings = 10 questions, in both splits (the first 61 pairs are the selection)
            return {"gold_in_pool": not helped, "gte_finds": True}
        rows, saved = make_rows(106, dials, 61)
        r = analyse(rows, saved)
        v = r["verdicts"]["E3"]
        self.assertAlmostEqual(v["hard"]["delta"], 10 / 212, places=6)
        self.assertFalse(v["conditions"]["gain"])
        self.assertTrue(v["conditions"]["p"])
        self.assertFalse(v["beats"])

    def test_gain_of_eleven_questions_passes_the_bar(self):
        def dials(i, t):
            if t == "original":
                return {}
            helped = (i in HELPED_PAIRS) or (i == 100 and t == "reworded")  # 11 hard questions
            return {"gold_in_pool": not helped, "gte_finds": True}
        rows, saved = make_rows(106, dials, 61)
        v = analyse(rows, saved)["verdicts"]["E3"]
        self.assertAlmostEqual(v["hard"]["delta"], 11 / 212, places=6)
        self.assertTrue(v["beats"], v["conditions"])

    def test_original_questions_may_lose_two_but_not_three(self):
        def with_flood(n_flood):
            def dials(i, t):
                if t == "original":
                    return {"flood": i < n_flood}  # the extra chunks of other stories outscore the gold chunk
                return {"gold_in_pool": False}
            rows, saved = make_rows(106, dials, 61)
            return analyse(rows, saved)["verdicts"]["E3"]

        two, three = with_flood(2), with_flood(3)
        self.assertAlmostEqual(two["original"]["delta"], -2 / 106, places=6)
        self.assertTrue(two["conditions"]["original"] and two["beats"], two["conditions"])
        self.assertFalse(three["conditions"]["original"])
        self.assertFalse(three["beats"])  # a big hard-question gain does not excuse hurting the original questions

    def test_gain_in_only_one_split_fails(self):
        # E helps only on the selection pairs (the first 12 of 20); the held-out pairs gain nothing
        rows, saved = make_rows(20, lambda i, t: {} if t == "original" else {"gold_in_pool": False, "gte_finds": i < 12})
        v = analyse(rows, saved)["verdicts"]["E3"]
        self.assertGreater(v["hard"]["delta"], 0.5)
        self.assertTrue(v["conditions"]["gain"] and v["conditions"]["p"])
        self.assertFalse(v["conditions"]["splits"])
        self.assertFalse(v["beats"])


class IntegrityTest(unittest.TestCase):
    def test_a_control_that_does_not_reproduce_voids_the_run(self):
        rows, saved = make_rows(20, hard_help())
        scrambled = {q: {c: 1 - s for c, s in sc.items()} for q, sc in saved.items()}  # the saved top 5 is now different
        r = analyse(rows, scrambled)
        self.assertFalse(r["integrity"]["control"]["ok"])
        self.assertFalse(r["integrity"]["ok"])
        self.assertIn("NOT MET", ase.render(r))

    def test_missing_saved_scores_is_not_a_pass(self):
        rows, _ = make_rows(20, hard_help())
        r = analyse(rows, {})
        self.assertFalse(r["integrity"]["control"]["checked"])
        self.assertFalse(r["integrity"]["ok"])

    def test_adaptive_search_that_does_not_reproduce_voids_the_run(self):
        rows, saved = make_rows(20, hard_help())
        r = analyse(rows, saved, matching_adaptive=False)  # the made-up data is nothing like the earlier 84/96, 55/83, 53/76 report
        self.assertFalse(r["integrity"]["adaptive"]["ok"])
        self.assertFalse(r["integrity"]["ok"])

    def test_a_partial_run_is_marked_and_is_never_integrity_ok(self):
        rows, saved = make_rows(20, hard_help())
        r = analyse(rows, saved, expected=ase.FULL)
        self.assertFalse(r["integrity"]["all_scored"])
        self.assertFalse(r["integrity"]["ok"])
        self.assertIn("Partial run", ase.render(r))

    def test_a_candidate_that_was_never_scored_is_an_error_not_a_zero(self):
        rows, saved = make_rows(3, hard_help())
        rows[0]["extra_scores"] = rows[0]["extra_scores"][:-1]
        with self.assertRaises(ValueError):
            analyse(rows, saved)


class ReportTest(unittest.TestCase):
    def test_report_renders_in_every_outcome(self):
        # every branch of render(): E only, both, none, one split missing (a smoke run)
        for dials in (hard_help(), hard_help(adaptive_finds=True), hard_help(gte_finds=False)):
            rows, saved = make_rows(20, dials)
            md = ase.render(analyse(rows, saved))
            for needle in ("## Integrity", "## Verdict by the rule", "recall@5 (the decision measure)", "Paired comparisons", "Cost", "E3: + best 3 stories"):
                self.assertIn(needle, md)
        rows, saved = make_rows(2, hard_help(), n_selection=2)  # no held-out pair at all
        self.assertIn("Partial run", ase.render(analyse(rows, saved, expected=ase.FULL)))

    def test_prompt_and_cost_columns_are_filled(self):
        rows, saved = make_rows(20, hard_help())
        r = analyse(rows, saved)
        self.assertGreater(r["table"]["T"]["hard"]["tok4"], 0)  # prompt sizes are numbers
        self.assertGreater(r["table"]["E3"]["hard"]["extra_median"], 0)
        self.assertEqual(r["table"]["T"]["hard"]["extra_median"], 0)
        self.assertEqual(r["cost"]["ms_pool_median"], 400.0)


if __name__ == "__main__":
    unittest.main()
