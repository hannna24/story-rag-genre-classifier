"""The rule of docs/task1_reranker_regression.md (src/eval/analyze_regression_check.py), on made-up case results: no model, no GPU.
The rule decides whether gte may replace bge for good, so each way it can say no (R1, R2, integrity) and the boundaries of R1 and R2 are
checked here before the real run exists.

Run: python -m unittest discover -s tests
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "eval"))
import analyze_regression_check as arc  # noqa: E402

BGE, GTE = arc.BGE, arc.GTE
OLD = [f"c{i:03d}" for i in range(40)]  # the 40 cases of the first check


def family(i: int) -> str:
    if 40 <= i < 50:
        return "out_of_scope"
    if 50 <= i < 68:
        return "unanswerable"
    if 68 <= i < 71:
        return "unanswerable_in_story"  # 31 refusal cases in all (the full suite's number)
    return "detail_scoped"


def make(n: int = 290, bge_fail=(), gte_fail=(), old_fail_bge=(1, 2), old_fail_gte=(1, 2, 3, 4), errors=(), drop=None):
    """Result rows of the two systems. By default the 40 old cases give the first check's counts (bge 38, gte 36)."""
    ids = [f"c{i:03d}" for i in range(n)]
    fail = {BGE: {f"c{i:03d}" for i in old_fail_bge} | set(bge_fail), GTE: {f"c{i:03d}" for i in old_fail_gte} | set(gte_fail)}
    rows = {}
    for s in (BGE, GTE):
        rows[s] = []
        for i, q in enumerate(ids):
            if drop == (s, q):
                continue
            ok = q not in fail[s]
            rows[s].append({"qid": q, "family": family(i), "pass": ok, "error": "RuntimeError: x" if (s, q) in errors else None,
                            "turns": [f"question {q}"], "routed": "detail", "answer_text": f"{s[:3]} answer to {q}", "ms_total": 9000 + i,
                            "over_refusal": False})
    return rows, ids


def run(**kw):
    rows, ids = make(**kw)
    return arc.analyse(rows, ids, set(OLD))


def ids(*xs):
    return [f"c{i:03d}" for i in xs]


class MarginTest(unittest.TestCase):
    def test_two_and_a_half_percent_in_whole_cases(self):
        self.assertEqual([arc.margin(n) for n in (40, 81, 290)], [1, 2, 7])


class R1Test(unittest.TestCase):
    def test_exactly_seven_fewer_on_290_is_met_eight_is_not(self):
        # bge fails the 2 old cases + 10 more; gte fails its 4 old ones + (10 + 3) more = 7 passes fewer than bge
        seven = run(bge_fail=ids(100, *range(101, 110)), gte_fail=ids(100, *range(101, 110), 110, 111, 112, 113, 114))
        self.assertEqual(seven["passed"][BGE] - seven["passed"][GTE], 2 + 5)
        self.assertTrue(seven["r1"]["ok"])
        eight = run(bge_fail=ids(100, *range(101, 110)), gte_fail=ids(100, *range(101, 110), 110, 111, 112, 113, 114, 115))
        self.assertEqual(eight["passed"][BGE] - eight["passed"][GTE], 8)
        self.assertFalse(eight["r1"]["ok"])

    def test_the_first_check_would_have_failed_by_the_same_rule(self):
        r = run(n=40)  # bge 38, gte 36 on 40 cases: margin 1, so gte needs 37
        self.assertEqual((r["passed"][BGE], r["passed"][GTE], r["margin"]), (38, 36, 1))
        self.assertFalse(r["r1"]["ok"])

    def test_gte_better_than_bge_is_fine(self):
        r = run(bge_fail=ids(100, 101, 102, 103, 104, 105), gte_fail=())
        self.assertTrue(r["r1"]["ok"])


class R2Test(unittest.TestCase):
    def test_two_more_refusal_failures_is_met_three_is_not(self):
        two = run(bge_fail=ids(45), gte_fail=ids(45, 46, 55))  # bge fails 1 refusal case, gte 3
        self.assertEqual((two["r2"]["n"], two["r2"]["extra"]), (31, 2))
        self.assertTrue(two["r2"]["ok"])
        three = run(bge_fail=ids(45), gte_fail=ids(45, 46, 55, 69))
        self.assertEqual(three["r2"]["extra"], 3)
        self.assertFalse(three["r2"]["ok"])

    def test_failures_outside_the_refusal_families_do_not_count_for_r2(self):
        r = run(gte_fail=ids(120, 121, 122, 123, 124))  # 5 more failures in detail_scoped
        self.assertTrue(r["r2"]["ok"])
        self.assertTrue(r["r1"]["ok"])  # 5 fewer passes is inside the margin of 7


class VerdictTest(unittest.TestCase):
    def test_gte_for_good_only_when_everything_holds(self):
        self.assertTrue(run()["verdict"]["gte_for_good"])
        self.assertFalse(run(gte_fail=ids(*range(100, 108)))["verdict"]["gte_for_good"])          # R1: 8 fewer
        self.assertFalse(run(gte_fail=ids(45, 46, 47))["verdict"]["gte_for_good"])                # R2: 3 more refusal failures

    def test_the_old_gap_on_81_cases_sits_exactly_on_the_margin(self):
        r = run(n=81)  # the 40 old cases already put gte 2 behind; the margin on 81 is 2 -> met, if nothing else goes wrong
        self.assertEqual((r["passed"][BGE] - r["passed"][GTE], r["margin"]), (2, 2))
        self.assertTrue(r["r1"]["ok"])
        self.assertTrue(r["integrity"]["ok"])  # the old counts are reproduced
        self.assertTrue(r["verdict"]["gte_for_good"])

    def test_the_old_gap_on_81_cases_plus_one_more_failure_is_rejected(self):
        r = run(n=81, gte_fail=ids(75))
        self.assertFalse(r["r1"]["ok"])
        self.assertFalse(r["verdict"]["gte_for_good"])


class IntegrityTest(unittest.TestCase):
    def test_a_missing_case_voids_the_run_and_is_said_in_the_report(self):
        rows, expected = make(drop=(GTE, "c200"))
        r = arc.analyse(rows, expected, set(OLD))
        self.assertFalse(r["integrity"]["all_ran"])
        self.assertFalse(r["integrity"]["ok"])
        self.assertFalse(r["verdict"]["gte_for_good"])
        self.assertIn("Incomplete", arc.render(r))

    def test_a_suite_with_repeated_ids_voids_the_run(self):
        rows, expected = make()
        r = arc.analyse(rows, expected + [expected[10]], set(OLD))  # one id listed twice: the analysis would silently lose a case
        self.assertEqual(r["integrity"]["duplicate_ids"], 1)
        self.assertFalse(r["integrity"]["ok"])
        self.assertIn("repeated", arc.render(r))

    def test_an_error_row_voids_the_run(self):
        r = run(errors={(GTE, "c150")})
        self.assertFalse(r["integrity"]["no_errors"])
        self.assertFalse(r["verdict"]["gte_for_good"])

    def test_the_old_cases_must_reproduce_within_one(self):
        self.assertTrue(run(old_fail_bge=(1, 2, 3), old_fail_gte=(1, 2, 3, 4, 5))["integrity"]["old_ok"])        # 37 and 35: one off each
        self.assertFalse(run(old_fail_bge=(), old_fail_gte=(1, 2, 3, 4))["integrity"]["old_ok"])                 # bge 40: two off
        self.assertFalse(run(old_fail_bge=(1, 2), old_fail_gte=(1, 2, 3, 4, 5, 6))["integrity"]["old_ok"])       # gte 34: two off

    def test_a_partial_suite_cannot_pass_integrity(self):
        rows, ids_ = make(n=20)  # the 40 old cases are not all there
        r = arc.analyse(rows, ids_, set(OLD))
        self.assertFalse(r["integrity"]["old_checked"])
        self.assertFalse(r["integrity"]["ok"])


class ReportTest(unittest.TestCase):
    def test_report_renders_with_and_without_flips(self):
        for kw in ({}, {"gte_fail": ids(45, 46, 47, 48)}, {"bge_fail": ids(60), "gte_fail": ()}):
            md = arc.render(run(**kw))
            for needle in ("## Integrity", "## Verdict by the rule", "## Pass counts by family", "R1, overall", "R2, the"):
                self.assertIn(needle, md)
        md = arc.render(run(gte_fail=ids(45)))
        self.assertIn("## The cases that differ", md)
        self.assertIn("c045", md)

    def test_flips_name_the_winner(self):
        r = run(bge_fail=ids(60), gte_fail=ids(45))
        winners = {f["qid"]: f["winner"] for f in r["flips"]}
        self.assertEqual(winners["c060"], "gte")   # bge failed it
        self.assertEqual(winners["c045"], "bge")   # gte failed it
        self.assertEqual((r["mcnemar"]["bge_only"], r["mcnemar"]["gte_only"]), (1 + 2, 1))  # the old cases c003 / c004 are bge-only too


if __name__ == "__main__":
    unittest.main()
