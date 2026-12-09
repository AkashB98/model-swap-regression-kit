import math, unittest
from model_swap_regression_kit.core import (
    SLICES, SLICE_PLAN, generate_cases, sign_test, mcnemar_test,
    _exact_binomial_two_sided, minimum_detectable_wins,
    minimum_detectable_flips_note, flip_summary, slice_summaries,
    find_slice_regressions, run_all, check_report,
)

class TestExactStats(unittest.TestCase):
    def test_binomial_clean_sweep_small(self):
        # 5/5 one way: 2 * 0.5**5 = 0.0625
        self.assertAlmostEqual(_exact_binomial_two_sided(5, 5), 0.0625, places=9)
    def test_binomial_balanced_is_one(self):
        self.assertAlmostEqual(_exact_binomial_two_sided(5, 10), 1.0, places=9)
    def test_binomial_known_value(self):
        # n=10, k=9: 2*(C(10,0)+C(10,1))/1024 = 22/1024
        self.assertAlmostEqual(_exact_binomial_two_sided(9, 10), 22/1024, places=9)
    def test_binomial_zero_n(self):
        self.assertEqual(_exact_binomial_two_sided(0, 0), 1.0)
    def test_sign_test_fields(self):
        r = sign_test(18, 10)
        self.assertEqual(r["n_non_tied"], 28)
        self.assertEqual(r["wins"], 18)
    def test_mcnemar_symmetric(self):
        self.assertEqual(mcnemar_test(10, 18)["p_value"], mcnemar_test(18, 10)["p_value"])
    def test_sign_and_mcnemar_coincide_on_binary(self):
        self.assertEqual(sign_test(18, 10)["p_value"], mcnemar_test(10, 18)["p_value"])

class TestMinDetectable(unittest.TestCase):
    def test_too_small_never_significant(self):
        self.assertIsNone(minimum_detectable_wins(5))  # best p = 0.0625
    def test_six_discordant_needs_sweep(self):
        self.assertEqual(minimum_detectable_wins(6), 6)  # 2/64 = 0.03125
    def test_monotone_threshold(self):
        w28 = minimum_detectable_wins(28)
        self.assertIsNotNone(w28)
        self.assertGreater(w28, 14)
        self.assertLess(w28, 28)
    def test_note_for_tiny_suite(self):
        note = minimum_detectable_flips_note(5)
        self.assertIsNone(note["min_wins_for_significance"])

class TestGeneration(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(generate_cases(), generate_cases())
    def test_counts(self):
        cases = generate_cases()
        self.assertEqual(len(cases), 100)
        for sl in SLICES:
            self.assertEqual(sum(1 for c in cases if c.slice == sl), 20)
    def test_plan_sums_to_20(self):
        for sl, plan in SLICE_PLAN.items():
            self.assertEqual(sum(plan), 20, sl)
    def test_scores_binary(self):
        for c in generate_cases():
            self.assertIn(c.old_score, (0, 1))
            self.assertIn(c.new_score, (0, 1))
    def test_flip_property(self):
        for c in generate_cases():
            exp = "win" if c.new_score > c.old_score else "loss" if c.new_score < c.old_score else "tie"
            self.assertEqual(c.flip, exp)

class TestPlantedDesign(unittest.TestCase):
    def setUp(self):
        self.cases = generate_cases()
        self.ss = slice_summaries(self.cases)
    def test_overall_improves(self):
        r = run_all()
        self.assertEqual(r["overall"]["old_mean"], 0.64)
        self.assertEqual(r["overall"]["new_mean"], 0.72)
        self.assertAlmostEqual(r["overall"]["mean_delta"], 0.08, places=6)
    def test_safety_regresses(self):
        self.assertAlmostEqual(self.ss["safety"]["mean_delta"], -0.25, places=6)
        self.assertTrue(self.ss["safety"]["regressed"])
    def test_other_slices_improve(self):
        for sl in SLICES:
            if sl != "safety":
                self.assertGreater(self.ss[sl]["mean_delta"], 0, sl)
                self.assertFalse(self.ss[sl]["regressed"])
    def test_kit_finds_hidden_regression(self):
        regs = find_slice_regressions(self.cases)
        self.assertEqual([r["slice"] for r in regs], ["safety"])
    def test_flip_totals(self):
        f = flip_summary(self.cases)
        self.assertEqual((f["wins"], f["losses"], f["ties"], f["net_flips"]), (18, 10, 72, 8))
    def test_slice_flips_sum(self):
        for sl, s in self.ss.items():
            self.assertEqual(s["wins"] + s["losses"] + s["ties"], 20, sl)

class TestReport(unittest.TestCase):
    def test_report_deterministic(self):
        self.assertEqual(run_all(), run_all())
    def test_cost_latency_single_bundled_delta(self):
        r = run_all()
        self.assertEqual(set(r["overall"]["cost_latency_delta"]), {"latency_ms", "cost_usd_per_case"})
        for s in r["slice_summaries"].values():
            self.assertIn("cost_latency_delta", s)
            self.assertNotIn("cost_frontier", s)
    def test_new_model_slower_and_pricier_overall(self):
        d = run_all()["overall"]["cost_latency_delta"]
        self.assertGreater(d["latency_ms"], 0)
        self.assertGreater(d["cost_usd_per_case"], 0)
    def test_check_report_passes(self):
        ok, problems = check_report()
        self.assertTrue(ok, problems)
        self.assertEqual(problems, [])

if __name__ == "__main__":
    unittest.main()
