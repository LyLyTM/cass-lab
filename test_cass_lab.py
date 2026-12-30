import unittest
from fractions import Fraction as F

import cass_lab as c


class TestSpeedupRange(unittest.TestCase):
    def test_range_width(self):
        self.assertEqual(c.range_width_ratio(c.SPEEDUP_4090), F(27, 11))

    def test_remaining_time(self):
        self.assertEqual(c.remaining_time(c.SPEEDUP_4090[0]), F(25, 66))
        self.assertEqual(c.remaining_time(c.SPEEDUP_4090[1]), F(25, 162))
        self.assertEqual(c.remaining_time(c.SPEEDUP_A6000), F(20, 143))

    def test_time_saved(self):
        self.assertEqual(c.time_saved_pct(c.SPEEDUP_4090[0]), F(2050, 33))
        self.assertEqual(c.time_saved_pct(c.SPEEDUP_4090[1]), F(6850, 81))


class TestMargin(unittest.TestCase):
    def test_competitor_bounds_cross_paired(self):
        lo, hi = c.competitor_speedup_bounds()
        self.assertEqual(lo, F(264, 100) / F(1181, 1000))
        self.assertEqual(hi, F(648, 100) / F(1048, 1000))
        self.assertLess(lo, c.SPEEDUP_4090[0])
        self.assertLess(hi, c.SPEEDUP_4090[1])

    def test_margin_width(self):
        self.assertEqual(c.range_width_ratio(c.MARGIN_OVER_FASTEST), F(181, 48))

    def test_margin_is_not_time_saved(self):
        self.assertEqual(c.margin_as_time_saved_pct(F(48, 10)), F(600, 131))
        self.assertEqual(c.margin_as_time_saved_pct(F(181, 10)), F(18100, 1181))
        for m in c.MARGIN_OVER_FASTEST:
            self.assertLess(c.margin_as_time_saved_pct(m), m)

    def test_sign_test_toy(self):
        self.assertEqual(c.sign_test_toy(c.PANELS), F(1, 1024))
        self.assertEqual(c.sign_test_toy(c.MODEL_GPU_SETTINGS), F(1, 16))


class TestRecurrentCut(unittest.TestCase):
    def test_remaining(self):
        self.assertEqual(c.recurrent_remaining_pct(c.RECURRENT_CUT[0]), F(621, 10))
        self.assertEqual(c.recurrent_remaining_pct(c.RECURRENT_CUT[1]), F(591, 10))

    def test_cut_range_narrow(self):
        self.assertEqual(c.RECURRENT_CUT[1] - c.RECURRENT_CUT[0], F(3))
        self.assertEqual(c.range_width_ratio(c.RECURRENT_CUT), F(409, 379))

    def test_compute_bound_ceiling(self):
        self.assertEqual(c.compute_bound_throughput_ceiling(c.RECURRENT_CUT[1]),
                         F(1000, 591))
        self.assertEqual(c.compute_bound_throughput_ceiling(c.RECURRENT_CUT[0]),
                         F(1000, 621))


class TestA6000(unittest.TestCase):
    def test_above_4090_max(self):
        self.assertGreater(c.SPEEDUP_A6000, c.SPEEDUP_4090[1])
        self.assertEqual(c.a6000_over_4090_max(), F(715, 648))


class TestDenominators(unittest.TestCase):
    def test_panels_per_checkpoint(self):
        self.assertEqual(F(c.PANELS, c.CHECKPOINTS), 2)

    def test_settings_not_full_cross(self):
        # 5 checkpoints x 2 GPUs would be 10; controlled comparison uses 4.
        self.assertLess(c.MODEL_GPU_SETTINGS, c.CHECKPOINTS * 2)


class TestClosureToy(unittest.TestCase):
    def test_naive_ranking_picks_b(self):
        ranked = sorted("ABC", key=c.naive_efficiency, reverse=True)
        self.assertEqual(ranked[0], "B")

    def test_closure_ranking_flips(self):
        ranked = sorted("ABC", key=c.bundle_efficiency, reverse=True)
        self.assertEqual(ranked[0], "A")
        self.assertEqual(c.bundle_efficiency("B"), F(49, 300))
        self.assertEqual(c.bundle_efficiency("C"), F(45, 200))

    def test_scheduled_ancestors_are_free(self):
        self.assertEqual(
            c.bundle_efficiency("B", scheduled=frozenset({"B1", "B2"})),
            F(45, 100))


if __name__ == "__main__":
    unittest.main()
