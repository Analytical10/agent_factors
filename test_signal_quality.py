"""只用合成的当日信号和资格表检查覆盖、同分、分组和日期口径。"""
import unittest

import numpy as np
import pandas as pd

from evaluation import assign_groups
from neutralization import neutralize
from signal_quality import check_signal_quality


class SignalQualityTests(unittest.TestCase):
    def sample(self, rows):
        dates = pd.date_range("2023-12-30", periods=len(rows))
        raw = pd.DataFrame(rows, index=dates, dtype=float)
        return raw, pd.DataFrame(True, index=dates, columns=raw.columns)

    def test_continuous_signal_agrees_with_framework(self):
        x, pool = self.sample([np.arange(21), np.arange(21)[::-1]])
        pool.iloc[1, 2] = False
        result = check_signal_quality(x, pool)
        daily = result.daily.loc["raw"]
        groups = assign_groups(x.where(pool))
        for i in range(1, 11):
            np.testing.assert_array_equal(daily[f"Q{i}"], groups.eq(i).sum(axis=1))
        self.assertEqual(daily["finite"].tolist(), [21, 20])
        self.assertEqual(result.summary.at["raw", "complete_group_ratio"], 1)
        self.assertEqual(result.summary.at["raw", "review"], ())

    def test_sparse_signal_and_no_pool_days_stay_in_denominator(self):
        x, pool = self.sample([np.arange(20)] * 4)
        x.iloc[1, 3:] = np.nan
        x.iloc[2] = np.nan
        pool.iloc[3] = False
        result = check_signal_quality(x, pool)
        daily = result.daily.loc["raw"]
        self.assertEqual(daily["empty_groups"].tolist(), [0, 10, 10, 10])
        self.assertEqual(daily["valid_signal"].tolist(), [True, True, False, False])
        self.assertEqual(daily["coverage"].iloc[2], 0)
        self.assertTrue(np.isnan(daily["coverage"].iloc[3]))
        summary = result.summary.loc["raw"]
        self.assertEqual(summary["median_coverage"], 3/20)
        self.assertEqual(summary["valid_day_ratio"], .5)
        self.assertEqual(summary["complete_group_ratio"], .25)
        self.assertEqual(summary["no_signal_days"], 2)
        self.assertEqual(summary["empty_pool_days"], 1)
        self.assertIn("股票覆盖率偏低", summary["review"])
        self.assertEqual(result.yearly.loc[("raw", 2023), "valid_day_ratio"], 1)
        self.assertEqual(result.yearly.loc[("raw", 2024), "valid_day_ratio"], 0)
        self.assertTrue(np.isnan(result.yearly.loc[("raw", 2024), "median_max_tie_ratio"]))

    def test_constants_concentrated_and_distinct_values(self):
        x, pool = self.sample([[0]*20, [3]*20, [0]*19+[1], [np.nan]*19+[1]])
        result = check_signal_quality(x, pool)
        daily = result.daily.loc["raw"]
        self.assertEqual(daily["unique"].tolist(), [1, 1, 2, 1])
        self.assertEqual(daily["valid_signal"].tolist(), [False, False, True, False])
        self.assertEqual(daily["zero_ratio"].tolist(), [1, 0, .95, 0])
        self.assertEqual(daily["max_tie_ratio"].tolist(), [1, 1, .95, 1])
        self.assertEqual(daily["empty_groups"].tolist(), [9, 9, 8, 10])
        self.assertIn("同分集中", result.summary.at["raw", "review"])

    def test_empty_pool_year_has_undefined_coverage(self):
        x, pool = self.sample([np.arange(20)] * 4)
        pool.iloc[2:] = False
        report = check_signal_quality(x, pool)
        year = report.yearly.loc[("raw", 2024)]
        self.assertEqual(year["empty_pool_days"], 2)
        self.assertTrue(np.isnan(year["median_coverage"]))
        self.assertIn("无入池股票可检查覆盖率", year["review"])
        self.assertNotIn("股票覆盖率偏低", year["review"])
        self.assertEqual(year["complete_group_ratio"], 0)

    def test_no_finite_value_does_not_create_a_zero(self):
        x, pool = self.sample([[np.nan, np.inf, -np.inf]])
        report = check_signal_quality(x, pool)
        row = report.daily.loc["raw"].iloc[0]
        self.assertEqual(row["finite"], 0)
        self.assertEqual(row["unique"], 0)
        self.assertTrue(np.isnan(row["zero_ratio"]))
        self.assertTrue(np.isnan(row["max_tie_ratio"]))
        self.assertEqual(row["empty_groups"], 10)
        self.assertIn("无有效值可检查同分", report.summary.at["raw", "review"])

    def test_nonfinite_and_excluded_values_are_ignored(self):
        x, pool = self.sample([[0, 1, 2, np.nan, np.inf, -np.inf, 0]])
        pool.iloc[0, -1] = False
        row = check_signal_quality(x, pool).daily.iloc[0]
        self.assertEqual(row["eligible"], 6)
        self.assertEqual(row["coverage"], .5)
        self.assertEqual(row["zero_ratio"], 1/3)
        self.assertEqual(row["max_tie_ratio"], 1/3)

    def test_industry_singletons_create_empty_middle_groups(self):
        # 九个单股行业的残差均为零，其余十一只属于同一行业。
        x, pool = self.sample([list(range(19)) + [20]])
        industry = x.copy()
        industry.iloc[0] = list(range(1, 10)) + [10]*11
        residual, _ = neutralize(x, cap=x*0+100, industry=industry)
        result = check_signal_quality(x, pool, neutralized=residual)
        self.assertEqual(result.summary.at["raw", "complete_group_ratio"], 1)
        row = result.daily.loc["neutralized"].iloc[0]
        self.assertEqual(row["coverage"], 1)
        self.assertEqual(row["zero_ratio"], 9/20)
        self.assertEqual(row["max_tie_ratio"], 9/20)
        self.assertEqual(row["empty_groups"], 3)
        self.assertEqual([row[f"Q{i}"] for i in range(1, 11)], [2, 2, 2, 0, 0, 9, 0, 1, 2, 2])

    def test_size_adjustment_can_hide_a_rare_event(self):
        # 仅一只股票触发，去除规模暴露后，非事件股票也有不同的残差。
        x, pool = self.sample([[0] * 19 + [1]])
        cap, _ = self.sample([np.arange(1, 21)])
        residual, _ = neutralize(x, cap=cap, industry=x * 0 + 1)
        report = check_signal_quality(x, pool, neutralized=residual)
        self.assertEqual(report.summary.at["raw", "median_coverage"], 1)
        self.assertEqual(report.summary.at["raw", "median_zero_ratio"], .95)
        self.assertIn("同分集中", report.summary.at["raw", "review"])
        self.assertEqual(report.summary.at["neutralized", "complete_group_ratio"], 1)
        self.assertEqual(report.summary.at["neutralized", "median_unique"], 20)

    def test_neutralization_can_remove_a_whole_day(self):
        x, pool = self.sample([np.arange(20), np.arange(20)])
        residual = x.copy()
        residual.iloc[0] = np.nan
        residual.iloc[1, :4] = np.nan
        result = check_signal_quality(x, pool, neutralized=residual)
        self.assertEqual(result.daily.loc["neutralized", "finite"].tolist(), [0, 16])
        self.assertEqual(result.summary.at["neutralized", "median_coverage"], .4)
        self.assertEqual(result.summary.at["raw", "median_coverage"], 1)
        self.assertEqual(result.summary.at["neutralized", "valid_day_ratio"], .5)

    def test_reference_values_are_inclusive_and_advisory(self):
        x, pool = self.sample([np.arange(100)]*20)
        x.iloc[:, 90:] = np.nan
        x.iloc[18, 2:] = np.nan
        x.iloc[19] = np.nan
        summary = check_signal_quality(x, pool).summary.loc["raw"]
        self.assertEqual(summary["median_coverage"], .90)
        self.assertEqual(summary["valid_day_ratio"], .95)
        self.assertEqual(summary["complete_group_ratio"], .90)
        self.assertEqual(summary["review"], ())
        x, pool = self.sample([[1, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
        result = check_signal_quality(x, pool)
        self.assertEqual(result.summary.at["raw", "median_max_tie_ratio"], .20)
        self.assertNotIn("同分集中", result.summary.at["raw", "review"])
        self.assertIn("完整分组日偏少", result.summary.at["raw", "review"])

    def test_daily_metrics_are_causal_and_inputs_unchanged(self):
        x, pool = self.sample([np.arange(20)]*3)
        x.iloc[1, 0] = np.inf
        orig, original_pool = x.copy(), pool.copy()
        short = check_signal_quality(x.iloc[:2], pool.iloc[:2])
        long = check_signal_quality(x, pool)
        pd.testing.assert_frame_equal(short.daily, long.daily.iloc[:2])
        pd.testing.assert_frame_equal(x, orig)
        pd.testing.assert_frame_equal(pool, original_pool)

    def test_invalid_masks_and_axes_fail_before_analysis(self):
        x, pool = self.sample([np.arange(10)]*2)
        missing = pool.astype("boolean")
        missing.iloc[1, 1] = pd.NA
        for bad in [pool.astype(int), missing, pool.iloc[::-1], pool.iloc[:, ::-1]]:
            with self.subTest(dtype=bad.dtypes.iloc[0]), self.assertRaises(ValueError):
                check_signal_quality(x, bad)
        with self.assertRaises(ValueError):
            check_signal_quality(x, pool, neutralized=x.iloc[:, :-1])
        with self.assertRaises(ValueError):
            check_signal_quality(x.iloc[:0], pool.iloc[:0])
        with self.assertRaises(TypeError):
            check_signal_quality(x.astype(str), pool)
        with self.assertRaises(ValueError):
            check_signal_quality(x.mask(x == 1), pool, neutralized=x)
        x.columns = pool.columns = [0]*10
        with self.assertRaises(ValueError):
            check_signal_quality(x, pool)


if __name__ == "__main__":
    unittest.main()
