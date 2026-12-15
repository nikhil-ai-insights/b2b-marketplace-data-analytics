import unittest
import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "week6_deep_dive"

class Week6DeepDiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (OUT / "buyer_rfm_segments.csv").exists():
            from src.deep_dive import run_analysis
            run_analysis(ROOT)

    def test_rfm_covers_all_buyers(self):
        raw = pd.read_csv(ROOT / "data/raw/da_b2b_orders.csv")
        rfm = pd.read_csv(OUT / "buyer_rfm_segments.csv")
        self.assertEqual(raw["buyer_id"].nunique(), len(rfm))
        self.assertEqual(rfm["buyer_id"].nunique(), len(rfm))

    def test_cohort_rates_are_bounded(self):
        cohorts = pd.read_csv(OUT / "quarterly_cohort_retention_rates.csv", index_col=0)
        vals = cohorts.to_numpy().flatten()
        vals = vals[pd.notna(vals)]
        self.assertTrue(((vals >= 0) & (vals <= 1)).all())

    def test_tests_and_effect_sizes_exist(self):
        tests = pd.read_csv(OUT / "statistical_tests.csv")
        self.assertGreaterEqual(len(tests), 6)
        self.assertTrue(tests["p_value"].between(0, 1).all())

    def test_database_views_query(self):
        with sqlite3.connect(OUT / "week6_deep_dive.db") as con:
            n = con.execute("SELECT COUNT(*) FROM v_week6_buyer_segment_value").fetchone()[0]
            self.assertGreater(n, 0)

    def test_expected_chart_files_exist(self):
        for name in ["rfm_segment_revenue.png", "quarterly_cohort_heatmap.png", "category_gmv.png"]:
            self.assertTrue((OUT / "figures" / name).exists())

if __name__ == "__main__":
    unittest.main()
