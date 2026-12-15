"""Basic reproducibility and data sanity tests; run: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline  # noqa: E402


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = pipeline.run_pipeline()

    def test_expected_record_counts(self):
        m = self.result["metrics"].set_index("metric")["value"]
        self.assertEqual(int(m["customer_profiles"]), 200)
        self.assertEqual(int(m["catalogue_products"]), 50)
        self.assertEqual(int(m["b2b_order_records"]), 600)

    def test_data_quality_flags(self):
        q = self.result["quality"].set_index("check")["issue_count"]
        self.assertEqual(int(q["invalid_purchase_date_sequence"]), 42)
        self.assertEqual(int(q["return_quantity_exceeds_order_quantity"]), 2)

    def test_no_claim_of_lead_model(self):
        m = self.result["metrics"].set_index("metric")["value"]
        self.assertEqual(m["lead_model_auc"], "Not calculable")


if __name__ == "__main__":
    unittest.main()
