import unittest
from inference import train_demo, cohort_summary
class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.model, cls.metrics = train_demo()
    def test_bounds(self):
        r=cohort_summary(self.model,5,4,3)
        self.assertTrue(0<=r["mean_score"]<=1)
        self.assertAlmostEqual(r["expected_count"],200*r["mean_score"])
    def test_repeat(self):
        self.assertEqual(cohort_summary(self.model,5,4,3),cohort_summary(self.model,5,4,3))
    def test_threshold(self):
        self.assertEqual(cohort_summary(self.model,5,4,3,threshold=0)["above_threshold"],200)
        self.assertEqual(cohort_summary(self.model,5,4,3,threshold=1)["above_threshold"],0)
    def test_invalid(self):
        for args in [(16,4,3),(5,-1,3),(5,4,6),(float("nan"),4,3)]:
            with self.assertRaises(ValueError): cohort_summary(self.model,*args)
    def test_small_cohort(self):
        with self.assertRaises(ValueError): cohort_summary(self.model,5,4,3,n=1)
    def test_holdout(self):
        self.assertEqual(self.metrics["test_records"],400)
        self.assertTrue(0<=self.metrics["brier"]<=1)
if __name__=="__main__": unittest.main()
