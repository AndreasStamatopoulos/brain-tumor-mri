"""Regression checks for the post-thesis analysis."""
import unittest
from analysis.sensitivity import ROOT, SEEDS, dice, load, tables


class SensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.models = load()
        cls.kept = [r for r in cls.rows if not r["shared"]]

    def test_retained_ranking(self):
        def rank(group):
            return sorted(self.models, key=lambda m: dice(group, m), reverse=True)

        self.assertEqual(len(self.kept), 853)
        self.assertEqual(rank(self.rows), rank(self.kept))
        self.assertAlmostEqual(dice(self.kept, "Swin-Unet"), .8626805, places=7)
        for seed in SEEDS:
            self.assertGreater(dice(self.kept, "Hybrid B", [seed]),
                               dice(self.kept, "Hybrid A", [seed]))

    def test_repeated_misses(self):
        small = [r for r in self.kept if r["reference_pixels"] <= 250]
        self.assertEqual(len(small), 125)
        for group, expected in [(small, 6), (self.kept, 11)]:
            self.assertEqual(sum(all(r[f"Swin-Unet_{s}"] == 0 for s in SEEDS)
                                 for r in group), expected)

    def test_appendix_tables(self):
        appendix = (ROOT / "docs/appendix.md").read_text(encoding="utf-8")
        for table in tables(self.rows, self.models):
            self.assertIn(table, appendix)
