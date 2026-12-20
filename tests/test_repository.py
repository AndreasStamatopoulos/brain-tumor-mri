"""Offline checks for the released benchmark. No training dependencies required."""
import hashlib
import json
from statistics import mean
import unittest
import xml.etree.ElementTree as ET

import run
from analysis.report import ROOT, figure, metrics, ranked, values


class RepositoryTests(unittest.TestCase):
    def test_classification(self):
        cls, _, _ = metrics()
        name, rows = ranked(cls, "accuracy")[0]
        self.assertEqual(name, "Swin-Tiny")
        self.assertAlmostEqual(mean(values(rows, "accuracy")), 1 - 16 / 3000)
        self.assertTrue(all(0 <= v <= 1 for runs in cls.values()
                            for row in runs.values() for v in row.values()))

    def test_segmentation(self):
        _, seg, _ = metrics()
        name, rows = ranked(seg, "dice")[0]
        self.assertEqual(name, "Swin-Unet")
        self.assertAlmostEqual(mean(values(rows, "dice")), 0.86328, places=5)
        for key, runs in seg.items():
            n = 2 if key in ("U-Net", "ResNet34-U-Net") else 3
            self.assertEqual(len(values(runs, "images_s")), n)
            for r in runs.values():
                self.assertEqual(r["n"], 860)
                self.assertEqual(r["hd95_valid"] + r["empty_prediction"], 860)
                self.assertTrue(0 <= r["iou"] <= r["dice"] <= 1)

    def test_paired_results(self):
        _, _, paired = metrics()
        self.assertTrue(all(v > 0 for v in values(paired["test_dice"], "delta")))
        self.assertEqual(sum(v < 0 for v in values(paired["test_hd95_pixels"], "delta")), 2)
        self.assertAlmostEqual(mean(values(paired["test_dice"], "delta")), .001174, places=6)

    def test_figure(self):
        cls, seg, _ = metrics()
        svg = figure(cls, seg)
        root = ET.fromstring(svg)
        cells = root.findall(".//{http://www.w3.org/2000/svg}rect")[1:]
        self.assertEqual(len(cells), 39)
        labels = [node.text for node in root.findall(".//{http://www.w3.org/2000/svg}text")]
        for row in cls.values():
            for score in values(row, "accuracy"):
                self.assertIn(f"{100 * score:.2f}", labels)
        for row in seg.values():
            for score in values(row, "dice"):
                self.assertIn(f"{score:.4f}", labels)
        self.assertEqual(svg, (ROOT / "docs/benchmark.svg").read_text(encoding="utf-8"))

    def test_split_indices(self):
        spec = json.loads((ROOT / "data/splits.json").read_text())
        self.assertEqual(set(spec), {"42", "100", "2026"})
        for entry in spec.values():
            indices = entry["validation_indices"]
            self.assertEqual(len(indices), 786)
            self.assertEqual(len(set(indices) & set(range(3933))), 786)

    def test_launchers(self):
        self.assertEqual(len(run.MODELS), 13)
        for key, path in run.MODELS.items():
            self.assertTrue(path.is_file())
            self.assertIn(str(path), run.command(key, 100, "all"))
        with self.assertRaises(ValueError):
            run.command("resnet50", 42, "preflight")

    def test_pairing(self):
        hashes = json.loads((ROOT / "hybrid/b/reference_a_source_hashes.json").read_text())
        for name, digest in hashes.items():
            self.assertEqual(hashlib.sha256((ROOT / "hybrid/a" / name).read_bytes()).hexdigest(), digest)
        for name in ("hybrid_model.py", "segmentation_data.py", "segmentation_metrics.py"):
            self.assertEqual((ROOT / "hybrid/a" / name).read_bytes(), (ROOT / "hybrid/b" / name).read_bytes())

    def test_code_and_notebooks(self):
        for folder in ("analysis", "classification", "segmentation", "data", "hybrid", "tests"):
            for path in (ROOT / folder).rglob("*.py"):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")
        notebooks = list((ROOT / "classification").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 2)
        for path in notebooks:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    self.assertFalse(cell["outputs"])
                    compile("".join(cell["source"]), str(path), "exec")


if __name__ == "__main__":
    unittest.main()
