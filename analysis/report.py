"""Recalculate the thesis tables and figure using only Python's standard library."""
import argparse
import csv
import json
from collections import defaultdict
from html import escape
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {42, 100, 2026}


def rows(filename):
    with (ROOT / "results" / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics():
    cls, seg, paired = defaultdict(dict), {}, defaultdict(dict)
    for r in rows("classification.csv"):
        key = r["model"]
        seed = int(r["seed"])
        if seed in cls[key]:
            raise ValueError(f"Duplicate {key} {seed}")
        cls[key][seed] = {k: float(r[k]) for k in ("accuracy", "macro_f1", "weighted_f1")}
    for model in json.loads((ROOT / "results/segmentation.json").read_text()):
        key = model["model"]
        seg[key] = {int(seed): v for seed, v in model["seeds"].items()}
        for k, expected in model["means"].items():
            values = [v[k] for v in seg[key].values()]
            if not (isclose(mean(values), expected) and isclose(stdev(values), model["sds"][k])):
                raise ValueError(f"Inconsistent summary for {key} {k}")
    for r in rows("hybrid.csv"):
        a, b, delta = (float(r[k]) for k in ("A", "B", "B_minus_A"))
        if not isclose(b - a, delta, abs_tol=1e-10):
            raise ValueError(f"Invalid paired difference in {r}")
        seed = int(r["seed"])
        if seed in paired[r["metric"]]:
            raise ValueError(f"Duplicate pair in {r}")
        paired[r["metric"]][seed] = dict(A=a, B=b, delta=delta)
    if len(cls) != 6 or len(seg) != 7 or not paired:
        raise ValueError("Incomplete benchmark")
    for group in (cls, seg, paired):
        for key, runs in group.items():
            if set(runs) != SEEDS:
                raise ValueError(f"Unexpected seeds for {key}")
    return cls, seg, paired


def values(runs, field):
    return [run[field] for run in runs.values() if run[field] is not None]


def ranked(group, field):
    return sorted(group.items(), key=lambda item: mean(values(item[1], field)), reverse=True)


def figure(cls, seg):
    """Render the observed seed values. Independent scales avoid comparing unlike metrics."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="528" viewBox="0 0 1120 528" role="img">',
             '<title>BRISC test results for six classifiers and seven segmentation baselines</title>',
             '<rect width="1120" height="528" fill="#f6f8fb"/>',
             '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#152e48">']

    def label(x, y, text, size=16, color="#152e48", weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>')

    label(30, 40, "BRISC  /  Official test sets", 25, weight=700)
    label(1090, 40, "Each dot represents one training seed", 16, "#4c6177", anchor="end")
    parts.append('<path d="M30 62H1090 M560 86V458" stroke="#c7d4e0"/>')
    for off, group, field, title, low, high, color in (
        (30, cls, "accuracy", "Classification accuracy", 97.5, 100, "#1867aa"),
        (585, seg, "dice", "Segmentation Dice", .80, .87, "#007761"),
    ):
        label(off, 101, title, 21, color, 700)
        label(off + 500, 101, "Mean", 15, anchor="end")
        left = off + 167
        for i in range(3):
            x = left + 122 * i
            tick = low + (high - low) * i / 2
            label(x, 137, f"{tick:g}%" if low > 1 else f"{tick:.3f}", 13, "#52677b", anchor="middle")
            parts.append(f'<path d="M{x} 151V455" stroke="#d4dfe8"/>')
        for index, (name, runs) in enumerate(ranked(group, field)):
            y = 172 + 44 * index
            scores = [v * (100 if low > 1 else 1) for v in values(runs, field)]
            points = [left + 244 * (v - low) / (high - low) for v in scores]
            label(off, y + 5, name.replace("_Bot", " Bot"), 15, weight=700 if index == 0 else 400)
            parts.append(f'<path d="M{min(points)} {y}H{max(points)}" stroke="{color}" stroke-width="2"/>')
            for x, dy in zip(points, (-4, 0, 4)):
                parts.append(f'<circle cx="{x:.2f}" cy="{y + dy}" r="5" fill="{color}" stroke="white"/>')
            value = f"{mean(scores):.2f}%" if low > 1 else f"{mean(scores):.4f}"
            label(off + 500, y + 5, value, 16, color, 700, "end")
    parts.append('<path d="M30 472H1090" stroke="#c7d4e0"/>')
    label(30, 505, "Seeds 42, 100 and 2026   /   1,000 classification images   /   860 segmentation pairs   /   Different horizontal scales", 15, "#4c6177")
    return "\n".join(parts + ["</g></svg>\n"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="store_true", help="Regenerate docs/benchmark.svg")
    args = parser.parse_args()
    cls, seg, paired = metrics()
    for group, field in ((cls, "accuracy"), (seg, "dice")):
        print(f"\n{field.upper()}   mean +/- sample SD")
        for model, runs in ranked(group, field):
            data = values(runs, field)
            if field == "accuracy":
                print(f"{model:18} {100*mean(data):.2f}% +/- {100*stdev(data):.2f} pp"
                      f"   macro F1 {mean(values(runs, 'macro_f1')):.4f}")
            else:
                speed = values(runs, "images_s")
                print(f"{model:18} {mean(data):.5f} +/- {stdev(data):.5f}"
                      f"   HD95 {mean(values(runs, 'hd95')):.2f} px"
                      f"   {mean(speed):.1f} img/s (n={len(speed)})")
    print("\nPAIRED HYBRID       A         B         B - A")
    for key in ("test_dice", "test_iou", "test_precision", "test_recall", "test_hd95_pixels"):
        print(f"{key:18}", *(f"{mean(values(paired[key], col)):.6f}" for col in ("A", "B", "delta")))
    if args.figure:
        (ROOT / "docs/benchmark.svg").write_bytes(figure(cls, seg).encode())


if __name__ == "__main__":
    main()
