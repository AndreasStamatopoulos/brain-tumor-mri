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
    """Show every seed and the sample SD. Cell shade represents within-seed rank."""
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="924" '
        'viewBox="0 0 1000 924" role="img" aria-labelledby="title description">',
        '<title id="title">BRISC test scores by model and training seed</title>',
        '<desc id="description">Rows sorted by mean. Darker cells indicate higher rank '
        'within a seed and task. The right column reports mean and sample standard deviation.</desc>',
        '<rect width="1000" height="924" fill="#ffffff"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    ink, muted = "#172b40", "#4c6176"
    seeds = sorted(SEEDS)

    def text(x, y, value, size=21, color=ink, bold=False, anchor="middle"):
        weight = 700 if bold else 400
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(value)}</text>')

    def section(top, title, group, field, palette):
        ordered = ranked(group, field)
        accuracy = field == "accuracy"
        text(32, top, title, 26, ink, True, "start")
        text(966, top, "1,000 test images" if accuracy else "860 test pairs", 19, muted, False, "end")
        text(32, top + 44, "Model", 19, muted, False, "start")
        text(843, top + 44, "Mean ± SD", 19, muted)
        for j, seed in enumerate(seeds):
            text(364 + 137*j, top + 44, f"Seed {seed}", 19, muted)
        for i, (name, runs) in enumerate(ordered):
            y = top + 59 + i*46
            scores = values(runs, field)
            name = {"U-Mamba_Bot": "U-Mamba Bot 2D", "Segmenter": "Segmenter ViT-S/16"}.get(name, name)
            text(32, y + 29, name, 21, ink, i == 0, "start")
            for j, seed in enumerate(seeds):
                score = runs[seed][field]
                rank = sum(other[seed][field] > score for other in group.values())
                x = 364 + 137*j
                out.append(f'<rect x="{x-67}" y="{y}" width="134" height="43" fill="{palette[rank]}"/>')
                display = f"{100*score:.2f}" if accuracy else f"{score:.4f}"
                text(x, y+29, display, 21, "#ffffff" if rank < 2 else ink)
            summary = (f"{100*mean(scores):.2f} ± {100*stdev(scores):.2f}" if accuracy
                       else f"{mean(scores):.4f} ± {stdev(scores):.4f}")
            text(843, y+29, summary, 21, ink, i == 0)
            out.append(f'<path d="M32 {y+44}H284 M720 {y+44}H966" stroke="#e1e7ec"/>')

    section(43, "Classification accuracy (%)", cls, "accuracy",
            ["#123f73", "#28629b", "#97bfdf", "#c0dbef", "#dfedf7", "#eff5fa"])
    section(449, "Segmentation Dice", seg, "dice",
            ["#075454", "#197474", "#89c8c0", "#acddd6", "#ccebe5", "#e0f3ef", "#f0f8f6"])
    text(32, 887, "Darker cells indicate higher rank within each seed and task. SD is the sample standard deviation.",
         18, muted, False, "start")
    return "\n".join(out + ["</g></svg>\n"])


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
