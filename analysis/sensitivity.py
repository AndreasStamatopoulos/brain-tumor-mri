"""Recompute the post-thesis sensitivity and mask-size tables from saved Dice."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean

if __package__:
    from .report import ROOT, SEEDS, metrics
else:
    from report import ROOT, SEEDS, metrics


def load(path=ROOT / "results/slice_dice.csv"):
    """Match every run to the original summary before filtering any rows."""
    _, baselines, hybrid = metrics()
    expected = {f"{m}_{s}": r["dice"] for m, runs in baselines.items() for s, r in runs.items()}
    for variant in "AB":
        for seed in SEEDS:
            expected[f"Hybrid {variant}_{seed}"] = hybrid["test_dice"][seed][variant]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = {"position", "shared", "reference_pixels", *expected}
        if set(reader.fieldnames) != fields or len(reader.fieldnames) != len(fields):
            raise ValueError("Unexpected columns")
        rows = list(reader)
    if len(rows) != 860:
        raise ValueError("Expected 860 rows")
    for pos, row in enumerate(rows, 1):
        if None in row or int(row["position"]) != pos or row["shared"] not in ("0", "1"):
            raise ValueError(f"Invalid record at {pos}")
        row["shared"] = int(row["shared"])
        row["reference_pixels"] = int(row["reference_pixels"])
        if not 0 < row["reference_pixels"] <= 224**2:
            raise ValueError(f"Invalid mask size at {pos}")
        for key in expected:
            row[key] = float(row[key])
            if not 0 <= row[key] <= 1:
                raise ValueError(f"Invalid Dice at {pos}, {key}")
    if sum(r["shared"] for r in rows) != 7:
        raise ValueError("Expected seven shared test images")
    for key, score in expected.items():
        if abs(mean(r[key] for r in rows) - score) > 1e-10:
            raise ValueError(f"Original mean differs for {key}")
    return rows, list(baselines) + ["Hybrid A", "Hybrid B"]


def verify_flags(rows, data):
    root = data / "segmentation_task"
    train, test = [sorted((root / part / "images").glob("*.jpg")) for part in ("train", "test")]
    if len(train) != 3933 or len(test) != len(rows):
        raise ValueError("Expected BRISC 2025 segmentation JPGs")
    seen = {sha256(p.read_bytes()).digest() for p in train}
    for path, row in zip(test, rows):
        if (sha256(path.read_bytes()).digest() in seen) != row["shared"]:
            raise ValueError(f"Overlap mismatch at position {row['position']}")


def dice(rows, model, seeds=sorted(SEEDS)):
    return mean(mean(r[f"{model}_{seed}"] for r in rows) for seed in seeds)


def tables(rows, models):
    kept = [r for r in rows if not r["shared"]]
    ordered = sorted(models, key=lambda m: dice(rows, m), reverse=True)
    by_model = ["| Configuration | All 860 | Retained 853 | Change |", "|---|---:|---:|---:|"]
    for m in ordered:
        before, after = dice(rows, m), dice(kept, m)
        by_model.append(f"| {m} | {before:.6f} | {after:.6f} | {after-before:+.6f} |")
    by_seed = ["| Seed | B − A on 860 | B − A on 853 |", "|---|---:|---:|"]
    for seed in sorted(SEEDS):
        full, filtered = [dice(group, "Hybrid B", [seed]) - dice(group, "Hybrid A", [seed])
                          for group in (rows, kept)]
        by_seed.append(f"| {seed} | {full:+.6f} | {filtered:+.6f} |")
    by_area = ["| Reference area | Slices | Mean Dice | Zero overlap, by seed | All three miss |",
               "|---|---:|---:|---:|---:|"]
    keys = [f"Swin-Unet_{s}" for s in sorted(SEEDS)]
    for small, label in [(True, "≤ 0.5%"), (False, "> 0.5%")]:
        group = [r for r in kept if (200 * r["reference_pixels"] <= 224**2) == small]
        misses = [sum(r[key] == 0 for r in group) for key in keys]
        repeated = sum(all(r[key] == 0 for key in keys) for r in group)
        counts = " / ".join(map(str, misses))
        by_area.append(f"| {label} | {len(group)} | {dice(group, 'Swin-Unet'):.4f} | "
                       f"{counts} | {repeated} |")
    return ["\n".join(t) for t in (by_model, by_seed, by_area)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Also verify overlap flags against local BRISC JPGs")
    args = parser.parse_args()
    records, names = load()
    if args.data:
        verify_flags(records, args.data)
        print("Verified all 860 overlap flags.")
    print("\n\n".join(tables(records, names)))
