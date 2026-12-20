"""Count identical JPG files across official BRISC partitions without exporting IDs."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path


def inventory(folder):
    counts = Counter(hashlib.sha256(p.read_bytes()).digest() for p in folder.rglob("*.jpg"))
    if not counts:
        raise ValueError(f"No images under {folder}")
    return counts


def audit(data):
    for task in ("classification", "segmentation"):
        root = data / f"{task}_task"
        suffix = "images" if task == "segmentation" else ""
        train = inventory(root / "train" / suffix)
        test = inventory(root / "test" / suffix)
        shared = train.keys() & test.keys()
        print(f"{task}: {sum(train.values())} train, {sum(test.values())} test, "
              f"{len(shared)} shared hashes, {sum(test[h] for h in shared)} affected test files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data/brisc2025")
    audit(parser.parse_args().data)
