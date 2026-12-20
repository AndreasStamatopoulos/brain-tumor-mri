"""Rebuild original ordered BRISC manifests from local files, checking archive digests."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def serialize(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def prepare(data, output):
    spec = json.loads((ROOT / "data/splits.json").read_text())
    partitions = {}
    for part, count in (("train", 3933), ("test", 860)):
        folder = data.resolve() / "segmentation_task" / part
        images = sorted((folder / "images").glob("*.jpg"))
        masks = {p.stem for p in (folder / "masks").glob("*.png")}
        if len(images) != count or masks != {p.stem for p in images}:
            raise ValueError(f"Expected {count} matched JPG/PNG pairs in {folder}")
        partitions[part] = [(p, folder / "masks" / (p.stem + ".png"),
                             hashlib.sha256(p.read_bytes()).hexdigest()) for p in images]

    files = {}
    refs = output / "reference_manifests"
    provenance = {}
    for seed, entry in spec.items():
        validation = set(entry["validation_indices"])
        common = []
        groups = {"train": [], "val": [], "test": []}
        for source, pairs in partitions.items():
            for i, (image, mask, digest) in enumerate(pairs):
                part = "test" if source == "test" else ("val" if i in validation else "train")
                row = {"id": image.stem}
                if seed == "42":
                    row.update(source_partition="official_" + source)
                if part != "test":
                    common.append(dict(id=image.stem, image_path=str(image), mask_path=str(mask),
                                       image_sha256=digest, split=part))
                    row.update(image_sha256=digest, split=part)
                row.update(image_name=image.name, mask_name=mask.name)
                groups[part].append(row)
        for part, rows in groups.items():
            payload = serialize(rows)
            key = f"seed_{seed}_{part}.csv"
            digest = hashlib.sha256(payload).hexdigest()
            if digest != entry["manifests"][part]:
                raise ValueError(f"{key} differs from the original manifest. Check BRISC version.")
            provenance[key] = {"sha256": digest, "rows": len(rows)}
            files[refs / key] = payload
        files[output / "segmentation/Common_Splits" / f"brisc_segmentation_seed_{seed}.csv"] = serialize(common)
    files[refs / "provenance.json"] = json.dumps(provenance, indent=2).encode()
    for path, payload in files.items():
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f"Different file already exists at {path}. Use a fresh runs directory.")
    for path, payload in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(payload)
    print("Verified 9 original manifests across 3 seeds. Prepared 3147 train / 786 val / 860 test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/brisc2025")
    args = parser.parse_args()
    prepare(args.data, ROOT / "runs")
