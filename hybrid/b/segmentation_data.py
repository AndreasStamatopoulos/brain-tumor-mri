"""Read the existing common splits; validate against the supplied baseline manifests."""
import hashlib
import json
import random
import re
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF, InterpolationMode
from artifact_io import sha256_file
from experiment_config import canonical_hash

REFERENCE_ROOT = Path(__file__).resolve().parents[2] / "runs" / "reference_manifests"
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def file_index(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    result = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUFFIXES:
            if p.name in result:
                raise RuntimeError(f"Ambiguous repeated filename: {p.name}")
            result[p.name] = p
    return result


def read_reference(seed, split):
    path = REFERENCE_ROOT / f"seed_{seed}_{split}.csv"
    provenance = json.loads((REFERENCE_ROOT / "provenance.json").read_text())
    if sha256_file(path) != provenance[path.name]["sha256"]:
        raise RuntimeError(f"Bundled reference manifest changed: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def check_common_split(common, references):
    needed = {"id", "image_path", "mask_path", "image_sha256", "split"}
    if not needed.issubset(common.columns):
        raise RuntimeError(f"Common split is missing columns: {needed - set(common.columns)}")
    if len(common) != 3933 or common["id"].duplicated().any():
        raise RuntimeError("Expected exactly 3933 unique IDs in the existing common split.")
    if set(common["split"]) != {"train", "val"}:
        raise RuntimeError("Common split must contain only train and val rows.")
    for part in ("train", "val"):
        actual = common.loc[common["split"] == part].reset_index(drop=True)
        expected = references[part]
        # Preserve row order as well as membership: the baseline's loader shuffles
        # row indices using a seeded generator.
        for col in ("id", "image_sha256"):
            if actual[col].tolist() != expected[col].tolist():
                raise RuntimeError(f"{part}: {col} or row order differs from the completed baseline.")
        for field in ("image", "mask"):
            names = actual[field + "_path"].map(lambda s: s.replace("\\", "/").rsplit("/", 1)[-1])
            if names.tolist() != expected[field + "_name"].tolist():
                raise RuntimeError(f"{part}: {field} pairing differs from the baseline.")
    if set(references["train"]["image_sha256"]) & set(references["val"]["image_sha256"]):
        raise RuntimeError("Duplicate image hashes cross training and validation.")


def prepare_data(cfg):
    if not cfg.common_split_path.is_file():
        raise FileNotFoundError(f"Existing common split required; no new split is generated: {cfg.common_split_path}")
    references = {p: read_reference(cfg.seed, p) for p in ("train", "val", "test")}
    common = pd.read_csv(cfg.common_split_path, dtype=str, keep_default_na=False)
    check_common_split(common, references)
    idx = {p: {kind: file_index(Path(cfg.data_root) / p / kind) for kind in ("images", "masks")}
           for p in ("train", "test")}
    # Reject extra/missing MRI files instead of silently changing the benchmark.
    for partition, parts in (("train", ("train", "val")), ("test", ("test",))):
        expected = {name for p in parts for name in references[p]["image_name"]}
        if set(idx[partition]["images"]) != expected:
            raise RuntimeError(f"{partition} image inventory differs from the saved benchmark ({len(expected)} images).")
    frames, signatures = {}, {}
    for part, reference in references.items():
        partition = "test" if part == "test" else "train"
        rows = []
        for r in reference.to_dict("records"):
            sid = r["id"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", sid):
                raise RuntimeError(f"Unsafe or unsupported sample ID: {sid}")
            image = idx[partition]["images"].get(r["image_name"])
            mask = idx[partition]["masks"].get(r["mask_name"])
            if image is None or mask is None:
                raise FileNotFoundError(f"Missing original image/mask pairing for {sid}.")
            ih, mh = sha256_file(image), sha256_file(mask)
            if r.get("image_sha256") and ih != r["image_sha256"]:
                raise RuntimeError(f"MRI bytes changed from the baseline: {sid}")
            rows.append({"id": sid, "image_path": str(image.resolve()), "mask_path": str(mask.resolve()),
                         "image_sha256": ih, "mask_sha256": mh, "split": part,
                         "source_partition": "official_" + partition})
        frames[part] = pd.DataFrame(rows)
        signatures[part] = frames[part][["id", "image_sha256", "mask_sha256", "split"]].to_dict("records")
    hashes = {p: set(df["image_sha256"]) for p, df in frames.items()}
    overlap = {f"{a}_{b}": sorted(hashes[a] & hashes[b])
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    if overlap["train_val"]:
        raise RuntimeError("Actual image hashes cross training and validation.")
    audit = {"counts": {p: len(df) for p, df in frames.items()},
             "data_fingerprint": canonical_hash(signatures),
             "common_split_sha256": sha256_file(cfg.common_split_path),
             "duplicate_hash_overlap": overlap,
             "patient_ids_available": False,
             "note": "Original membership/order retained. Masks hashed now; old archives had no mask hashes."}
    if overlap["train_test"] or overlap["val_test"]:
        print("WARNING: existing official test shares image hashes with training/validation; see data_audit.json.", flush=True)
    return frames, audit


class BRISCSegmentationDataset(Dataset):
    def __init__(self, df, training, cfg):
        self.df = df.reset_index(drop=True).copy()
        self.training, self.cfg, self.epoch = training, cfg, 0

    def __len__(self):
        return len(self.df)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        row, cfg = self.df.iloc[index], self.cfg
        with Image.open(row["image_path"]) as f:
            image = f.convert("L")
        with Image.open(row["mask_path"]) as f:
            mask = f.convert("L")
        image = TF.resize(image, [224, 224], InterpolationMode.BILINEAR, antialias=True)
        mask = TF.resize(mask, [224, 224], InterpolationMode.NEAREST)
        if self.training:
            token = f"{cfg.seed}:{self.epoch}:{row['id']}"
            rng = random.Random(int(hashlib.sha256(token.encode()).hexdigest()[:16], 16))
            if rng.random() < cfg.hflip_probability:
                image, mask = TF.hflip(image), TF.hflip(mask)
            angle = rng.uniform(-cfg.rotation_degrees, cfg.rotation_degrees)
            image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST, fill=0)
            brightness = rng.uniform(1 - cfg.brightness_delta, 1 + cfg.brightness_delta)
            contrast = rng.uniform(1 - cfg.contrast_delta, 1 + cfg.contrast_delta)
            image = TF.adjust_brightness(image, brightness)
            image = TF.adjust_contrast(image, contrast)
        gray = np.asarray(image, dtype=np.uint8).copy()
        image_tensor = TF.normalize(TF.to_tensor(image).repeat(3, 1, 1), cfg.imagenet_mean, cfg.imagenet_std)
        mask_tensor = torch.from_numpy((np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)).unsqueeze(0)
        return {"image": image_tensor, "mask": mask_tensor, "gray": gray,
                "id": str(row["id"]), "image_path": str(row["image_path"]), "mask_path": str(row["mask_path"])}


def make_loader(frame, training, cfg):
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(BRISCSegmentationDataset(frame, training, cfg), batch_size=cfg.batch_size,
                      shuffle=training, num_workers=0, pin_memory=torch.cuda.is_available(),
                      drop_last=False, generator=generator)


def sample_metadata(sample_id, gt_pixels, height=224, width=224):
    match = re.search(r"_(gl|me|pi)_(ax|co|sa)_", sample_id.lower())
    fraction = gt_pixels / (height * width)
    return {"tumor_type": {"gl": "glioma", "me": "meningioma", "pi": "pituitary"}.get(
                match[1] if match else "", "unknown"),
            "plane": {"ax": "axial", "co": "coronal", "sa": "sagittal"}.get(
                match[2] if match else "", "unknown"),
            "gt_pixels": int(gt_pixels), "gt_area_fraction": fraction,
            "size_group": "empty" if gt_pixels == 0 else (
                "<=0.5%" if fraction <= 0.005 else ("0.5-2%" if fraction <= 0.02 else ">2%"))}
