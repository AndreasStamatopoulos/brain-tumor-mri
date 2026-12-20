# -*- coding: utf-8 -*-
"""BRISC segmentation training and evaluation. Use run.py from the repository root."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
import os

# ============================================================
# CHANGE ONLY THIS LINE FOR A DIFFERENT DEFAULT SEED
# ============================================================

DEFAULT_SEED = int(os.environ.get("BRISC_SEED", "42"))

# ============================================================
# FIXED THESIS SETTINGS
# ============================================================

IMAGE_SIZE = 224
BATCH_SIZE = 24
THRESHOLD = 0.5

BASE_ROOT = Path("runs/segmentation").resolve()
MODEL_ROOT = BASE_ROOT / "Models" / "RESNET34_UNET"
COMMON_SPLITS_DIR = BASE_ROOT / "Common_Splits"

TRAIN_IMAGES_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/train/images"
TRAIN_MASKS_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/train/masks"
TEST_IMAGES_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/test/images"
TEST_MASKS_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/test/masks"


def seed_paths(seed: int):
    run = MODEL_ROOT / "Outputs" / f"seed_{seed}"
    return {
        "run": run,
        "code": MODEL_ROOT / "Code",
        "config": run / "Config",
        "checkpoints": run / "Checkpoints",
        "metrics": run / "Metrics",
        "figures": run / "Figures",
        "predictions": run / "Predictions",
        "logs": run / "Logs",
        "split": COMMON_SPLITS_DIR / f"brisc_segmentation_seed_{seed}.csv",
    }


def train_eval(seed: int):
    import csv
    import hashlib
    import json
    import math
    import platform
    import random
    import shutil
    import time

    from PIL import Image

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torchvision.transforms import functional as TF
    from torchvision.transforms import InterpolationMode
    from torchvision.models import resnet34, ResNet34_Weights

    P = seed_paths(seed)
    RUN_DIR = P["run"]
    CODE_DIR = P["code"]
    CONFIG_DIR = P["config"]
    CKPT_DIR = P["checkpoints"]
    METRICS_DIR = P["metrics"]
    PRED_DIR = P["predictions"]
    SPLIT_PATH = P["split"]

    # ---------------- fixed protocol ----------------
    MAX_EPOCHS = 200
    EARLIEST_STOP = 50
    PATIENCE = 30

    INITIAL_LR = 0.01
    MOMENTUM = 0.9
    WEIGHT_DECAY = 1e-4
    POLY_POWER = 0.9
    GRAD_CLIP = 1.0

    BCE_WEIGHT = 0.5
    DICE_WEIGHT = 0.5
    SMOOTH = 1e-6

    HFLIP_P = 0.5
    ROT_DEG = 10.0
    BRIGHTNESS_DELTA = 0.10
    CONTRAST_DELTA = 0.10

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    EXPECTED_OFFICIAL_TRAIN = 3933
    TARGET_VAL = 786
    TARGET_TRAIN = 3147
    EXPECTED_TEST = 860

    # ---------------- refuse mixed reruns ----------------
    markers = [
        METRICS_DIR / "history.csv",
        CKPT_DIR / "best_model.pth",
        CKPT_DIR / "last_model.pth",
    ]
    old = [p for p in markers if p.exists()]
    if old:
        raise RuntimeError(
            f"Existing ResNet34-U-Net seed_{seed} run detected.\n"
            f"Delete or rename this folder before a fresh rerun:\n{RUN_DIR}\n"
            "The script refuses to mix old and new outputs."
        )

    for d in (
        RUN_DIR, CODE_DIR, CONFIG_DIR, CKPT_DIR, METRICS_DIR,
        P["figures"], PRED_DIR, P["logs"], COMMON_SPLITS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # ---------------- helpers ----------------
    def sha256_file(path: Path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def read_csv(path: Path):
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def write_csv(path: Path, rows, fieldnames=None):
        rows = list(rows)
        if fieldnames is None:
            if not rows:
                return
            fieldnames = list(rows[0].keys())
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    def write_json(path: Path, obj):
        clean = {}
        for k, v in obj.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                v = None
            clean[k] = v
        path.write_text(json.dumps(clean, indent=4), encoding="utf-8")

    try:
        src = Path(__file__).resolve()
        shutil.copy2(src, CODE_DIR / "resnet34_unet_multiseed.py")
        shutil.copy2(src, CONFIG_DIR / "source_snapshot.py")
        (CONFIG_DIR / "source_sha256.txt").write_text(
            sha256_file(src), encoding="utf-8"
        )
    except Exception as exc:
        print(f"[WARNING] Source snapshot failed: {exc}", flush=True)

    # ---------------- pair images/masks ----------------
    VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def normalized_stem(stem: str):
        text = stem.lower()
        for suffix in (
            "_mask", "-mask", " mask", "_seg", "-seg",
            "_segmentation", "-segmentation"
        ):
            if text.endswith(suffix):
                text = text[:-len(suffix)]
        return text

    def image_files(folder: Path):
        return sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_SUFFIXES
        )

    def pair_folder(images_dir: Path, masks_dir: Path):
        images = image_files(images_dir)
        masks = image_files(masks_dir)

        mask_map = {}
        for p in masks:
            mask_map.setdefault(normalized_stem(p.stem), []).append(p)

        rows = []
        for image_path in images:
            matches = mask_map.get(normalized_stem(image_path.stem), [])
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected one mask for {image_path.name}; found {len(matches)}."
                )
            rows.append(
                {
                    "id": image_path.stem,
                    "image_path": str(image_path),
                    "mask_path": str(matches[0]),
                }
            )
        return rows

    # ---------------- canonical duplicate-aware split ----------------
    def load_canonical_split():
        if not SPLIT_PATH.exists():
            raise FileNotFoundError(
                "Canonical common split not found:\n"
                f"{SPLIT_PATH}\n\n"
                "Do NOT regenerate it here. Restore the canonical CSV "
                "from the thesis Common_Splits backup."
            )

        print("Using existing canonical common split:", flush=True)
        print(SPLIT_PATH, flush=True)
        rows = read_csv(SPLIT_PATH)

        train_rows = [r for r in rows if r["split"] == "train"]
        val_rows = [r for r in rows if r["split"] == "val"]

        if len(rows) != EXPECTED_OFFICIAL_TRAIN:
            raise RuntimeError(
                f"Expected {EXPECTED_OFFICIAL_TRAIN} rows in canonical split; "
                f"found {len(rows)}."
            )

        if len(train_rows) != TARGET_TRAIN or len(val_rows) != TARGET_VAL:
            raise RuntimeError(
                f"Bad canonical split size: "
                f"train={len(train_rows)}, val={len(val_rows)}."
            )

        ids = [str(r["id"]) for r in rows]
        if len(set(ids)) != EXPECTED_OFFICIAL_TRAIN:
            raise RuntimeError(
                "Canonical split does not contain 3,933 unique sample IDs."
            )

        if rows and "image_sha256" in rows[0]:
            train_hash = {r["image_sha256"] for r in train_rows}
            val_hash = {r["image_sha256"] for r in val_rows}

            if train_hash & val_hash:
                raise RuntimeError(
                    "Duplicate SHA256 group crosses train/validation."
                )

        return train_rows, val_rows

    train_rows, val_rows = load_canonical_split()
    test_rows = pair_folder(TEST_IMAGES_DIR, TEST_MASKS_DIR)

    if len(test_rows) != EXPECTED_TEST:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST} test pairs; found {len(test_rows)}."
        )

    # ---------------- dataset ----------------
    class BRISCDataset(Dataset):
        def __init__(self, rows, training):
            self.rows = list(rows)
            self.training = bool(training)
            self.epoch = 0

        def __len__(self):
            return len(self.rows)

        def set_epoch(self, epoch):
            self.epoch = int(epoch)

        def _rng(self, sample_id):
            token = f"{seed}:{self.epoch}:{sample_id}"
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            return random.Random(int(digest[:16], 16))

        def __getitem__(self, index):
            row = self.rows[index]
            image = Image.open(row["image_path"]).convert("L")
            mask = Image.open(row["mask_path"]).convert("L")

            image = TF.resize(
                image, [IMAGE_SIZE, IMAGE_SIZE],
                interpolation=InterpolationMode.BILINEAR, antialias=True
            )
            mask = TF.resize(
                mask, [IMAGE_SIZE, IMAGE_SIZE],
                interpolation=InterpolationMode.NEAREST
            )

            if self.training:
                rng = self._rng(str(row["id"]))

                if rng.random() < HFLIP_P:
                    image = TF.hflip(image)
                    mask = TF.hflip(mask)

                angle = rng.uniform(-ROT_DEG, ROT_DEG)
                image = TF.rotate(
                    image, angle,
                    interpolation=InterpolationMode.BILINEAR, fill=0
                )
                mask = TF.rotate(
                    mask, angle,
                    interpolation=InterpolationMode.NEAREST, fill=0
                )

                image = TF.adjust_brightness(
                    image,
                    rng.uniform(1.0 - BRIGHTNESS_DELTA, 1.0 + BRIGHTNESS_DELTA),
                )
                image = TF.adjust_contrast(
                    image,
                    rng.uniform(1.0 - CONTRAST_DELTA, 1.0 + CONTRAST_DELTA),
                )

            image_t = TF.to_tensor(image).repeat(3, 1, 1)
            image_t = TF.normalize(image_t, IMAGENET_MEAN, IMAGENET_STD)

            mask_t = TF.pil_to_tensor(mask)[0]
            mask_t = (mask_t >= 128).float().unsqueeze(0)

            return {
                "image": image_t,
                "mask": mask_t,
                "id": str(row["id"]),
                "image_path": str(row["image_path"]),
                "mask_path": str(row["mask_path"]),
            }

    def make_loader(dataset, shuffle):
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True,
            drop_last=False,
            generator=g,
        )

    train_ds = BRISCDataset(train_rows, True)
    val_ds = BRISCDataset(val_rows, False)
    test_ds = BRISCDataset(test_rows, False)

    train_loader = make_loader(train_ds, True)
    val_loader = make_loader(val_ds, False)
    test_loader = make_loader(test_ds, False)

    # ---------------- model ----------------
    class DoubleConv(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class ResNet34UNet(nn.Module):
        """
        Exact thesis ResNet34-U-Net configuration used for the seed-42 run.

        Encoder:
            torchvision ResNet-34 ImageNet-1K V1
            stem:   64 @ 112x112
            layer1: 64 @ 56x56
            layer2: 128 @ 28x28
            layer3: 256 @ 14x14
            layer4: 512 @ 7x7

        Decoder:
            512 -> 256, concat layer3, DoubleConv -> 256
            256 -> 128, concat layer2, DoubleConv -> 128
            128 ->  64, concat layer1, DoubleConv -> 64
             64 ->  64, concat stem,   DoubleConv -> 64
             64 ->  32, DoubleConv -> 32
             32 ->   1 binary tumor logit

        Total trainable parameters:
            24,451,585
        """

        def __init__(self):
            super().__init__()

            backbone = resnet34(
                weights=ResNet34_Weights.IMAGENET1K_V1
            )

            # Keep only the spatial encoder; classification avgpool/fc are excluded.
            self.stem = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
            )
            self.maxpool = backbone.maxpool
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4

            self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
            self.dec4 = DoubleConv(512, 256)

            self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
            self.dec3 = DoubleConv(256, 128)

            self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
            self.dec2 = DoubleConv(128, 64)

            self.up1 = nn.ConvTranspose2d(64, 64, 2, 2)
            self.dec1 = DoubleConv(128, 64)

            self.final_up = nn.ConvTranspose2d(64, 32, 2, 2)
            self.final_refine = DoubleConv(32, 32)

            self.head = nn.Conv2d(32, 1, 1)

        def forward(self, x):
            stem = self.stem(x)            # 64 x 112 x 112

            x = self.maxpool(stem)          # 64 x 56 x 56
            e1 = self.layer1(x)             # 64 x 56 x 56
            e2 = self.layer2(e1)            # 128 x 28 x 28
            e3 = self.layer3(e2)            # 256 x 14 x 14
            e4 = self.layer4(e3)            # 512 x 7 x 7

            d4 = self.up4(e4)               # 256 x 14 x 14
            d4 = self.dec4(
                torch.cat([d4, e3], dim=1)
            )

            d3 = self.up3(d4)               # 128 x 28 x 28
            d3 = self.dec3(
                torch.cat([d3, e2], dim=1)
            )

            d2 = self.up2(d3)               # 64 x 56 x 56
            d2 = self.dec2(
                torch.cat([d2, e1], dim=1)
            )

            d1 = self.up1(d2)               # 64 x 112 x 112
            d1 = self.dec1(
                torch.cat([d1, stem], dim=1)
            )

            out = self.final_up(d1)          # 32 x 224 x 224
            out = self.final_refine(out)

            return self.head(out)

    # ---------------- loss ----------------
    class BCEDiceLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.bce = nn.BCEWithLogitsLoss()

        def forward(self, logits, targets):
            bce = self.bce(logits, targets)
            probs = torch.sigmoid(logits)

            intersection = (probs * targets).sum(dim=(1, 2, 3))
            denominator = (
                probs.sum(dim=(1, 2, 3))
                + targets.sum(dim=(1, 2, 3))
            )

            soft_dice = (
                2.0 * intersection + SMOOTH
            ) / (
                denominator + SMOOTH
            )

            dice_loss = 1.0 - soft_dice.mean()
            total = BCE_WEIGHT * bce + DICE_WEIGHT * dice_loss
            return total, bce.detach(), dice_loss.detach()

    # ---------------- overlap metrics ----------------
    def safe_div(a, b):
        return 0.0 if b == 0 else a / b

    def image_metrics(pred, target):
        pred = pred.bool()
        target = target.bool()

        tp = int((pred & target).sum().item())
        fp = int((pred & ~target).sum().item())
        fn = int((~pred & target).sum().item())
        tn = int((~pred & ~target).sum().item())

        if tp + fp == 0 and tp + fn == 0:
            dice = 1.0
            iou = 1.0
        else:
            dice = safe_div(2 * tp, 2 * tp + fp + fn)
            iou = safe_div(tp, tp + fp + fn)

        return {
            "dice": dice,
            "iou": iou,
            "precision": safe_div(tp, tp + fp),
            "recall": safe_div(tp, tp + fn),
            "pixel_accuracy": safe_div(tp + tn, tp + fp + fn + tn),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }

    def mean_metric(rows, key):
        return sum(float(r[key]) for r in rows) / len(rows)

    def metric_summary(rows):
        return {
            key: mean_metric(rows, key)
            for key in ("dice", "iou", "precision", "recall", "pixel_accuracy")
        }

    # ---------------- HD95; final only ----------------
    def boundary_coords(mask_bool):
        x = mask_bool.float()[None, None]
        local_mean = F.avg_pool2d(x, 3, stride=1, padding=1)[0, 0]
        interior = mask_bool & (local_mean == 1.0)
        boundary = mask_bool & ~interior
        return torch.nonzero(boundary, as_tuple=False).float()

    def directed_min(a, b, chunk=256):
        pieces = []
        for start in range(0, a.shape[0], chunk):
            d = torch.cdist(a[start:start + chunk], b, p=2.0)
            pieces.append(d.min(dim=1).values)
        return torch.cat(pieces)

    def hd95(pred, target):
        pred = pred.bool()
        target = target.bool()

        pa = bool(pred.any().item())
        ta = bool(target.any().item())

        if not pa and not ta:
            return 0.0
        if pa != ta:
            return float("nan")

        bp = boundary_coords(pred)
        bt = boundary_coords(target)

        if bp.shape[0] == 0 or bt.shape[0] == 0:
            return float("nan")

        d = torch.cat([directed_min(bp, bt), directed_min(bt, bp)])
        return float(torch.quantile(d, 0.95).item())

    # ---------------- atomic lightweight checkpoints ----------------
    def atomic_torch_save(payload, path: Path):
        """
        Save to a temporary file first, then replace the destination.

        Checkpoints intentionally store model state + minimal metadata only.
        Optimizer state is not required for the thesis final evaluation and
        approximately doubles checkpoint storage for SGD with momentum.
        """
        temp_path = path.with_suffix(path.suffix + ".tmp")

        if temp_path.exists():
            temp_path.unlink()

        try:
            torch.save(payload, temp_path)
            temp_path.replace(path)
        except Exception:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass
            raise

    # ---------------- scheduler ----------------
    def lr_for_epoch(epoch_zero_based):
        progress = min(max(epoch_zero_based / MAX_EPOCHS, 0.0), 1.0)
        return INITIAL_LR * (1.0 - progress) ** POLY_POWER

    # ---------------- train one epoch ----------------
    def train_epoch(model, loader, criterion, optimizer, device, epoch):
        model.train()
        loader.dataset.set_epoch(epoch)

        total_loss = 0.0
        count = 0
        rows = []

        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss, _, _ = criterion(logits, masks)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}.")

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP
            )

            if not torch.isfinite(torch.as_tensor(grad_norm)):
                raise RuntimeError("Non-finite gradient norm.")

            optimizer.step()

            bs = images.shape[0]
            total_loss += float(loss.detach()) * bs
            count += bs

            with torch.no_grad():
                pred = torch.sigmoid(logits) >= THRESHOLD
                target = masks >= 0.5
                for i in range(bs):
                    rows.append(image_metrics(pred[i, 0], target[i, 0]))

        summary = metric_summary(rows)
        summary["loss"] = total_loss / count
        return summary

    # ---------------- val per epoch; no HD95 ----------------
    @torch.inference_mode()
    def validate(model, loader, criterion, device):
        model.eval()

        total_loss = 0.0
        count = 0
        rows = []

        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            logits = model(images)
            loss, _, _ = criterion(logits, masks)

            pred = torch.sigmoid(logits) >= THRESHOLD
            target = masks >= 0.5

            bs = images.shape[0]
            total_loss += float(loss) * bs
            count += bs

            for i in range(bs):
                m = image_metrics(pred[i, 0], target[i, 0])
                rows.append(
                    {
                        "id": batch["id"][i],
                        "image_path": batch["image_path"][i],
                        "mask_path": batch["mask_path"][i],
                        **m,
                    }
                )

        summary = metric_summary(rows)
        summary["loss"] = total_loss / count
        return summary, rows

    # ---------------- final eval; includes HD95/predictions ----------------
    def nanmean(rows, key):
        vals = [
            float(r[key])
            for r in rows
            if not math.isnan(float(r[key]))
        ]
        return float("nan") if not vals else sum(vals) / len(vals)

    @torch.inference_mode()
    def final_eval(model, loader, device, split_name):
        model.eval()

        out_dir = PRED_DIR / split_name
        out_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        start = time.perf_counter()

        for batch_index, batch in enumerate(loader, start=1):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["mask"] >= 0.5

            logits = model(images)
            predictions = (torch.sigmoid(logits) >= THRESHOLD).cpu()

            for i in range(predictions.shape[0]):
                pred = predictions[i, 0]
                target = targets[i, 0].cpu()

                m = image_metrics(pred, target)
                m["hd95_pixels"] = hd95(pred, target)

                sample_id = batch["id"][i]
                rows.append(
                    {
                        "id": sample_id,
                        "image_path": batch["image_path"][i],
                        "mask_path": batch["mask_path"][i],
                        **m,
                    }
                )

                TF.to_pil_image(pred.float().unsqueeze(0)).save(
                    out_dir / f"{sample_id}.png"
                )

            if batch_index % 10 == 0 or batch_index == len(loader):
                print(
                    f"  {split_name}: batch {batch_index}/{len(loader)}",
                    flush=True,
                )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        summary = {
            "dice": mean_metric(rows, "dice"),
            "iou": mean_metric(rows, "iou"),
            "precision": mean_metric(rows, "precision"),
            "recall": mean_metric(rows, "recall"),
            "pixel_accuracy": mean_metric(rows, "pixel_accuracy"),
            "hd95_pixels": nanmean(rows, "hd95_pixels"),
            "evaluation_seconds": elapsed,
            "evaluation_images_per_second": len(loader.dataset) / elapsed,
        }
        return summary, rows

    # ---------------- GPU-only throughput ----------------
    @torch.inference_mode()
    def forward_throughput(model, loader, device):
        model.eval()
        total_images = 0
        total_ms = 0.0

        for batch_index, batch in enumerate(loader):
            images = batch["image"].to(device, non_blocking=True)

            if batch_index < 2:
                _ = model(images)
                torch.cuda.synchronize()
                continue

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record()
            _ = model(images)
            end_event.record()
            torch.cuda.synchronize()

            total_ms += start_event.elapsed_time(end_event)
            total_images += images.shape[0]

        return total_images / (total_ms / 1000.0)

    # ---------------- config ----------------
    config = {
        "model": "RESNET34_UNET",
        "architecture": (
            "ImageNet-pretrained ResNet-34 encoder with U-Net-style decoder"
        ),
        "seed": seed,
        "input_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "parameters_expected": 24_451_585,
        "encoder": "torchvision ResNet-34",
        "encoder_weights": "ResNet34_Weights.IMAGENET1K_V1",
        "full_fine_tuning": True,
        "split_csv": str(SPLIT_PATH),
        "train_pairs": len(train_rows),
        "validation_pairs": len(val_rows),
        "official_test_pairs": len(test_rows),
        "pretraining": "ImageNet-1K V1 ResNet-34 encoder",
        "optimizer": "SGD + Nesterov",
        "initial_lr": INITIAL_LR,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "Polynomial",
        "poly_power": POLY_POWER,
        "loss": "0.5 BCEWithLogits + 0.5 Soft Dice",
        "max_epochs": MAX_EPOCHS,
        "earliest_stop": EARLIEST_STOP,
        "patience": PATIENCE,
        "threshold": THRESHOLD,
        "checkpoint_policy": (
            "atomic model-state-only best/last checkpoints; "
            "no optimizer state"
        ),
    }
    write_json(CONFIG_DIR / "config.json", config)

    env = [
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"PyTorch: {torch.__version__}",
        f"CUDA build: {torch.version.cuda}",
        f"Seed: {seed}",
        "Matplotlib in train/eval process: no",
        "pandas in train/eval process: no",
        "SciPy in train/eval process: no",
    ]
    if torch.cuda.is_available():
        env += [
            f"GPU: {torch.cuda.get_device_name(0)}",
            (
                "GPU total memory GiB: "
                f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.4f}"
            ),
        ]

    (CONFIG_DIR / "environment.txt").write_text(
        "\n".join(env), encoding="utf-8"
    )

    write_csv(CONFIG_DIR / "train_manifest.csv", train_rows)
    write_csv(CONFIG_DIR / "val_manifest.csv", val_rows)
    write_csv(CONFIG_DIR / "test_manifest.csv", test_rows)

    # ---------------- model startup ----------------
    print("=" * 78, flush=True)
    print(
        f"BRISC SEGMENTATION — RESNET34-U-NET — SEED {seed}",
        flush=True,
    )
    print("=" * 78, flush=True)
    print(f"Input:            {IMAGE_SIZE}x{IMAGE_SIZE}", flush=True)
    print(f"Batch:            {BATCH_SIZE}", flush=True)
    print(f"Seed:             {seed}", flush=True)
    print("Encoder:          ResNet-34", flush=True)
    print("Pretraining:      ImageNet-1K V1", flush=True)
    print("Fine-tuning:      full model from epoch 1", flush=True)
    print("Optimizer:        SGD + Nesterov", flush=True)
    print(f"Initial LR:       {INITIAL_LR}", flush=True)
    print(f"Weight decay:     {WEIGHT_DECAY}", flush=True)
    print(f"Poly power:       {POLY_POWER}", flush=True)
    print("Loss:             0.5 BCEWithLogits + 0.5 Soft Dice", flush=True)
    print("HD95:             final validation/test only", flush=True)
    print("Checkpoint save:  atomic, model-state only", flush=True)
    print("Split CSV:", flush=True)
    print(SPLIT_PATH, flush=True)
    print(f"Training pairs:   {len(train_rows)}", flush=True)
    print(f"Validation pairs: {len(val_rows)}", flush=True)
    print(f"Official test:    {len(test_rows)}", flush=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    # Check available disk space before starting a new run.
    disk = shutil.disk_usage(Path.cwd())
    free_gib = disk.free / 1024**3
    print(f"Free disk space:    {free_gib:.2f} GiB", flush=True)

    if free_gib < 2.0:
        raise RuntimeError(
            "Less than 2 GiB is free on the output drive. "
            "Free disk space before starting training."
        )

    device = torch.device("cuda")
    print(f"GPU:              {torch.cuda.get_device_name(0)}", flush=True)

    model = ResNet34UNet().to(device)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )
    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # ResNet-34 spatial encoder parameter count after dropping avgpool/fc.
    encoder_params = sum(
        p.numel()
        for module in (
            model.stem,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        )
        for p in module.parameters()
    )

    print(f"Total parameters:     {total_params:,}", flush=True)
    print(f"Trainable parameters: {trainable_params:,}", flush=True)
    print(f"Pretrained encoder parameters: {encoder_params:,}", flush=True)

    if total_params != 24_451_585:
        raise RuntimeError(
            f"Unexpected ResNet34-U-Net parameter count: "
            f"{total_params:,}; expected 24,451,585."
        )

    if trainable_params != total_params:
        raise RuntimeError(
            "Not all parameters are trainable; full fine-tuning was expected."
        )

    if encoder_params != 21_284_672:
        raise RuntimeError(
            f"Unexpected ResNet-34 encoder parameter count: "
            f"{encoder_params:,}; expected 21,284,672."
        )

    model.eval()
    with torch.inference_mode():
        dummy = torch.zeros(
            1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device
        )
        out = model(dummy)

    if tuple(out.shape) != (1, 1, IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError(
            f"Bad forward shape: {tuple(out.shape)}"
        )

    del dummy, out
    torch.cuda.empty_cache()

    print(
        "Forward-shape check: PASS (1,3,224,224 -> 1,1,224,224)",
        flush=True,
    )

    criterion = BCEDiceLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=INITIAL_LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        nesterov=True,
    )

    # ---------------- training ----------------
    history = []
    fields = [
        "epoch", "learning_rate", "epoch_seconds",
        "train_loss", "train_dice", "train_iou",
        "train_precision", "train_recall",
        "val_loss", "val_dice", "val_iou",
        "val_precision", "val_recall",
    ]

    best_dice = -float("inf")
    best_epoch = 0
    non_improving = 0

    torch.cuda.reset_peak_memory_stats(device)
    training_start = time.perf_counter()

    print("=" * 78, flush=True)
    print("TRAINING", flush=True)
    print("=" * 78, flush=True)

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()

        lr = lr_for_epoch(epoch - 1)
        for group in optimizer.param_groups:
            group["lr"] = lr

        tr = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        va, va_rows = validate(
            model, val_loader, criterion, device
        )

        seconds = time.perf_counter() - epoch_start

        row = {
            "epoch": epoch,
            "learning_rate": lr,
            "epoch_seconds": seconds,
            "train_loss": tr["loss"],
            "train_dice": tr["dice"],
            "train_iou": tr["iou"],
            "train_precision": tr["precision"],
            "train_recall": tr["recall"],
            "val_loss": va["loss"],
            "val_dice": va["dice"],
            "val_iou": va["iou"],
            "val_precision": va["precision"],
            "val_recall": va["recall"],
        }

        history.append(row)
        write_csv(METRICS_DIR / "history.csv", history, fields)

        improved = va["dice"] > best_dice

        if improved:
            best_dice = va["dice"]
            best_epoch = epoch
            non_improving = 0

            atomic_torch_save(
                {
                    "model_name": "RESNET34_UNET",
                    "seed": seed,
                    "epoch": epoch,
                    "best_val_dice": best_dice,
                    "model_state_dict": model.state_dict(),
                },
                CKPT_DIR / "best_model.pth",
            )

            write_csv(
                METRICS_DIR / "best_validation_per_image.csv",
                va_rows,
            )
            write_json(
                METRICS_DIR / "best_validation_metrics.json",
                {"epoch": epoch, **va},
            )
            marker = "  <-- BEST"
        else:
            non_improving += 1
            marker = ""

        atomic_torch_save(
            {
                "model_name": "RESNET34_UNET",
                "seed": seed,
                "epoch": epoch,
                "best_val_dice": best_dice,
                "model_state_dict": model.state_dict(),
            },
            CKPT_DIR / "last_model.pth",
        )

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"LR {lr:.6f} | "
            f"Train Loss {tr['loss']:.4f} | "
            f"Train Dice {tr['dice']:.4f} | "
            f"Val Loss {va['loss']:.4f} | "
            f"Val Dice {va['dice']:.4f} | "
            f"IoU {va['iou']:.4f} | "
            f"P {va['precision']:.4f} | "
            f"R {va['recall']:.4f} | "
            f"{seconds:.1f}s"
            f"{marker}",
            flush=True,
        )

        if epoch >= EARLIEST_STOP and non_improving >= PATIENCE:
            print(
                f"Early stopping at epoch {epoch}. "
                f"Best epoch={best_epoch}, Dice={best_dice:.6f}",
                flush=True,
            )
            break

    training_seconds = time.perf_counter() - training_start
    peak_vram = torch.cuda.max_memory_allocated(device) / 1024**3

    # ---------------- restore best ----------------
    print("\nRestoring best checkpoint...", flush=True)

    best = torch.load(
        CKPT_DIR / "best_model.pth",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(best["model_state_dict"])

    print(
        f"Restored epoch {best['epoch']} "
        f"(Dice={best['best_val_dice']:.6f})",
        flush=True,
    )

    # ---------------- final val ----------------
    print("\n" + "=" * 78, flush=True)
    print("FINAL VALIDATION", flush=True)
    print("=" * 78, flush=True)

    val_final, val_rows_final = final_eval(
        model, val_loader, device, "validation"
    )

    write_csv(
        METRICS_DIR / "final_validation_per_image.csv",
        val_rows_final,
    )
    write_json(
        METRICS_DIR / "final_validation_metrics.json",
        val_final,
    )

    print(f"Validation Dice:      {val_final['dice']:.6f}", flush=True)
    print(f"Validation IoU:       {val_final['iou']:.6f}", flush=True)
    print(f"Validation Precision: {val_final['precision']:.6f}", flush=True)
    print(f"Validation Recall:    {val_final['recall']:.6f}", flush=True)
    print(f"Validation HD95(px):  {val_final['hd95_pixels']:.6f}", flush=True)

    # ---------------- official test ----------------
    print("\n" + "=" * 78, flush=True)
    print("OFFICIAL TEST", flush=True)
    print("=" * 78, flush=True)

    test_final, test_rows_final = final_eval(
        model, test_loader, device, "test"
    )

    write_csv(
        METRICS_DIR / "test_per_image_metrics.csv",
        test_rows_final,
    )
    write_json(
        METRICS_DIR / "test_metrics.json",
        test_final,
    )

    print(f"Test Dice:      {test_final['dice']:.6f}", flush=True)
    print(f"Test IoU:       {test_final['iou']:.6f}", flush=True)
    print(f"Test Precision: {test_final['precision']:.6f}", flush=True)
    print(f"Test Recall:    {test_final['recall']:.6f}", flush=True)
    print(f"Test HD95(px):  {test_final['hd95_pixels']:.6f}", flush=True)

    throughput = forward_throughput(
        model, test_loader, device
    )

    print(
        f"GPU-only forward throughput: {throughput:.2f} img/s",
        flush=True,
    )

    final_summary = {
        "model": "RESNET34_UNET",
        "seed": seed,
        "architecture": "ImageNet-pretrained ResNet-34 encoder with U-Net-style decoder",
        "input_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "parameters": total_params,
        "pretraining": "ImageNet-1K V1 ResNet-34 encoder",
        "encoder_pretrained_parameters": encoder_params,
        "full_fine_tuning": True,
        "split_csv": str(SPLIT_PATH),
        "best_epoch": best["epoch"],
        "best_val_dice": best["best_val_dice"],
        "validation_dice": val_final["dice"],
        "validation_iou": val_final["iou"],
        "validation_precision": val_final["precision"],
        "validation_recall": val_final["recall"],
        "validation_hd95_pixels": val_final["hd95_pixels"],
        "test_dice": test_final["dice"],
        "test_iou": test_final["iou"],
        "test_precision": test_final["precision"],
        "test_recall": test_final["recall"],
        "test_hd95_pixels": test_final["hd95_pixels"],
        "gpu_only_forward_images_per_second": throughput,
        "peak_cuda_allocated_gib": peak_vram,
        "training_time_seconds": training_seconds,
        "training_time_hours": training_seconds / 3600.0,
        "optimizer": "SGD + Nesterov",
        "initial_lr": INITIAL_LR,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "Polynomial",
        "poly_power": POLY_POWER,
        "loss": "0.5 BCEWithLogits + 0.5 Soft Dice",
        "hd95_empty_case_rule": (
            "both empty -> 0; one empty -> NaN; mean ignores NaN"
        ),
    }

    write_json(
        METRICS_DIR / "final_summary.json",
        final_summary,
    )

    print("\n" + "=" * 78, flush=True)
    print("TRAINING + EVALUATION COMPLETE", flush=True)
    print("=" * 78, flush=True)
    print(f"Seed:                {seed}", flush=True)
    print(f"Best epoch:          {best['epoch']}", flush=True)
    print(f"Best Val Dice:       {best['best_val_dice']:.6f}", flush=True)
    print(f"Test Dice:           {test_final['dice']:.6f}", flush=True)
    print(f"Peak CUDA allocated: {peak_vram:.2f} GiB", flush=True)
    print(f"Training time:       {training_seconds / 3600.0:.2f} h", flush=True)
    print(f"Split:\n{SPLIT_PATH}", flush=True)
    print(f"Outputs:\n{RUN_DIR}", flush=True)


def figures(seed: int):
    import numpy as np
    import pandas as pd
    from PIL import Image

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = seed_paths(seed)
    METRICS_DIR = P["metrics"]
    FIGURES_DIR = P["figures"]
    PRED_DIR = P["predictions"]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78, flush=True)
    print(f"RESNET34-U-NET — FIGURES — SEED {seed}", flush=True)
    print("=" * 78, flush=True)
    print("NO PyTorch | NO torchvision | NO SciPy", flush=True)

    history = pd.read_csv(METRICS_DIR / "history.csv")
    epochs = history["epoch"]

    def curve(series, ylabel, title, filename):
        plt.figure(figsize=(8, 5))
        for label, values in series.items():
            plt.plot(epochs, values, label=label)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(alpha=0.25)
        if len(series) > 1:
            plt.legend()
        plt.tight_layout()
        plt.savefig(
            FIGURES_DIR / filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()
        print(f"Saved: {filename}", flush=True)

    curve(
        {"Train": history["train_loss"], "Validation": history["val_loss"]},
        "Loss",
        f"ResNet34-U-Net Training and Validation Loss — Seed {seed}",
        "loss_curve.png",
    )

    curve(
        {"Train": history["train_dice"], "Validation": history["val_dice"]},
        "Dice",
        f"ResNet34-U-Net Training and Validation Dice — Seed {seed}",
        "dice_curve.png",
    )

    curve(
        {"Train": history["train_iou"], "Validation": history["val_iou"]},
        "IoU",
        f"ResNet34-U-Net Training and Validation IoU — Seed {seed}",
        "iou_curve.png",
    )

    curve(
        {
            "Validation Precision": history["val_precision"],
            "Validation Recall": history["val_recall"],
        },
        "Score",
        f"ResNet34-U-Net Validation Precision / Recall — Seed {seed}",
        "precision_recall_curve.png",
    )

    curve(
        {"Learning Rate": history["learning_rate"]},
        "Learning Rate",
        f"ResNet34-U-Net Polynomial LR Schedule — Seed {seed}",
        "learning_rate_curve.png",
    )

    # Training summary
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].plot(epochs, history["train_loss"], label="Train")
    axes[0, 0].plot(epochs, history["val_loss"], label="Validation")
    axes[0, 0].set_title("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(epochs, history["train_dice"], label="Train")
    axes[0, 1].plot(epochs, history["val_dice"], label="Validation")
    best_i = history["val_dice"].idxmax()
    best_epoch = int(history.loc[best_i, "epoch"])
    best_dice = float(history.loc[best_i, "val_dice"])
    axes[0, 1].axvline(best_epoch, linestyle="--", alpha=0.7)
    axes[0, 1].set_title(
        f"Dice — Best epoch {best_epoch}, {best_dice:.4f}"
    )
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].plot(epochs, history["val_iou"], label="IoU")
    axes[1, 0].plot(epochs, history["val_precision"], label="Precision")
    axes[1, 0].plot(epochs, history["val_recall"], label="Recall")
    axes[1, 0].set_title("Validation Metrics")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(epochs, history["learning_rate"])
    axes[1, 1].set_title("Learning Rate")
    axes[1, 1].grid(alpha=0.25)

    for ax in axes.flat:
        ax.set_xlabel("Epoch")

    fig.suptitle(f"ResNet34-U-Net — BRISC Segmentation — Seed {seed}")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(
        FIGURES_DIR / "training_summary.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    print("Saved: training_summary.png", flush=True)

    # Qualitative figures
    def load_gray(path):
        im = Image.open(path).convert("L").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )
        return np.asarray(im, dtype=np.float32) / 255.0

    def load_mask(path):
        im = Image.open(path).convert("L").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST,
        )
        return (np.asarray(im, dtype=np.uint8) >= 128).astype(np.uint8)

    def overlay(image, gt, pred):
        out = np.stack([image, image, image], axis=-1)
        tp = (gt == 1) & (pred == 1)
        fp = (gt == 0) & (pred == 1)
        fn = (gt == 1) & (pred == 0)
        a = 0.70

        out[tp, 0] *= 1 - a
        out[tp, 1] = out[tp, 1] * (1 - a) + a
        out[tp, 2] *= 1 - a

        out[fp, 0] = out[fp, 0] * (1 - a) + a
        out[fp, 1] *= 1 - a
        out[fp, 2] *= 1 - a

        out[fn, 0] *= 1 - a
        out[fn, 1] *= 1 - a
        out[fn, 2] = out[fn, 2] * (1 - a) + a

        return np.clip(out, 0, 1)

    def qualitative(csv_path, prediction_dir, filename, title, count=12):
        df = pd.read_csv(csv_path).sort_values("dice").reset_index(drop=True)
        idx = np.linspace(
            0, len(df) - 1, min(count, len(df))
        ).round().astype(int)
        selected = df.iloc[idx].reset_index(drop=True)

        fig, axes = plt.subplots(
            len(selected), 4,
            figsize=(12, 2.8 * len(selected)),
        )

        if len(selected) == 1:
            axes = np.expand_dims(axes, axis=0)

        for r, row in selected.iterrows():
            image = load_gray(Path(row["image_path"]))
            gt = load_mask(Path(row["mask_path"]))
            pred = load_mask(prediction_dir / f"{row['id']}.png")
            ov = overlay(image, gt, pred)

            axes[r, 0].imshow(image, cmap="gray")
            axes[r, 0].set_title(f"MRI\n{row['id']}")
            axes[r, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
            axes[r, 1].set_title("Ground Truth")
            axes[r, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
            axes[r, 2].set_title(f"Prediction\nDice={row['dice']:.3f}")
            axes[r, 3].imshow(ov)
            axes[r, 3].set_title("TP / FP / FN")

            for c in range(4):
                axes[r, c].axis("off")

        fig.suptitle(
            title + "\nGreen=TP, Red=FP, Blue=FN",
            fontsize=14,
            y=0.999,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        fig.savefig(
            FIGURES_DIR / filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)
        print(f"Saved: {filename}", flush=True)

    def bmw(csv_path, prediction_dir, filename, title):
        df = pd.read_csv(csv_path).sort_values("dice").reset_index(drop=True)
        selected = pd.DataFrame(
            [df.iloc[0], df.iloc[len(df) // 2], df.iloc[-1]]
        ).reset_index(drop=True)
        labels = ("Worst", "Median", "Best")

        fig, axes = plt.subplots(3, 4, figsize=(12, 9))

        for r, row in selected.iterrows():
            image = load_gray(Path(row["image_path"]))
            gt = load_mask(Path(row["mask_path"]))
            pred = load_mask(prediction_dir / f"{row['id']}.png")
            ov = overlay(image, gt, pred)

            axes[r, 0].imshow(image, cmap="gray")
            axes[r, 0].set_title(f"{labels[r]} MRI\n{row['id']}")
            axes[r, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
            axes[r, 1].set_title("Ground Truth")
            axes[r, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
            axes[r, 2].set_title(f"Prediction\nDice={row['dice']:.3f}")
            axes[r, 3].imshow(ov)
            axes[r, 3].set_title("TP / FP / FN")

            for c in range(4):
                axes[r, c].axis("off")

        fig.suptitle(
            title + "\nGreen=TP, Red=FP, Blue=FN",
            fontsize=14,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(
            FIGURES_DIR / filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)
        print(f"Saved: {filename}", flush=True)

    qualitative(
        METRICS_DIR / "final_validation_per_image.csv",
        PRED_DIR / "validation",
        "validation_qualitative_examples.png",
        f"ResNet34-U-Net Validation — Seed {seed}",
    )
    bmw(
        METRICS_DIR / "final_validation_per_image.csv",
        PRED_DIR / "validation",
        "validation_best_median_worst.png",
        f"ResNet34-U-Net Validation Cases — Seed {seed}",
    )
    qualitative(
        METRICS_DIR / "test_per_image_metrics.csv",
        PRED_DIR / "test",
        "test_qualitative_examples.png",
        f"ResNet34-U-Net Official Test — Seed {seed}",
    )
    bmw(
        METRICS_DIR / "test_per_image_metrics.csv",
        PRED_DIR / "test",
        "test_best_median_worst.png",
        f"ResNet34-U-Net Official Test Cases — Seed {seed}",
    )

    print("\n" + "=" * 78, flush=True)
    print("FIGURE GENERATION COMPLETE", flush=True)
    print("=" * 78, flush=True)
    print(FIGURES_DIR, flush=True)


def run_child(stage: str, seed: int, log_name: str):
    script = Path(__file__).resolve()
    P = seed_paths(seed)

    P["logs"].mkdir(parents=True, exist_ok=True)
    log_path = P["logs"] / log_name

    command = [
        sys.executable,
        "-u",
        str(script),
        "--stage",
        stage,
        "--seed",
        str(seed),
    ]

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    with log_path.open("w", encoding="utf-8") as log_file:
        assert process.stdout is not None

        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()

    code = process.wait()

    if code != 0:
        raise RuntimeError(
            f"Stage '{stage}' failed with exit code {code}.\n"
            f"Full log:\n{log_path}"
        )


def parent(seed: int):
    P = seed_paths(seed)

    print("=" * 78)
    print(f"RESNET34-U-NET — SAFE MULTI-SEED PIPELINE — SEED {seed}")
    print("=" * 78)
    print("To change seed later, change only:")
    print(f"    DEFAULT_SEED = {DEFAULT_SEED}")
    print("or run with --seed <number>.")
    print()
    print("Split:")
    print(P["split"])
    print()
    print("Outputs:")
    print(P["run"])
    print()
    print("1) train/eval child: PyTorch only")
    print("2) figures child: Matplotlib only")
    print(f"Batch {BATCH_SIZE} | Seed {seed}")
    print()

    run_child(
        "train_eval",
        seed,
        "training_and_evaluation.log",
    )

    print()
    print("Training/evaluation process closed cleanly.")
    print("Starting isolated figure process...")
    print()

    run_child(
        "figures",
        seed,
        "figure_generation.log",
    )

    print()
    print("=" * 78)
    print("ALL COMPLETE")
    print("=" * 78)
    print(f"Seed: {seed}")
    print(f"Outputs:\n{P['run']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("train_eval", "figures"),
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    args = parser.parse_args()

    if args.stage == "train_eval":
        train_eval(args.seed)
    elif args.stage == "figures":
        figures(args.seed)
    else:
        parent(args.seed)
