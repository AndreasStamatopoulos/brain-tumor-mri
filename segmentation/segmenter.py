# -*- coding: utf-8 -*-
r"""BRISC segmentation training and evaluation. Use run.py from the repository root."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
import os


# ============================================================
# SHARED CONSTANTS
# ============================================================

SEED = int(os.environ.get("BRISC_SEED", "42"))
IMAGE_SIZE = 224
PATCH_SIZE = 16
BATCH_SIZE = 24
THRESHOLD = 0.5

MODEL_NAME = "SEGMENTER_VITS16"
BACKBONE_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"

MODEL_ROOT = Path("runs/segmentation/Models/SEGMENTER_VITS16").resolve()

RUN_DIR = MODEL_ROOT / "Outputs" / f"seed_{SEED}"
CODE_DIR = MODEL_ROOT / "Code"
CONFIG_DIR = RUN_DIR / "Config"
CHECKPOINT_DIR = RUN_DIR / "Checkpoints"
METRICS_DIR = RUN_DIR / "Metrics"
FIGURES_DIR = RUN_DIR / "Figures"
PREDICTIONS_DIR = RUN_DIR / "Predictions"
LOGS_DIR = RUN_DIR / "Logs"

COMMON_SPLIT_PATH = Path(f"runs/segmentation/Common_Splits/brisc_segmentation_seed_{SEED}.csv").resolve()

TEST_IMAGES_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/test/images"
TEST_MASKS_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/test/masks"


# ============================================================
# STAGE 1 — TRAINING + FINAL EVALUATION
# ============================================================

def train_eval_stage():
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

    try:
        import timm
    except ImportError as exc:
        raise RuntimeError(
            "The Segmenter script requires the 'timm' package. "
            "The earlier batch benchmark used timm, so it should already "
            "be installed in the thesis environment."
        ) from exc

    # --------------------------------------------------------
    # EXPERIMENT SETTINGS
    # --------------------------------------------------------

    MAX_EPOCHS = 200
    MIN_EPOCH_BEFORE_STOP = 50
    PATIENCE = 30

    INITIAL_LR = 0.01
    MOMENTUM = 0.9
    WEIGHT_DECAY = 1e-4
    POLY_POWER = 0.9
    GRAD_CLIP = 1.0

    BCE_WEIGHT = 0.5
    DICE_WEIGHT = 0.5
    DICE_SMOOTH = 1e-6

    HFLIP_P = 0.5
    ROTATION_DEGREES = 10.0
    BRIGHTNESS_DELTA = 0.10
    CONTRAST_DELTA = 0.10

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    NUM_WORKERS = 0

    ENCODER_DIM = 384
    ENCODER_HEADS = 6
    ENCODER_LAYERS = 12

    DECODER_DIM = 384
    DECODER_HEADS = 6
    DECODER_LAYERS = 2
    DECODER_MLP_RATIO = 4.0
    DECODER_DROPOUT = 0.1

    # --------------------------------------------------------
    # DIRECTORIES
    # --------------------------------------------------------

    for directory in (
        CODE_DIR,
        CONFIG_DIR,
        CHECKPOINT_DIR,
        METRICS_DIR,
        FIGURES_DIR,
        PREDICTIONS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    # --------------------------------------------------------
    # SEEDS / CUDA BACKEND
    # --------------------------------------------------------

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # --------------------------------------------------------
    # I/O HELPERS
    # --------------------------------------------------------

    def read_csv_rows(path: Path):
        with path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            return list(
                csv.DictReader(file)
            )

    def write_csv_rows(
        path: Path,
        rows,
        fieldnames=None,
    ):
        rows = list(rows)

        if fieldnames is None:
            if not rows:
                return
            fieldnames = list(
                rows[0].keys()
            )

        with path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            if rows:
                writer.writerows(rows)

    def save_json(
        path: Path,
        obj,
    ):
        clean = {}

        for key, value in obj.items():
            if (
                isinstance(value, float)
                and (
                    math.isnan(value)
                    or math.isinf(value)
                )
            ):
                value = None

            clean[key] = value

        path.write_text(
            json.dumps(
                clean,
                indent=4,
            ),
            encoding="utf-8",
        )

    def sha256_file(
        path: Path,
        chunk_size=1024 * 1024,
    ):
        digest = hashlib.sha256()

        with path.open("rb") as file:
            while True:
                chunk = file.read(
                    chunk_size
                )
                if not chunk:
                    break
                digest.update(chunk)

        return digest.hexdigest()

    # --------------------------------------------------------
    # SOURCE SNAPSHOT
    # --------------------------------------------------------

    try:
        source_path = Path(
            __file__
        ).resolve()

        shutil.copy2(
            source_path,
            CODE_DIR
            / f"segmenter_vits16_seed{SEED}.py",
        )

        shutil.copy2(
            source_path,
            CONFIG_DIR
            / "source_snapshot.py",
        )

        (
            CONFIG_DIR
            / "source_sha256.txt"
        ).write_text(
            sha256_file(
                source_path
            ),
            encoding="utf-8",
        )

    except Exception as exc:
        print(
            f"[WARNING] Source snapshot failed: {exc}",
            flush=True,
        )

    # --------------------------------------------------------
    # SEGMENTER DECODER
    # --------------------------------------------------------

    class FeedForward(nn.Module):
        def __init__(
            self,
            dim,
            hidden_dim,
            dropout,
        ):
            super().__init__()

            self.net = nn.Sequential(
                nn.Linear(
                    dim,
                    hidden_dim,
                ),
                nn.GELU(),
                nn.Dropout(
                    dropout
                ),
                nn.Linear(
                    hidden_dim,
                    dim,
                ),
                nn.Dropout(
                    dropout
                ),
            )

        def forward(
            self,
            x,
        ):
            return self.net(x)

    class DecoderTransformerBlock(nn.Module):
        """
        Pre-norm Transformer block for the Segmenter mask decoder.
        """

        def __init__(
            self,
            dim,
            heads,
            mlp_ratio,
            dropout,
        ):
            super().__init__()

            self.norm1 = nn.LayerNorm(
                dim
            )

            self.attn = nn.MultiheadAttention(
                embed_dim=dim,
                num_heads=heads,
                dropout=dropout,
                batch_first=True,
            )

            self.norm2 = nn.LayerNorm(
                dim
            )

            self.ffn = FeedForward(
                dim=dim,
                hidden_dim=int(
                    dim
                    * mlp_ratio
                ),
                dropout=dropout,
            )

        def forward(
            self,
            x,
        ):
            normalized = self.norm1(
                x
            )

            attention, _ = self.attn(
                normalized,
                normalized,
                normalized,
                need_weights=False,
            )

            x = (
                x
                + attention
            )

            x = (
                x
                + self.ffn(
                    self.norm2(
                        x
                    )
                )
            )

            return x

    class MaskTransformerDecoder(nn.Module):
        """
        Segmenter-style mask transformer.

        Original Segmenter uses one learnable class embedding per semantic
        class. For this BRISC binary benchmark we use one foreground/tumor
        class embedding and optimize the resulting single mask logit with
        BCE + Dice, preserving the common binary loss across all models.
        """

        def __init__(
            self,
            dim=384,
            heads=6,
            layers=2,
            mlp_ratio=4.0,
            dropout=0.1,
        ):
            super().__init__()

            self.dim = int(dim)

            self.class_embedding = (
                nn.Parameter(
                    torch.empty(
                        1,
                        dim,
                    )
                )
            )

            nn.init.trunc_normal_(
                self.class_embedding,
                std=0.02,
            )

            self.blocks = nn.ModuleList(
                [
                    DecoderTransformerBlock(
                        dim=dim,
                        heads=heads,
                        mlp_ratio=mlp_ratio,
                        dropout=dropout,
                    )
                    for _ in range(
                        layers
                    )
                ]
            )

            self.norm = nn.LayerNorm(
                dim
            )

            self.patch_projection = (
                nn.Linear(
                    dim,
                    dim,
                    bias=False,
                )
            )

            self.class_projection = (
                nn.Linear(
                    dim,
                    dim,
                    bias=False,
                )
            )

            nn.init.xavier_uniform_(
                self.patch_projection.weight
            )

            nn.init.xavier_uniform_(
                self.class_projection.weight
            )

        def forward(
            self,
            patch_tokens,
            grid_height,
            grid_width,
        ):
            batch_size = (
                patch_tokens.shape[0]
            )

            class_tokens = (
                self.class_embedding
                .unsqueeze(0)
                .expand(
                    batch_size,
                    -1,
                    -1,
                )
            )

            tokens = torch.cat(
                [
                    patch_tokens,
                    class_tokens,
                ],
                dim=1,
            )

            for block in self.blocks:
                tokens = block(
                    tokens
                )

            tokens = self.norm(
                tokens
            )

            number_of_patches = (
                grid_height
                * grid_width
            )

            patches = tokens[
                :,
                :number_of_patches,
                :,
            ]

            classes = tokens[
                :,
                number_of_patches:,
                :,
            ]

            patches = (
                self.patch_projection(
                    patches
                )
            )

            classes = (
                self.class_projection(
                    classes
                )
            )

            patches = F.normalize(
                patches,
                dim=-1,
            )

            classes = F.normalize(
                classes,
                dim=-1,
            )

            # B x Npatch x 1.
            masks = (
                patches
                @ classes.transpose(
                    1,
                    2,
                )
            )

            # Scale normalized dot products into useful logit range.
            masks = (
                masks
                * math.sqrt(
                    self.dim
                )
            )

            masks = (
                masks.transpose(
                    1,
                    2,
                )
                .reshape(
                    batch_size,
                    1,
                    grid_height,
                    grid_width,
                )
            )

            return masks

    class SegmenterViTS16(nn.Module):
        """
        ViT-S/16 encoder + 2-layer mask-transformer decoder.

        Encoder is created by timm with pretrained AugReg weights.
        """

        def __init__(self):
            super().__init__()

            self.encoder = (
                self._create_encoder()
            )

            if (
                getattr(
                    self.encoder,
                    "embed_dim",
                    None,
                )
                != ENCODER_DIM
            ):
                raise RuntimeError(
                    "Unexpected ViT-S encoder dimension: "
                    f"{getattr(self.encoder, 'embed_dim', None)}"
                )

            if (
                len(
                    self.encoder.blocks
                )
                != ENCODER_LAYERS
            ):
                raise RuntimeError(
                    "Unexpected ViT-S encoder depth: "
                    f"{len(self.encoder.blocks)}"
                )

            self.decoder = (
                MaskTransformerDecoder(
                    dim=DECODER_DIM,
                    heads=DECODER_HEADS,
                    layers=DECODER_LAYERS,
                    mlp_ratio=DECODER_MLP_RATIO,
                    dropout=DECODER_DROPOUT,
                )
            )

        @staticmethod
        def _create_encoder():
            """
            Prefer timm's registered model name.
            Fallback to its Hugging Face alias if needed.
            """

            attempts = [
                BACKBONE_NAME,
                (
                    "hf_hub:timm/"
                    + BACKBONE_NAME
                ),
            ]

            last_error = None

            for model_name in attempts:
                try:
                    print(
                        "Loading pretrained encoder: "
                        f"{model_name}",
                        flush=True,
                    )

                    model = (
                        timm.create_model(
                            model_name,
                            pretrained=True,
                            num_classes=0,
                            global_pool="",
                        )
                    )

                    return model

                except Exception as exc:
                    last_error = exc

                    print(
                        "[WARNING] Encoder load attempt "
                        f"failed for {model_name}: {exc}",
                        flush=True,
                    )

            raise RuntimeError(
                "Could not load the pretrained "
                "ViT-S/16 encoder."
            ) from last_error

        def forward(
            self,
            x,
        ):
            # timm VisionTransformer.forward_features returns:
            # B x (prefix_tokens + patch_tokens) x 384.
            tokens = (
                self.encoder
                .forward_features(
                    x
                )
            )

            if tokens.ndim != 3:
                raise RuntimeError(
                    "Unexpected ViT token tensor shape: "
                    f"{tuple(tokens.shape)}"
                )

            prefix_tokens = int(
                getattr(
                    self.encoder,
                    "num_prefix_tokens",
                    1,
                )
            )

            patch_tokens = (
                tokens[
                    :,
                    prefix_tokens:,
                    :,
                ]
            )

            expected_patches = (
                (
                    IMAGE_SIZE
                    // PATCH_SIZE
                )
                ** 2
            )

            if (
                patch_tokens.shape[1]
                != expected_patches
            ):
                raise RuntimeError(
                    "Unexpected patch token count. "
                    f"Expected {expected_patches}, "
                    f"got {patch_tokens.shape[1]}."
                )

            grid = (
                IMAGE_SIZE
                // PATCH_SIZE
            )

            logits = self.decoder(
                patch_tokens,
                grid,
                grid,
            )

            logits = F.interpolate(
                logits,
                size=(
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ),
                mode="bilinear",
                align_corners=False,
            )

            return logits

    # --------------------------------------------------------
    # DATASET PAIRING
    # --------------------------------------------------------

    VALID_SUFFIXES = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
    }

    def normalize_stem(
        stem,
    ):
        normalized = (
            stem.lower()
        )

        for suffix in (
            "_mask",
            "-mask",
            " mask",
            "_seg",
            "-seg",
            "_segmentation",
            "-segmentation",
        ):
            if normalized.endswith(
                suffix
            ):
                normalized = (
                    normalized[
                        :
                        -len(
                            suffix
                        )
                    ]
                )

        return normalized

    def list_image_files(
        directory: Path,
    ):
        return sorted(
            path
            for path
            in directory.rglob(
                "*"
            )
            if path.is_file()
            and path.suffix.lower()
            in VALID_SUFFIXES
        )

    def pair_images_masks(
        images_dir: Path,
        masks_dir: Path,
    ):
        images = list_image_files(
            images_dir
        )

        masks = list_image_files(
            masks_dir
        )

        mask_map = {}

        for mask_path in masks:
            key = normalize_stem(
                mask_path.stem
            )

            mask_map.setdefault(
                key,
                [],
            ).append(
                mask_path
            )

        rows = []

        for image_path in images:
            key = normalize_stem(
                image_path.stem
            )

            candidates = (
                mask_map.get(
                    key,
                    [],
                )
            )

            if len(
                candidates
            ) != 1:
                raise RuntimeError(
                    f"Expected exactly one mask for "
                    f"{image_path.name}; "
                    f"found {len(candidates)}."
                )

            rows.append(
                {
                    "id": image_path.stem,
                    "image_path": str(
                        image_path
                    ),
                    "mask_path": str(
                        candidates[0]
                    ),
                }
            )

        return rows

    # --------------------------------------------------------
    # EXACT COMMON SPLIT
    # --------------------------------------------------------

    if not COMMON_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Common split not found:\n"
            f"{COMMON_SPLIT_PATH}"
        )

    split_rows = read_csv_rows(
        COMMON_SPLIT_PATH
    )

    train_rows = [
        row
        for row in split_rows
        if row[
            "split"
        ]
        == "train"
    ]

    val_rows = [
        row
        for row in split_rows
        if row[
            "split"
        ]
        == "val"
    ]

    if (
        len(
            train_rows
        )
        != 3147
        or len(
            val_rows
        )
        != 786
    ):
        raise RuntimeError(
            "Unexpected common split size: "
            f"train={len(train_rows)}, "
            f"val={len(val_rows)}."
        )

    if (
        split_rows
        and "image_sha256"
        in split_rows[
            0
        ]
    ):
        train_hashes = {
            row[
                "image_sha256"
            ]
            for row in train_rows
        }

        val_hashes = {
            row[
                "image_sha256"
            ]
            for row in val_rows
        }

        if (
            train_hashes
            & val_hashes
        ):
            raise RuntimeError(
                "Duplicate image hashes cross "
                "the train/validation split."
            )

    test_rows = (
        pair_images_masks(
            TEST_IMAGES_DIR,
            TEST_MASKS_DIR,
        )
    )

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    class BRISCDataset(
        Dataset
    ):
        def __init__(
            self,
            rows,
            training,
        ):
            self.rows = list(
                rows
            )

            self.training = bool(
                training
            )

            self.epoch = 0

        def __len__(
            self,
        ):
            return len(
                self.rows
            )

        def set_epoch(
            self,
            epoch,
        ):
            self.epoch = int(
                epoch
            )

        def sample_rng(
            self,
            sample_id,
        ):
            token = (
                f"{SEED}:"
                f"{self.epoch}:"
                f"{sample_id}"
            )

            digest = (
                hashlib.sha256(
                    token.encode(
                        "utf-8"
                    )
                )
                .hexdigest()
            )

            return random.Random(
                int(
                    digest[
                        :16
                    ],
                    16,
                )
            )

        def __getitem__(
            self,
            index,
        ):
            row = self.rows[
                index
            ]

            image = (
                Image.open(
                    row[
                        "image_path"
                    ]
                )
                .convert(
                    "L"
                )
            )

            mask = (
                Image.open(
                    row[
                        "mask_path"
                    ]
                )
                .convert(
                    "L"
                )
            )

            # Common preprocessing order.
            image = TF.resize(
                image,
                [
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )

            mask = TF.resize(
                mask,
                [
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ],
                interpolation=InterpolationMode.NEAREST,
            )

            if self.training:
                rng = (
                    self.sample_rng(
                        str(
                            row[
                                "id"
                            ]
                        )
                    )
                )

                # Same geometry for MRI and mask.
                if (
                    rng.random()
                    < HFLIP_P
                ):
                    image = TF.hflip(
                        image
                    )

                    mask = TF.hflip(
                        mask
                    )

                angle = rng.uniform(
                    -ROTATION_DEGREES,
                    ROTATION_DEGREES,
                )

                image = TF.rotate(
                    image,
                    angle,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                )

                mask = TF.rotate(
                    mask,
                    angle,
                    interpolation=InterpolationMode.NEAREST,
                    fill=0,
                )

                # MRI-only intensity augmentation.
                brightness = rng.uniform(
                    1.0
                    - BRIGHTNESS_DELTA,
                    1.0
                    + BRIGHTNESS_DELTA,
                )

                contrast = rng.uniform(
                    1.0
                    - CONTRAST_DELTA,
                    1.0
                    + CONTRAST_DELTA,
                )

                image = (
                    TF.adjust_brightness(
                        image,
                        brightness,
                    )
                )

                image = (
                    TF.adjust_contrast(
                        image,
                        contrast,
                    )
                )

            image_tensor = (
                TF.to_tensor(
                    image
                )
                .repeat(
                    3,
                    1,
                    1,
                )
            )

            image_tensor = (
                TF.normalize(
                    image_tensor,
                    IMAGENET_MEAN,
                    IMAGENET_STD,
                )
            )

            mask_tensor = (
                TF.pil_to_tensor(
                    mask
                )[
                    0
                ]
            )

            mask_tensor = (
                mask_tensor
                >= 128
            ).float().unsqueeze(
                0
            )

            return {
                "image": image_tensor,
                "mask": mask_tensor,
                "id": str(
                    row[
                        "id"
                    ]
                ),
                "image_path": str(
                    row[
                        "image_path"
                    ]
                ),
                "mask_path": str(
                    row[
                        "mask_path"
                    ]
                ),
            }

    def make_loader(
        dataset,
        shuffle,
    ):
        generator = (
            torch.Generator()
        )

        generator.manual_seed(
            SEED
        )

        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=False,
            generator=generator,
        )

    train_dataset = (
        BRISCDataset(
            train_rows,
            training=True,
        )
    )

    val_dataset = (
        BRISCDataset(
            val_rows,
            training=False,
        )
    )

    test_dataset = (
        BRISCDataset(
            test_rows,
            training=False,
        )
    )

    train_loader = make_loader(
        train_dataset,
        shuffle=True,
    )

    val_loader = make_loader(
        val_dataset,
        shuffle=False,
    )

    test_loader = make_loader(
        test_dataset,
        shuffle=False,
    )

    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    class BCEDiceLoss(
        nn.Module
    ):
        def __init__(self):
            super().__init__()

            self.bce = (
                nn.BCEWithLogitsLoss()
            )

        def forward(
            self,
            logits,
            targets,
        ):
            bce = self.bce(
                logits,
                targets,
            )

            probabilities = (
                torch.sigmoid(
                    logits
                )
            )

            dims = (
                1,
                2,
                3,
            )

            intersection = (
                probabilities
                * targets
            ).sum(
                dim=dims
            )

            denominator = (
                probabilities.sum(
                    dim=dims
                )
                + targets.sum(
                    dim=dims
                )
            )

            soft_dice = (
                (
                    2.0
                    * intersection
                    + DICE_SMOOTH
                )
                /
                (
                    denominator
                    + DICE_SMOOTH
                )
            )

            dice_loss = (
                1.0
                - soft_dice.mean()
            )

            total = (
                BCE_WEIGHT
                * bce
                + DICE_WEIGHT
                * dice_loss
            )

            return (
                total,
                bce.detach(),
                dice_loss.detach(),
            )

    # --------------------------------------------------------
    # OVERLAP METRICS
    # --------------------------------------------------------

    def safe_div(
        numerator,
        denominator,
    ):
        return (
            0.0
            if denominator == 0
            else numerator
            / denominator
        )

    def per_image_overlap_metrics(
        prediction,
        target,
    ):
        prediction = (
            prediction.bool()
        )

        target = (
            target.bool()
        )

        tp = int(
            (
                prediction
                & target
            )
            .sum()
            .item()
        )

        fp = int(
            (
                prediction
                & (
                    ~target
                )
            )
            .sum()
            .item()
        )

        fn = int(
            (
                (
                    ~prediction
                )
                & target
            )
            .sum()
            .item()
        )

        tn = int(
            (
                (
                    ~prediction
                )
                & (
                    ~target
                )
            )
            .sum()
            .item()
        )

        both_empty = (
            tp
            + fp
            == 0
            and tp
            + fn
            == 0
        )

        if both_empty:
            dice = 1.0
            iou = 1.0
        else:
            dice = safe_div(
                2
                * tp,
                2
                * tp
                + fp
                + fn,
            )

            iou = safe_div(
                tp,
                tp
                + fp
                + fn,
            )

        return {
            "dice": dice,
            "iou": iou,
            "precision": safe_div(
                tp,
                tp
                + fp,
            ),
            "recall": safe_div(
                tp,
                tp
                + fn,
            ),
            "pixel_accuracy": safe_div(
                tp
                + tn,
                tp
                + fp
                + fn
                + tn,
            ),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    def mean_metric(
        rows,
        key,
    ):
        if not rows:
            return float(
                "nan"
            )

        return (
            sum(
                float(
                    row[
                        key
                    ]
                )
                for row
                in rows
            )
            / len(
                rows
            )
        )

    def summarize_overlap(
        rows,
    ):
        return {
            key: mean_metric(
                rows,
                key,
            )
            for key in (
                "dice",
                "iou",
                "precision",
                "recall",
                "pixel_accuracy",
            )
        }

    # --------------------------------------------------------
    # HD95 — TORCH ONLY; FINAL VAL/TEST ONLY
    # --------------------------------------------------------

    def boundary_coordinates(
        mask_bool,
    ):
        x = (
            mask_bool
            .float()[
                None,
                None,
                :,
                :,
            ]
        )

        neighborhood_mean = (
            F.avg_pool2d(
                x,
                kernel_size=3,
                stride=1,
                padding=1,
            )[
                0,
                0,
            ]
        )

        interior = (
            mask_bool
            & (
                neighborhood_mean
                == 1.0
            )
        )

        boundary = (
            mask_bool
            & (
                ~interior
            )
        )

        return (
            torch.nonzero(
                boundary,
                as_tuple=False,
            )
            .float()
        )

    def directed_min_distances(
        coordinates_a,
        coordinates_b,
        chunk_size=256,
    ):
        pieces = []

        for start in range(
            0,
            coordinates_a.shape[
                0
            ],
            chunk_size,
        ):
            chunk = (
                coordinates_a[
                    start
                    :
                    start
                    + chunk_size
                ]
            )

            distances = (
                torch.cdist(
                    chunk,
                    coordinates_b,
                    p=2.0,
                )
            )

            pieces.append(
                distances.min(
                    dim=1
                ).values
            )

        return torch.cat(
            pieces
        )

    def hd95_torch(
        prediction,
        target,
    ):
        prediction = (
            prediction.bool()
        )

        target = (
            target.bool()
        )

        prediction_any = bool(
            prediction.any().item()
        )

        target_any = bool(
            target.any().item()
        )

        if (
            not prediction_any
            and not target_any
        ):
            return 0.0

        if (
            prediction_any
            != target_any
        ):
            return float(
                "nan"
            )

        pred_boundary = (
            boundary_coordinates(
                prediction
            )
        )

        target_boundary = (
            boundary_coordinates(
                target
            )
        )

        if (
            pred_boundary.shape[
                0
            ]
            == 0
            or target_boundary.shape[
                0
            ]
            == 0
        ):
            return float(
                "nan"
            )

        d1 = (
            directed_min_distances(
                pred_boundary,
                target_boundary,
            )
        )

        d2 = (
            directed_min_distances(
                target_boundary,
                pred_boundary,
            )
        )

        distances = (
            torch.cat(
                [
                    d1,
                    d2,
                ]
            )
        )

        return float(
            torch.quantile(
                distances,
                0.95,
            ).item()
        )

    # --------------------------------------------------------
    # LR SCHEDULE
    # --------------------------------------------------------

    def polynomial_lr(
        epoch_zero_based,
    ):
        progress = (
            epoch_zero_based
            / MAX_EPOCHS
        )

        progress = min(
            max(
                progress,
                0.0,
            ),
            1.0,
        )

        return (
            INITIAL_LR
            * (
                1.0
                - progress
            )
            ** POLY_POWER
        )

    def set_lr(
        optimizer,
        learning_rate,
    ):
        for group in (
            optimizer.param_groups
        ):
            group[
                "lr"
            ] = (
                learning_rate
            )

    # --------------------------------------------------------
    # TRAIN ONE EPOCH
    # --------------------------------------------------------

    def train_one_epoch(
        model,
        loader,
        criterion,
        optimizer,
        device,
        epoch,
    ):
        model.train()

        loader.dataset.set_epoch(
            epoch
        )

        total_loss = 0.0
        total_bce = 0.0
        total_dice_loss = 0.0
        sample_count = 0

        metric_rows = []

        for batch in loader:
            images = (
                batch[
                    "image"
                ]
                .to(
                    device,
                    non_blocking=True,
                )
            )

            masks = (
                batch[
                    "mask"
                ]
                .to(
                    device,
                    non_blocking=True,
                )
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                images
            )

            loss, bce, dice_loss = (
                criterion(
                    logits,
                    masks,
                )
            )

            if not torch.isfinite(
                loss
            ):
                raise RuntimeError(
                    f"Non-finite loss at epoch "
                    f"{epoch}."
                )

            loss.backward()

            gradient_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    GRAD_CLIP,
                )
            )

            if not torch.isfinite(
                torch.as_tensor(
                    gradient_norm
                )
            ):
                raise RuntimeError(
                    "Non-finite gradient norm."
                )

            optimizer.step()

            batch_size = (
                images.shape[0]
            )

            total_loss += (
                float(
                    loss.detach()
                )
                * batch_size
            )

            total_bce += (
                float(
                    bce
                )
                * batch_size
            )

            total_dice_loss += (
                float(
                    dice_loss
                )
                * batch_size
            )

            sample_count += (
                batch_size
            )

            with torch.no_grad():
                predictions = (
                    torch.sigmoid(
                        logits
                    )
                    >= THRESHOLD
                )

                targets = (
                    masks
                    >= 0.5
                )

                for index in range(
                    batch_size
                ):
                    metric_rows.append(
                        per_image_overlap_metrics(
                            predictions[
                                index,
                                0,
                            ],
                            targets[
                                index,
                                0,
                            ],
                        )
                    )

        summary = (
            summarize_overlap(
                metric_rows
            )
        )

        summary.update(
            {
                "loss": (
                    total_loss
                    / sample_count
                ),
                "bce": (
                    total_bce
                    / sample_count
                ),
                "dice_loss": (
                    total_dice_loss
                    / sample_count
                ),
            }
        )

        return summary

    # --------------------------------------------------------
    # VALIDATION DURING TRAINING — NO HD95
    # --------------------------------------------------------

    @torch.inference_mode()
    def evaluate_overlap(
        model,
        loader,
        criterion,
        device,
    ):
        model.eval()

        total_loss = 0.0
        total_bce = 0.0
        total_dice_loss = 0.0
        sample_count = 0

        rows = []

        for batch in loader:
            images = (
                batch[
                    "image"
                ]
                .to(
                    device,
                    non_blocking=True,
                )
            )

            masks = (
                batch[
                    "mask"
                ]
                .to(
                    device,
                    non_blocking=True,
                )
            )

            logits = model(
                images
            )

            loss, bce, dice_loss = (
                criterion(
                    logits,
                    masks,
                )
            )

            predictions = (
                torch.sigmoid(
                    logits
                )
                >= THRESHOLD
            )

            targets = (
                masks
                >= 0.5
            )

            batch_size = (
                images.shape[0]
            )

            total_loss += (
                float(
                    loss
                )
                * batch_size
            )

            total_bce += (
                float(
                    bce
                )
                * batch_size
            )

            total_dice_loss += (
                float(
                    dice_loss
                )
                * batch_size
            )

            sample_count += (
                batch_size
            )

            for index in range(
                batch_size
            ):
                metrics = (
                    per_image_overlap_metrics(
                        predictions[
                            index,
                            0,
                        ],
                        targets[
                            index,
                            0,
                        ],
                    )
                )

                rows.append(
                    {
                        "id": (
                            batch[
                                "id"
                            ][
                                index
                            ]
                        ),
                        "image_path": (
                            batch[
                                "image_path"
                            ][
                                index
                            ]
                        ),
                        "mask_path": (
                            batch[
                                "mask_path"
                            ][
                                index
                            ]
                        ),
                        **metrics,
                    }
                )

        summary = (
            summarize_overlap(
                rows
            )
        )

        summary.update(
            {
                "loss": (
                    total_loss
                    / sample_count
                ),
                "bce": (
                    total_bce
                    / sample_count
                ),
                "dice_loss": (
                    total_dice_loss
                    / sample_count
                ),
            }
        )

        return (
            summary,
            rows,
        )

    # --------------------------------------------------------
    # FINAL EVALUATION + HD95 + PREDICTIONS
    # --------------------------------------------------------

    def mean_metric_skip_nan(
        rows,
        key,
    ):
        values = []

        for row in rows:
            value = float(
                row[
                    key
                ]
            )

            if math.isnan(
                value
            ):
                continue

            values.append(
                value
            )

        if not values:
            return float(
                "nan"
            )

        return (
            sum(values)
            / len(values)
        )

    @torch.inference_mode()
    def evaluate_final(
        model,
        loader,
        device,
        split_name,
    ):
        model.eval()

        output_directory = (
            PREDICTIONS_DIR
            / split_name
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        rows = []

        start = (
            time.perf_counter()
        )

        for batch_index, batch in enumerate(
            loader,
            start=1,
        ):
            images = (
                batch[
                    "image"
                ]
                .to(
                    device,
                    non_blocking=True,
                )
            )

            masks = (
                batch[
                    "mask"
                ]
                >= 0.5
            )

            logits = model(
                images
            )

            predictions = (
                torch.sigmoid(
                    logits
                )
                >= THRESHOLD
            ).cpu()

            for index in range(
                predictions.shape[
                    0
                ]
            ):
                prediction = (
                    predictions[
                        index,
                        0,
                    ]
                )

                target = (
                    masks[
                        index,
                        0,
                    ]
                    .cpu()
                )

                metrics = (
                    per_image_overlap_metrics(
                        prediction,
                        target,
                    )
                )

                metrics[
                    "hd95_pixels"
                ] = (
                    hd95_torch(
                        prediction,
                        target,
                    )
                )

                sample_id = (
                    batch[
                        "id"
                    ][
                        index
                    ]
                )

                rows.append(
                    {
                        "id": sample_id,
                        "image_path": (
                            batch[
                                "image_path"
                            ][
                                index
                            ]
                        ),
                        "mask_path": (
                            batch[
                                "mask_path"
                            ][
                                index
                            ]
                        ),
                        **metrics,
                    }
                )

                TF.to_pil_image(
                    prediction.float()
                    .unsqueeze(
                        0
                    )
                ).save(
                    output_directory
                    / f"{sample_id}.png"
                )

            if (
                batch_index
                % 10
                == 0
                or batch_index
                == len(
                    loader
                )
            ):
                print(
                    f"  {split_name}: "
                    f"batch "
                    f"{batch_index}/"
                    f"{len(loader)}",
                    flush=True,
                )

        torch.cuda.synchronize()

        seconds = (
            time.perf_counter()
            - start
        )

        summary = {}

        for key in (
            "dice",
            "iou",
            "precision",
            "recall",
            "pixel_accuracy",
            "hd95_pixels",
        ):
            if (
                key
                == "hd95_pixels"
            ):
                summary[
                    key
                ] = (
                    mean_metric_skip_nan(
                        rows,
                        key,
                    )
                )
            else:
                summary[
                    key
                ] = mean_metric(
                    rows,
                    key,
                )

        summary[
            "evaluation_seconds"
        ] = seconds

        summary[
            "evaluation_images_per_second"
        ] = (
            len(
                loader.dataset
            )
            / seconds
        )

        return (
            summary,
            rows,
        )

    # --------------------------------------------------------
    # GPU-ONLY FORWARD THROUGHPUT
    # --------------------------------------------------------

    @torch.inference_mode()
    def measure_forward_throughput(
        model,
        loader,
        device,
    ):
        model.eval()

        total_images = 0
        total_ms = 0.0

        for batch_index, batch in enumerate(
            loader
        ):
            images = (
                batch[
                    "image"
                ]
                .to(
                    device,
                    non_blocking=True,
                )
            )

            if (
                batch_index
                < 2
            ):
                _ = model(
                    images
                )

                torch.cuda.synchronize()

                continue

            start_event = (
                torch.cuda.Event(
                    enable_timing=True
                )
            )

            end_event = (
                torch.cuda.Event(
                    enable_timing=True
                )
            )

            start_event.record()

            _ = model(
                images
            )

            end_event.record()

            torch.cuda.synchronize()

            total_ms += (
                start_event.elapsed_time(
                    end_event
                )
            )

            total_images += (
                images.shape[0]
            )

        if total_ms <= 0.0:
            return float(
                "nan"
            )

        return (
            total_images
            / (
                total_ms
                / 1000.0
            )
        )

    # --------------------------------------------------------
    # CHECKPOINTING
    # --------------------------------------------------------

    def save_checkpoint(
        path,
        model,
        optimizer,
        epoch,
        best_val_dice,
        history,
    ):
        torch.save(
            {
                "model_name": (
                    MODEL_NAME
                ),
                "backbone_name": (
                    BACKBONE_NAME
                ),
                "seed": (
                    SEED
                ),
                "epoch": (
                    epoch
                ),
                "best_val_dice": (
                    best_val_dice
                ),
                "model_state_dict": (
                    model.state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "history": (
                    history
                ),
                "binary_adaptation": (
                    "one foreground class embedding, "
                    "one tumor logit mask"
                ),
            },
            path,
        )

    # --------------------------------------------------------
    # CONFIG / ENVIRONMENT
    # --------------------------------------------------------

    config = {
        "model": MODEL_NAME,
        "architecture": (
            "Segmenter ViT-S/16 + "
            "2-layer Mask Transformer"
        ),
        "seed": SEED,
        "input_size": IMAGE_SIZE,
        "patch_size": PATCH_SIZE,
        "batch_size": BATCH_SIZE,
        "encoder_dim": ENCODER_DIM,
        "encoder_heads": ENCODER_HEADS,
        "encoder_layers": ENCODER_LAYERS,
        "decoder_dim": DECODER_DIM,
        "decoder_heads": DECODER_HEADS,
        "decoder_layers": DECODER_LAYERS,
        "decoder_dropout": DECODER_DROPOUT,
        "pretrained_backbone": (
            BACKBONE_NAME
        ),
        "binary_decoder_adaptation": (
            "one learnable foreground class embedding"
        ),
        "optimizer": (
            "SGD + Nesterov"
        ),
        "initial_lr": INITIAL_LR,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "poly_power": POLY_POWER,
        "loss": (
            "0.5 BCEWithLogits + "
            "0.5 Soft Dice"
        ),
        "max_epochs": MAX_EPOCHS,
        "min_epoch_before_stop": (
            MIN_EPOCH_BEFORE_STOP
        ),
        "patience": PATIENCE,
        "threshold": THRESHOLD,
        "train_pairs": len(
            train_rows
        ),
        "validation_pairs": len(
            val_rows
        ),
        "official_test_pairs": len(
            test_rows
        ),
    }

    save_json(
        CONFIG_DIR
        / "config.json",
        config,
    )

    environment_lines = [
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"PyTorch: {torch.__version__}",
        f"CUDA build: {torch.version.cuda}",
        f"timm: {timm.__version__}",
        f"CUDA available: {torch.cuda.is_available()}",
        "Matplotlib imported in this process: no",
        "SciPy imported in this process: no",
        "pandas imported in this process: no",
    ]

    if torch.cuda.is_available():
        environment_lines.extend(
            [
                (
                    "GPU: "
                    + torch.cuda.get_device_name(
                        0
                    )
                ),
                (
                    "GPU total memory GiB: "
                    + f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.4f}"
                ),
            ]
        )

    (
        CONFIG_DIR
        / "environment.txt"
    ).write_text(
        "\n".join(
            environment_lines
        ),
        encoding="utf-8",
    )

    write_csv_rows(
        CONFIG_DIR
        / "train_manifest.csv",
        train_rows,
    )

    write_csv_rows(
        CONFIG_DIR
        / "val_manifest.csv",
        val_rows,
    )

    write_csv_rows(
        CONFIG_DIR
        / "test_manifest.csv",
        test_rows,
    )

    # --------------------------------------------------------
    # MODEL CREATION
    # --------------------------------------------------------

    print(
        "=" * 78,
        flush=True,
    )

    print(
        "BRISC SEGMENTATION — "
        f"SEGMENTER ViT-S/16 — SEED {SEED}",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        "Mode:             benchmark",
        flush=True,
    )

    print(
        f"Input:            "
        f"{IMAGE_SIZE}x{IMAGE_SIZE}",
        flush=True,
    )

    print(
        f"Patch size:       "
        f"{PATCH_SIZE}",
        flush=True,
    )

    print(
        f"Patch grid:       "
        f"{IMAGE_SIZE // PATCH_SIZE}"
        f"x"
        f"{IMAGE_SIZE // PATCH_SIZE}",
        flush=True,
    )

    print(
        f"Batch:            "
        f"{BATCH_SIZE}",
        flush=True,
    )

    print(
        f"Seed:             "
        f"{SEED}",
        flush=True,
    )

    print(
        "Encoder:          "
        "ViT-S/16, dim=384, "
        "12 layers, 6 heads",
        flush=True,
    )

    print(
        "Decoder:          "
        "Mask Transformer, "
        "2 layers, 6 heads",
        flush=True,
    )

    print(
        "Binary output:    "
        "1 tumor logit mask",
        flush=True,
    )

    print(
        "Pretraining:      "
        "AugReg ImageNet-21k -> ImageNet-1k",
        flush=True,
    )

    print(
        "Optimizer:        "
        "SGD + Nesterov",
        flush=True,
    )

    print(
        f"Initial LR:       "
        f"{INITIAL_LR}",
        flush=True,
    )

    print(
        f"Weight decay:     "
        f"{WEIGHT_DECAY}",
        flush=True,
    )

    print(
        f"Poly power:       "
        f"{POLY_POWER}",
        flush=True,
    )

    print(
        "Loss:             "
        "0.5 BCEWithLogits + "
        "0.5 Soft Dice",
        flush=True,
    )

    print(
        "HD95:             "
        "final validation/test only",
        flush=True,
    )

    print(
        "Figures:          "
        "isolated second process",
        flush=True,
    )

    print(
        "",
        flush=True,
    )

    print(
        "Loaded common split:",
        flush=True,
    )

    print(
        COMMON_SPLIT_PATH,
        flush=True,
    )

    print(
        f"Training pairs:   "
        f"{len(train_rows)}",
        flush=True,
    )

    print(
        f"Validation pairs: "
        f"{len(val_rows)}",
        flush=True,
    )

    print(
        f"Official test:    "
        f"{len(test_rows)}",
        flush=True,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required."
        )

    device = (
        torch.device(
            "cuda"
        )
    )

    print(
        "",
        flush=True,
    )

    print(
        f"GPU: "
        f"{torch.cuda.get_device_name(0)}",
        flush=True,
    )

    model = (
        SegmenterViTS16()
        .to(
            device
        )
    )

    total_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )

    encoder_parameters = sum(
        parameter.numel()
        for parameter
        in model.encoder.parameters()
    )

    decoder_parameters = sum(
        parameter.numel()
        for parameter
        in model.decoder.parameters()
    )

    print(
        f"Total parameters:     "
        f"{total_parameters:,}",
        flush=True,
    )

    print(
        f"Encoder parameters:   "
        f"{encoder_parameters:,}",
        flush=True,
    )

    print(
        f"Decoder parameters:   "
        f"{decoder_parameters:,}",
        flush=True,
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}",
        flush=True,
    )

    # Small binary decoder adaptation should remain in the same
    # parameter regime as official Seg-S-Mask/16 (~27M).
    if not (
        24_000_000
        <= total_parameters
        <= 28_500_000
    ):
        raise RuntimeError(
            "Unexpected Segmenter ViT-S/16 parameter count: "
            f"{total_parameters:,}"
        )

    criterion = (
        BCEDiceLoss()
    )

    optimizer = (
        torch.optim.SGD(
            model.parameters(),
            lr=INITIAL_LR,
            momentum=MOMENTUM,
            weight_decay=WEIGHT_DECAY,
            nesterov=True,
        )
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    history = []

    history_fields = [
        "epoch",
        "learning_rate",
        "epoch_seconds",
        "train_loss",
        "train_dice",
        "train_iou",
        "train_precision",
        "train_recall",
        "val_loss",
        "val_dice",
        "val_iou",
        "val_precision",
        "val_recall",
    ]

    best_val_dice = (
        -float(
            "inf"
        )
    )

    best_epoch = 0

    non_improving_epochs = 0

    torch.cuda.reset_peak_memory_stats(
        device
    )

    training_start = (
        time.perf_counter()
    )

    print(
        "",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        "TRAINING",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    for epoch in range(
        1,
        MAX_EPOCHS
        + 1,
    ):
        epoch_start = (
            time.perf_counter()
        )

        learning_rate = (
            polynomial_lr(
                epoch
                - 1
            )
        )

        set_lr(
            optimizer,
            learning_rate,
        )

        train_stats = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                epoch,
            )
        )

        val_stats, val_per_image = (
            evaluate_overlap(
                model,
                val_loader,
                criterion,
                device,
            )
        )

        epoch_seconds = (
            time.perf_counter()
            - epoch_start
        )

        history_row = {
            "epoch": epoch,
            "learning_rate": (
                learning_rate
            ),
            "epoch_seconds": (
                epoch_seconds
            ),
            "train_loss": (
                train_stats[
                    "loss"
                ]
            ),
            "train_dice": (
                train_stats[
                    "dice"
                ]
            ),
            "train_iou": (
                train_stats[
                    "iou"
                ]
            ),
            "train_precision": (
                train_stats[
                    "precision"
                ]
            ),
            "train_recall": (
                train_stats[
                    "recall"
                ]
            ),
            "val_loss": (
                val_stats[
                    "loss"
                ]
            ),
            "val_dice": (
                val_stats[
                    "dice"
                ]
            ),
            "val_iou": (
                val_stats[
                    "iou"
                ]
            ),
            "val_precision": (
                val_stats[
                    "precision"
                ]
            ),
            "val_recall": (
                val_stats[
                    "recall"
                ]
            ),
        }

        history.append(
            history_row
        )

        write_csv_rows(
            METRICS_DIR
            / "history.csv",
            history,
            fieldnames=history_fields,
        )

        improved = (
            val_stats[
                "dice"
            ]
            > best_val_dice
        )

        if improved:
            best_val_dice = (
                val_stats[
                    "dice"
                ]
            )

            best_epoch = (
                epoch
            )

            non_improving_epochs = 0

            save_checkpoint(
                CHECKPOINT_DIR
                / "best_model.pth",
                model,
                optimizer,
                epoch,
                best_val_dice,
                history,
            )

            write_csv_rows(
                METRICS_DIR
                / "best_validation_per_image.csv",
                val_per_image,
            )

            save_json(
                METRICS_DIR
                / "best_validation_metrics.json",
                {
                    "epoch": epoch,
                    **val_stats,
                },
            )

            marker = (
                "  <-- BEST"
            )

        else:
            non_improving_epochs += (
                1
            )

            marker = ""

        save_checkpoint(
            CHECKPOINT_DIR
            / "last_model.pth",
            model,
            optimizer,
            epoch,
            best_val_dice,
            history,
        )

        print(
            f"Epoch "
            f"{epoch:03d}/"
            f"{MAX_EPOCHS} | "
            f"LR "
            f"{learning_rate:.6f} | "
            f"Train Loss "
            f"{train_stats['loss']:.4f} | "
            f"Train Dice "
            f"{train_stats['dice']:.4f} | "
            f"Val Loss "
            f"{val_stats['loss']:.4f} | "
            f"Val Dice "
            f"{val_stats['dice']:.4f} | "
            f"IoU "
            f"{val_stats['iou']:.4f} | "
            f"P "
            f"{val_stats['precision']:.4f} | "
            f"R "
            f"{val_stats['recall']:.4f} | "
            f"{epoch_seconds:.1f}s"
            f"{marker}",
            flush=True,
        )

        if (
            epoch
            >= MIN_EPOCH_BEFORE_STOP
            and non_improving_epochs
            >= PATIENCE
        ):
            print(
                f"Early stopping at "
                f"epoch {epoch}. "
                f"Best epoch="
                f"{best_epoch}, "
                f"Dice="
                f"{best_val_dice:.6f}",
                flush=True,
            )

            break

    training_seconds = (
        time.perf_counter()
        - training_start
    )

    peak_vram_gib = (
        torch.cuda.max_memory_allocated(
            device
        )
        / 1024
        ** 3
    )

    # --------------------------------------------------------
    # RESTORE BEST CHECKPOINT
    # --------------------------------------------------------

    print(
        "",
        flush=True,
    )

    print(
        "Restoring best checkpoint...",
        flush=True,
    )

    best_checkpoint = (
        torch.load(
            CHECKPOINT_DIR
            / "best_model.pth",
            map_location=device,
            weights_only=False,
        )
    )

    model.load_state_dict(
        best_checkpoint[
            "model_state_dict"
        ]
    )

    print(
        f"Restored epoch "
        f"{best_checkpoint['epoch']} "
        f"(Dice="
        f"{best_checkpoint['best_val_dice']:.6f})",
        flush=True,
    )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    print(
        "",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        "FINAL VALIDATION",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    final_val_stats, final_val_rows = (
        evaluate_final(
            model,
            val_loader,
            device,
            "validation",
        )
    )

    write_csv_rows(
        METRICS_DIR
        / "final_validation_per_image.csv",
        final_val_rows,
    )

    save_json(
        METRICS_DIR
        / "final_validation_metrics.json",
        final_val_stats,
    )

    print(
        f"Validation Dice:      "
        f"{final_val_stats['dice']:.6f}",
        flush=True,
    )

    print(
        f"Validation IoU:       "
        f"{final_val_stats['iou']:.6f}",
        flush=True,
    )

    print(
        f"Validation Precision: "
        f"{final_val_stats['precision']:.6f}",
        flush=True,
    )

    print(
        f"Validation Recall:    "
        f"{final_val_stats['recall']:.6f}",
        flush=True,
    )

    print(
        f"Validation HD95(px):  "
        f"{final_val_stats['hd95_pixels']:.6f}",
        flush=True,
    )

    # --------------------------------------------------------
    # OFFICIAL TEST
    # --------------------------------------------------------

    print(
        "",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        "OFFICIAL TEST",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    test_stats, test_rows_metrics = (
        evaluate_final(
            model,
            test_loader,
            device,
            "test",
        )
    )

    write_csv_rows(
        METRICS_DIR
        / "test_per_image_metrics.csv",
        test_rows_metrics,
    )

    save_json(
        METRICS_DIR
        / "test_metrics.json",
        test_stats,
    )

    print(
        f"Test Dice:      "
        f"{test_stats['dice']:.6f}",
        flush=True,
    )

    print(
        f"Test IoU:       "
        f"{test_stats['iou']:.6f}",
        flush=True,
    )

    print(
        f"Test Precision: "
        f"{test_stats['precision']:.6f}",
        flush=True,
    )

    print(
        f"Test Recall:    "
        f"{test_stats['recall']:.6f}",
        flush=True,
    )

    print(
        f"Test HD95(px):  "
        f"{test_stats['hd95_pixels']:.6f}",
        flush=True,
    )

    # --------------------------------------------------------
    # GPU-ONLY FORWARD THROUGHPUT
    # --------------------------------------------------------

    forward_images_per_second = (
        measure_forward_throughput(
            model,
            test_loader,
            device,
        )
    )

    print(
        f"GPU-only forward throughput: "
        f"{forward_images_per_second:.2f} "
        f"img/s",
        flush=True,
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    final_summary = {
        "model": MODEL_NAME,
        "seed": SEED,
        "architecture": (
            "ViT-S/16 encoder + "
            "2-layer Mask Transformer decoder"
        ),
        "binary_adaptation": (
            "one foreground class embedding "
            "and one tumor mask logit"
        ),
        "input_size": IMAGE_SIZE,
        "patch_size": PATCH_SIZE,
        "batch_size": BATCH_SIZE,
        "parameters": total_parameters,
        "encoder_parameters": (
            encoder_parameters
        ),
        "decoder_parameters": (
            decoder_parameters
        ),
        "trainable_parameters": (
            trainable_parameters
        ),
        "pretraining": BACKBONE_NAME,
        "optimizer": (
            "SGD + Nesterov"
        ),
        "initial_lr": INITIAL_LR,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": (
            "Polynomial"
        ),
        "poly_power": POLY_POWER,
        "loss": (
            "0.5 BCEWithLogits + "
            "0.5 Soft Dice"
        ),
        "best_epoch": (
            best_checkpoint[
                "epoch"
            ]
        ),
        "best_val_dice": (
            best_checkpoint[
                "best_val_dice"
            ]
        ),
        "validation_dice": (
            final_val_stats[
                "dice"
            ]
        ),
        "validation_iou": (
            final_val_stats[
                "iou"
            ]
        ),
        "validation_precision": (
            final_val_stats[
                "precision"
            ]
        ),
        "validation_recall": (
            final_val_stats[
                "recall"
            ]
        ),
        "validation_hd95_pixels": (
            final_val_stats[
                "hd95_pixels"
            ]
        ),
        "test_dice": (
            test_stats[
                "dice"
            ]
        ),
        "test_iou": (
            test_stats[
                "iou"
            ]
        ),
        "test_precision": (
            test_stats[
                "precision"
            ]
        ),
        "test_recall": (
            test_stats[
                "recall"
            ]
        ),
        "test_hd95_pixels": (
            test_stats[
                "hd95_pixels"
            ]
        ),
        "gpu_only_forward_images_per_second": (
            forward_images_per_second
        ),
        "peak_cuda_allocated_gib": (
            peak_vram_gib
        ),
        "training_time_seconds": (
            training_seconds
        ),
        "training_time_hours": (
            training_seconds
            / 3600.0
        ),
        "hd95_empty_case_rule": (
            "both empty -> 0; "
            "one empty -> NaN; "
            "mean ignores NaN"
        ),
    }

    save_json(
        METRICS_DIR
        / "final_summary.json",
        final_summary,
    )

    print(
        "",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        "TRAINING + EVALUATION COMPLETE",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        f"Best epoch:          "
        f"{best_checkpoint['epoch']}",
        flush=True,
    )

    print(
        f"Best Val Dice:       "
        f"{best_checkpoint['best_val_dice']:.6f}",
        flush=True,
    )

    print(
        f"Test Dice:           "
        f"{test_stats['dice']:.6f}",
        flush=True,
    )

    print(
        f"Peak CUDA allocated: "
        f"{peak_vram_gib:.2f} GiB",
        flush=True,
    )

    print(
        f"Training time:       "
        f"{training_seconds / 3600.0:.2f} h",
        flush=True,
    )

    print(
        f"Outputs:\n"
        f"{RUN_DIR}",
        flush=True,
    )


# ============================================================
# STAGE 2 — FIGURES
# ============================================================

def figures_stage():
    import numpy as np
    import pandas as pd
    from PIL import Image

    import matplotlib
    matplotlib.use(
        "Agg"
    )
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        "SEGMENTER ViT-S/16 — FIGURES",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        "NO PyTorch | NO timm | NO SciPy",
        flush=True,
    )

    history = pd.read_csv(
        METRICS_DIR
        / "history.csv"
    )

    epochs = history[
        "epoch"
    ]

    def save_curve(
        series,
        ylabel,
        title,
        filename,
    ):
        plt.figure(
            figsize=(
                8,
                5,
            )
        )

        for label, values in series.items():
            plt.plot(
                epochs,
                values,
                label=label,
            )

        plt.xlabel(
            "Epoch"
        )
        plt.ylabel(
            ylabel
        )
        plt.title(
            title
        )
        plt.grid(
            alpha=0.25
        )

        if len(
            series
        ) > 1:
            plt.legend()

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR
            / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        print(
            f"Saved: {filename}",
            flush=True,
        )

    save_curve(
        {
            "Train": (
                history[
                    "train_loss"
                ]
            ),
            "Validation": (
                history[
                    "val_loss"
                ]
            ),
        },
        "Loss",
        (
            "Segmenter ViT-S/16 "
            "Training and Validation Loss"
        ),
        "loss_curve.png",
    )

    save_curve(
        {
            "Train": (
                history[
                    "train_dice"
                ]
            ),
            "Validation": (
                history[
                    "val_dice"
                ]
            ),
        },
        "Dice",
        (
            "Segmenter ViT-S/16 "
            "Training and Validation Dice"
        ),
        "dice_curve.png",
    )

    save_curve(
        {
            "Train": (
                history[
                    "train_iou"
                ]
            ),
            "Validation": (
                history[
                    "val_iou"
                ]
            ),
        },
        "IoU",
        (
            "Segmenter ViT-S/16 "
            "Training and Validation IoU"
        ),
        "iou_curve.png",
    )

    save_curve(
        {
            "Validation Precision": (
                history[
                    "val_precision"
                ]
            ),
            "Validation Recall": (
                history[
                    "val_recall"
                ]
            ),
        },
        "Score",
        (
            "Segmenter ViT-S/16 "
            "Validation Precision / Recall"
        ),
        "precision_recall_curve.png",
    )

    save_curve(
        {
            "Learning Rate": (
                history[
                    "learning_rate"
                ]
            ),
        },
        "Learning Rate",
        (
            "Segmenter ViT-S/16 "
            "Polynomial LR Schedule"
        ),
        "learning_rate_curve.png",
    )

    # Dashboard
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(
            12,
            9,
        ),
    )

    axes[
        0,
        0,
    ].plot(
        epochs,
        history[
            "train_loss"
        ],
        label="Train",
    )

    axes[
        0,
        0,
    ].plot(
        epochs,
        history[
            "val_loss"
        ],
        label="Validation",
    )

    axes[
        0,
        0,
    ].set_title(
        "Loss"
    )

    axes[
        0,
        0,
    ].legend()

    axes[
        0,
        0,
    ].grid(
        alpha=0.25
    )

    axes[
        0,
        1,
    ].plot(
        epochs,
        history[
            "train_dice"
        ],
        label="Train",
    )

    axes[
        0,
        1,
    ].plot(
        epochs,
        history[
            "val_dice"
        ],
        label="Validation",
    )

    best_index = (
        history[
            "val_dice"
        ]
        .idxmax()
    )

    best_epoch = int(
        history.loc[
            best_index,
            "epoch",
        ]
    )

    best_dice = float(
        history.loc[
            best_index,
            "val_dice",
        ]
    )

    axes[
        0,
        1,
    ].axvline(
        best_epoch,
        linestyle="--",
        alpha=0.7,
    )

    axes[
        0,
        1,
    ].set_title(
        f"Dice — Best epoch "
        f"{best_epoch}, "
        f"{best_dice:.4f}"
    )

    axes[
        0,
        1,
    ].legend()

    axes[
        0,
        1,
    ].grid(
        alpha=0.25
    )

    axes[
        1,
        0,
    ].plot(
        epochs,
        history[
            "val_iou"
        ],
        label="IoU",
    )

    axes[
        1,
        0,
    ].plot(
        epochs,
        history[
            "val_precision"
        ],
        label="Precision",
    )

    axes[
        1,
        0,
    ].plot(
        epochs,
        history[
            "val_recall"
        ],
        label="Recall",
    )

    axes[
        1,
        0,
    ].set_title(
        "Validation Metrics"
    )

    axes[
        1,
        0,
    ].legend()

    axes[
        1,
        0,
    ].grid(
        alpha=0.25
    )

    axes[
        1,
        1,
    ].plot(
        epochs,
        history[
            "learning_rate"
        ],
    )

    axes[
        1,
        1,
    ].set_title(
        "Learning Rate"
    )

    axes[
        1,
        1,
    ].grid(
        alpha=0.25
    )

    for axis in axes.flat:
        axis.set_xlabel(
            "Epoch"
        )

    figure.suptitle(
        (
            "Segmenter ViT-S/16 — "
            "BRISC Segmentation — "
            f"Seed {SEED}"
        )
    )

    figure.tight_layout(
        rect=[
            0,
            0,
            1,
            0.96,
        ]
    )

    figure.savefig(
        FIGURES_DIR
        / "training_summary.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    print(
        "Saved: training_summary.png",
        flush=True,
    )

    # --------------------------------------------------------
    # QUALITATIVE FIGURES
    # --------------------------------------------------------

    def load_grayscale(
        path,
    ):
        image = (
            Image.open(
                path
            )
            .convert(
                "L"
            )
            .resize(
                (
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ),
                Image.Resampling.BILINEAR,
            )
        )

        return (
            np.asarray(
                image,
                dtype=np.float32,
            )
            / 255.0
        )

    def load_binary_mask(
        path,
    ):
        image = (
            Image.open(
                path
            )
            .convert(
                "L"
            )
            .resize(
                (
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ),
                Image.Resampling.NEAREST,
            )
        )

        return (
            np.asarray(
                image,
                dtype=np.uint8,
            )
            >= 128
        ).astype(
            np.uint8
        )

    def make_overlay(
        image,
        ground_truth,
        prediction,
    ):
        result = np.stack(
            [
                image,
                image,
                image,
            ],
            axis=-1,
        )

        tp = (
            (
                ground_truth
                == 1
            )
            & (
                prediction
                == 1
            )
        )

        fp = (
            (
                ground_truth
                == 0
            )
            & (
                prediction
                == 1
            )
        )

        fn = (
            (
                ground_truth
                == 1
            )
            & (
                prediction
                == 0
            )
        )

        alpha = 0.70

        # TP -> green.
        result[
            tp,
            0,
        ] *= (
            1.0
            - alpha
        )

        result[
            tp,
            1,
        ] = (
            result[
                tp,
                1,
            ]
            * (
                1.0
                - alpha
            )
            + alpha
        )

        result[
            tp,
            2,
        ] *= (
            1.0
            - alpha
        )

        # FP -> red.
        result[
            fp,
            0,
        ] = (
            result[
                fp,
                0,
            ]
            * (
                1.0
                - alpha
            )
            + alpha
        )

        result[
            fp,
            1,
        ] *= (
            1.0
            - alpha
        )

        result[
            fp,
            2,
        ] *= (
            1.0
            - alpha
        )

        # FN -> blue.
        result[
            fn,
            0,
        ] *= (
            1.0
            - alpha
        )

        result[
            fn,
            1,
        ] *= (
            1.0
            - alpha
        )

        result[
            fn,
            2,
        ] = (
            result[
                fn,
                2,
            ]
            * (
                1.0
                - alpha
            )
            + alpha
        )

        return np.clip(
            result,
            0,
            1,
        )

    def qualitative_panel(
        metrics_csv,
        prediction_dir,
        filename,
        title,
        number=12,
    ):
        dataframe = (
            pd.read_csv(
                metrics_csv
            )
            .sort_values(
                "dice"
            )
            .reset_index(
                drop=True
            )
        )

        indices = (
            np.linspace(
                0,
                len(
                    dataframe
                )
                - 1,
                min(
                    number,
                    len(
                        dataframe
                    ),
                ),
            )
            .round()
            .astype(
                int
            )
        )

        selected = (
            dataframe.iloc[
                indices
            ]
            .reset_index(
                drop=True
            )
        )

        figure, axes = plt.subplots(
            len(
                selected
            ),
            4,
            figsize=(
                12,
                2.8
                * len(
                    selected
                ),
            ),
        )

        if len(
            selected
        ) == 1:
            axes = np.expand_dims(
                axes,
                axis=0,
            )

        for row_index, row in selected.iterrows():
            image = load_grayscale(
                Path(
                    row[
                        "image_path"
                    ]
                )
            )

            ground_truth = load_binary_mask(
                Path(
                    row[
                        "mask_path"
                    ]
                )
            )

            prediction = load_binary_mask(
                prediction_dir
                / f"{row['id']}.png"
            )

            overlay = make_overlay(
                image,
                ground_truth,
                prediction,
            )

            axes[
                row_index,
                0,
            ].imshow(
                image,
                cmap="gray",
            )

            axes[
                row_index,
                0,
            ].set_title(
                f"MRI\n"
                f"{row['id']}"
            )

            axes[
                row_index,
                1,
            ].imshow(
                ground_truth,
                cmap="gray",
                vmin=0,
                vmax=1,
            )

            axes[
                row_index,
                1,
            ].set_title(
                "Ground Truth"
            )

            axes[
                row_index,
                2,
            ].imshow(
                prediction,
                cmap="gray",
                vmin=0,
                vmax=1,
            )

            axes[
                row_index,
                2,
            ].set_title(
                f"Prediction\n"
                f"Dice="
                f"{row['dice']:.3f}"
            )

            axes[
                row_index,
                3,
            ].imshow(
                overlay
            )

            axes[
                row_index,
                3,
            ].set_title(
                "TP / FP / FN"
            )

            for column_index in range(
                4
            ):
                axes[
                    row_index,
                    column_index,
                ].axis(
                    "off"
                )

        figure.suptitle(
            (
                title
                + "\nGreen=TP, "
                + "Red=FP, "
                + "Blue=FN"
            ),
            fontsize=14,
            y=0.999,
        )

        figure.tight_layout(
            rect=[
                0,
                0,
                1,
                0.985,
            ]
        )

        figure.savefig(
            FIGURES_DIR
            / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(
            figure
        )

        print(
            f"Saved: {filename}",
            flush=True,
        )

    def best_median_worst(
        metrics_csv,
        prediction_dir,
        filename,
        title,
    ):
        dataframe = (
            pd.read_csv(
                metrics_csv
            )
            .sort_values(
                "dice"
            )
            .reset_index(
                drop=True
            )
        )

        selected = (
            pd.DataFrame(
                [
                    dataframe.iloc[
                        0
                    ],
                    dataframe.iloc[
                        len(
                            dataframe
                        )
                        // 2
                    ],
                    dataframe.iloc[
                        -1
                    ],
                ]
            )
            .reset_index(
                drop=True
            )
        )

        labels = (
            "Worst",
            "Median",
            "Best",
        )

        figure, axes = plt.subplots(
            3,
            4,
            figsize=(
                12,
                9,
            ),
        )

        for row_index, row in selected.iterrows():
            image = load_grayscale(
                Path(
                    row[
                        "image_path"
                    ]
                )
            )

            ground_truth = load_binary_mask(
                Path(
                    row[
                        "mask_path"
                    ]
                )
            )

            prediction = load_binary_mask(
                prediction_dir
                / f"{row['id']}.png"
            )

            overlay = make_overlay(
                image,
                ground_truth,
                prediction,
            )

            axes[
                row_index,
                0,
            ].imshow(
                image,
                cmap="gray",
            )

            axes[
                row_index,
                0,
            ].set_title(
                f"{labels[row_index]} MRI\n"
                f"{row['id']}"
            )

            axes[
                row_index,
                1,
            ].imshow(
                ground_truth,
                cmap="gray",
                vmin=0,
                vmax=1,
            )

            axes[
                row_index,
                1,
            ].set_title(
                "Ground Truth"
            )

            axes[
                row_index,
                2,
            ].imshow(
                prediction,
                cmap="gray",
                vmin=0,
                vmax=1,
            )

            axes[
                row_index,
                2,
            ].set_title(
                f"Prediction\n"
                f"Dice="
                f"{row['dice']:.3f}"
            )

            axes[
                row_index,
                3,
            ].imshow(
                overlay
            )

            axes[
                row_index,
                3,
            ].set_title(
                "TP / FP / FN"
            )

            for column_index in range(
                4
            ):
                axes[
                    row_index,
                    column_index,
                ].axis(
                    "off"
                )

        figure.suptitle(
            (
                title
                + "\nGreen=TP, "
                + "Red=FP, "
                + "Blue=FN"
            ),
            fontsize=14,
        )

        figure.tight_layout(
            rect=[
                0,
                0,
                1,
                0.96,
            ]
        )

        figure.savefig(
            FIGURES_DIR
            / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(
            figure
        )

        print(
            f"Saved: {filename}",
            flush=True,
        )

    qualitative_panel(
        METRICS_DIR
        / "final_validation_per_image.csv",
        PREDICTIONS_DIR
        / "validation",
        "validation_qualitative_examples.png",
        (
            "Segmenter ViT-S/16 "
            f"Validation — Seed {SEED}"
        ),
    )

    best_median_worst(
        METRICS_DIR
        / "final_validation_per_image.csv",
        PREDICTIONS_DIR
        / "validation",
        "validation_best_median_worst.png",
        (
            "Segmenter ViT-S/16 "
            "Validation Cases"
        ),
    )

    qualitative_panel(
        METRICS_DIR
        / "test_per_image_metrics.csv",
        PREDICTIONS_DIR
        / "test",
        "test_qualitative_examples.png",
        (
            "Segmenter ViT-S/16 "
            f"Official Test — Seed {SEED}"
        ),
    )

    best_median_worst(
        METRICS_DIR
        / "test_per_image_metrics.csv",
        PREDICTIONS_DIR
        / "test",
        "test_best_median_worst.png",
        (
            "Segmenter ViT-S/16 "
            "Official Test Cases"
        ),
    )

    print(
        "",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        "FIGURE GENERATION COMPLETE",
        flush=True,
    )

    print(
        "=" * 78,
        flush=True,
    )

    print(
        FIGURES_DIR,
        flush=True,
    )


# ============================================================
# PARENT LAUNCHER
# ============================================================

def run_child_stream(
    stage,
    log_filename,
):
    script_path = Path(
        __file__
    ).resolve()

    LOGS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        sys.executable,
        "-u",
        str(
            script_path
        ),
        "--stage",
        stage,
    ]

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    log_path = (
        LOGS_DIR
        / log_filename
    )

    with log_path.open(
        "w",
        encoding="utf-8",
    ) as log_file:
        assert (
            process.stdout
            is not None
        )

        for line in process.stdout:
            print(
                line,
                end="",
                flush=True,
            )

            log_file.write(
                line
            )

            log_file.flush()

    return_code = (
        process.wait()
    )

    if return_code != 0:
        raise RuntimeError(
            f"Stage '{stage}' failed "
            f"with exit code {return_code}. "
            f"Full log:\n{log_path}"
        )


def parent():
    print(
        "=" * 78
    )

    print(
        "SEGMENTER ViT-S/16 — SAFE TWO-PROCESS PIPELINE"
    )

    print(
        "=" * 78
    )

    print(
        "1) train/eval child: "
        "PyTorch + timm, no Matplotlib/SciPy"
    )

    print(
        "2) figures child: "
        "Matplotlib, no PyTorch/timm/SciPy"
    )

    print(
        f"Batch 24 | Seed {SEED}"
    )

    print()

    run_child_stream(
        "train_eval",
        "training_and_evaluation.log",
    )

    print()

    print(
        "Training/evaluation process "
        "closed cleanly."
    )

    print(
        "Starting isolated figure process..."
    )

    print()

    run_child_stream(
        "figures",
        "figure_generation.log",
    )

    print()

    print(
        "=" * 78
    )

    print(
        "ALL COMPLETE"
    )

    print(
        "=" * 78
    )

    print(
        f"Outputs:\n"
        f"{RUN_DIR}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=(
            "train_eval",
            "figures",
        ),
        default=None,
    )

    arguments = (
        parser.parse_args()
    )

    if (
        arguments.stage
        == "train_eval"
    ):
        train_eval_stage()

    elif (
        arguments.stage
        == "figures"
    ):
        figures_stage()

    else:
        parent()
