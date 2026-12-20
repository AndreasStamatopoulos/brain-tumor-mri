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
MODEL_ROOT = BASE_ROOT / "Models" / "UMAMBA"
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
    ]
    old = [p for p in markers if p.exists()]
    if old:
        raise RuntimeError(
            f"Existing U-Mamba_Bot seed_{seed} run detected.\n"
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
        shutil.copy2(src, CODE_DIR / "umamba_bot_2d_multiseed.py")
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
    #
    # U-Mamba_Bot 2D thesis adaptation.
    #
    # The official U-Mamba_Bot architecture places Mamba only at the
    # deepest encoder representation. The original implementation uses
    # the external mamba-ssm package and compiled CUDA kernels.
    #
    # This thesis adaptation keeps the U-Mamba_Bot architecture concept
    # but implements the Mamba-1 selective state-space recurrence using
    # only standard PyTorch operations. No mamba-ssm, causal-conv1d, or
    # custom CUDA/Triton extension is required.
    #
    # Fixed BRISC 2D configuration:
    #   stages:              6
    #   channels:            [32, 64, 128, 256, 512, 512]
    #   strides:             [1, 2, 2, 2, 2, 2]
    #   encoder blocks:      [1, 3, 4, 1, 1, 1]
    #   decoder blocks:      [1, 1, 1, 1, 1]
    #   bottleneck grid:     7 x 7 for 224 x 224 input
    #   Mamba sequence:      49 tokens, d_model=512
    #   Mamba d_state:       16
    #   Mamba d_conv:        4
    #   Mamba expand:        2
    #   normalization:       InstanceNorm2d in CNN, LayerNorm before Mamba
    #   activation:          LeakyReLU in CNN, SiLU in Mamba
    #   deep supervision:    disabled for the common thesis benchmark
    #   initialization:      from scratch

    def _norm2d(channels: int):
        return nn.InstanceNorm2d(
            channels,
            eps=1e-5,
            affine=True,
        )

    class BasicResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
            super().__init__()

            self.conv1 = nn.Conv2d(
                in_ch, out_ch, 3,
                stride=stride, padding=1, bias=True
            )
            self.norm1 = _norm2d(out_ch)
            self.act1 = nn.LeakyReLU(inplace=True)

            self.conv2 = nn.Conv2d(
                out_ch, out_ch, 3,
                stride=1, padding=1, bias=True
            )
            self.norm2 = _norm2d(out_ch)
            self.act2 = nn.LeakyReLU(inplace=True)

            # Official U-Mamba BasicResBlock is used with
            # use_1x1conv=True, so keep the projection unconditionally.
            self.proj = nn.Conv2d(
                in_ch, out_ch, 1,
                stride=stride, bias=True
            )

        def forward(self, x):
            residual = self.proj(x)
            y = self.act1(self.norm1(self.conv1(x)))
            y = self.norm2(self.conv2(y))
            return self.act2(y + residual)

    class BasicBlockD(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
            super().__init__()

            self.conv1 = nn.Conv2d(
                in_ch, out_ch, 3,
                stride=stride, padding=1, bias=True
            )
            self.norm1 = _norm2d(out_ch)
            self.act1 = nn.LeakyReLU(inplace=True)

            self.conv2 = nn.Conv2d(
                out_ch, out_ch, 3,
                stride=1, padding=1, bias=True
            )
            self.norm2 = _norm2d(out_ch)
            self.act2 = nn.LeakyReLU(inplace=True)

            skip_ops = []
            if stride != 1:
                skip_ops.append(
                    nn.AvgPool2d(
                        kernel_size=stride,
                        stride=stride,
                    )
                )

            if in_ch != out_ch:
                skip_ops.extend([
                    nn.Conv2d(
                        in_ch, out_ch, 1,
                        stride=1, bias=False
                    ),
                    _norm2d(out_ch),
                ])

            self.skip = (
                nn.Sequential(*skip_ops)
                if skip_ops
                else nn.Identity()
            )

        def forward(self, x):
            residual = self.skip(x)
            y = self.act1(self.norm1(self.conv1(x)))
            y = self.norm2(self.conv2(y))
            return self.act2(y + residual)

    class PureTorchMamba(nn.Module):
        """
        Mamba-1 mathematical slow path written in standard PyTorch.

        Shape:
            (B, L, d_model) -> (B, L, d_model)

        The selective scan is an explicit recurrence over sequence
        positions. In this U-Mamba_Bot configuration L=49, so the
        unfused implementation remains practical on the bottleneck.
        """
        def __init__(
            self,
            d_model: int,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            dt_rank="auto",
            dt_min: float = 0.001,
            dt_max: float = 0.1,
            dt_init_floor: float = 1e-4,
        ):
            super().__init__()

            self.d_model = int(d_model)
            self.d_state = int(d_state)
            self.d_conv = int(d_conv)
            self.expand = int(expand)

            self.d_inner = self.expand * self.d_model
            self.dt_rank = (
                math.ceil(self.d_model / 16)
                if dt_rank == "auto"
                else int(dt_rank)
            )

            self.in_proj = nn.Linear(
                self.d_model,
                2 * self.d_inner,
                bias=False,
            )

            self.conv1d = nn.Conv1d(
                self.d_inner,
                self.d_inner,
                kernel_size=self.d_conv,
                groups=self.d_inner,
                padding=self.d_conv - 1,
                bias=True,
            )

            self.act = nn.SiLU()

            self.x_proj = nn.Linear(
                self.d_inner,
                self.dt_rank + 2 * self.d_state,
                bias=False,
            )

            self.dt_proj = nn.Linear(
                self.dt_rank,
                self.d_inner,
                bias=True,
            )

            dt_init_std = self.dt_rank ** -0.5
            nn.init.uniform_(
                self.dt_proj.weight,
                -dt_init_std,
                dt_init_std,
            )

            dt = torch.exp(
                torch.rand(self.d_inner)
                * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            ).clamp(min=dt_init_floor)

            inv_dt = dt + torch.log(-torch.expm1(-dt))
            with torch.no_grad():
                self.dt_proj.bias.copy_(inv_dt)

            A = torch.arange(
                1,
                self.d_state + 1,
                dtype=torch.float32,
            ).unsqueeze(0).repeat(self.d_inner, 1)

            self.A_log = nn.Parameter(torch.log(A))
            self.D = nn.Parameter(
                torch.ones(self.d_inner, dtype=torch.float32)
            )

            self.out_proj = nn.Linear(
                self.d_inner,
                self.d_model,
                bias=False,
            )

        def forward(self, hidden_states):
            if hidden_states.ndim != 3:
                raise RuntimeError(
                    "PureTorchMamba expects (B, L, D)."
                )

            batch, seqlen, dim = hidden_states.shape
            if dim != self.d_model:
                raise RuntimeError(
                    f"Mamba input dim={dim}; expected {self.d_model}."
                )

            # B,L,D -> B,2*d_inner,L
            xz = self.in_proj(hidden_states).transpose(1, 2)
            x, z = xz.chunk(2, dim=1)

            # Causal local mixing.
            x = self.conv1d(x)[..., :seqlen]
            x = self.act(x)

            # Input-dependent dt, B, C.
            projected = self.x_proj(x.transpose(1, 2))
            dt_raw, B_seq, C_seq = torch.split(
                projected,
                [self.dt_rank, self.d_state, self.d_state],
                dim=-1,
            )

            # Apply only the low-rank dt projection weight here.
            # Bias enters immediately before softplus in the recurrence.
            dt = F.linear(
                dt_raw,
                self.dt_proj.weight,
                bias=None,
            )

            A = -torch.exp(
                self.A_log.float()
            ).to(dtype=x.dtype)

            state = torch.zeros(
                batch,
                self.d_inner,
                self.d_state,
                device=x.device,
                dtype=x.dtype,
            )

            outputs = []

            for t in range(seqlen):
                delta_t = F.softplus(
                    dt[:, t, :]
                    + self.dt_proj.bias.to(dtype=dt.dtype)
                )

                B_t = B_seq[:, t, :]
                C_t = C_seq[:, t, :]
                x_t = x[:, :, t]

                dA = torch.exp(
                    delta_t.unsqueeze(-1)
                    * A.unsqueeze(0)
                )

                dB = (
                    delta_t.unsqueeze(-1)
                    * B_t.unsqueeze(1)
                )

                state = (
                    state * dA
                    + x_t.unsqueeze(-1) * dB
                )

                y_t = torch.einsum(
                    "bdn,bn->bd",
                    state,
                    C_t,
                )

                y_t = (
                    y_t
                    + self.D.to(dtype=y_t.dtype) * x_t
                )

                y_t = y_t * self.act(z[:, :, t])
                outputs.append(y_t)

            y = torch.stack(outputs, dim=1)
            return self.out_proj(y)

    class MambaLayer2D(nn.Module):
        def __init__(
            self,
            dim: int,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
        ):
            super().__init__()
            self.dim = int(dim)
            self.norm = nn.LayerNorm(self.dim)
            self.mamba = PureTorchMamba(
                d_model=self.dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )

        def forward(self, x):
            if x.ndim != 4:
                raise RuntimeError(
                    "MambaLayer2D expects B,C,H,W."
                )

            B, C, H, W = x.shape
            if C != self.dim:
                raise RuntimeError(
                    f"Bottleneck channels={C}; expected {self.dim}."
                )

            x_seq = (
                x.reshape(B, C, H * W)
                .transpose(1, 2)
            )

            x_seq = self.norm(x_seq)
            x_seq = self.mamba(x_seq)

            return (
                x_seq.transpose(1, 2)
                .reshape(B, C, H, W)
            )

    class UResEncoder2D(nn.Module):
        def __init__(self):
            super().__init__()

            self.features = [32, 64, 128, 256, 512, 512]
            self.blocks_per_stage = [1, 3, 4, 1, 1, 1]
            self.strides = [1, 2, 2, 2, 2, 2]

            self.stem = BasicResBlock(
                3,
                self.features[0],
                stride=1,
            )

            stages = []
            in_ch = self.features[0]

            for out_ch, n_blocks, stride in zip(
                self.features,
                self.blocks_per_stage,
                self.strides,
            ):
                stage_blocks = [
                    BasicResBlock(
                        in_ch,
                        out_ch,
                        stride=stride,
                    )
                ]

                for _ in range(n_blocks - 1):
                    stage_blocks.append(
                        BasicBlockD(
                            out_ch,
                            out_ch,
                            stride=1,
                        )
                    )

                stages.append(
                    nn.Sequential(*stage_blocks)
                )
                in_ch = out_ch

            self.stages = nn.ModuleList(stages)

        def forward(self, x):
            x = self.stem(x)
            skips = []

            for stage in self.stages:
                x = stage(x)
                skips.append(x)

            return skips

    class UpsampleLayer(nn.Module):
        def __init__(
            self,
            in_ch: int,
            out_ch: int,
            scale_factor: int = 2,
        ):
            super().__init__()
            self.scale_factor = int(scale_factor)
            self.conv = nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=1,
                bias=True,
            )

        def forward(self, x):
            x = F.interpolate(
                x,
                scale_factor=self.scale_factor,
                mode="nearest",
            )
            return self.conv(x)

    class UResDecoder2D(nn.Module):
        def __init__(self, features):
            super().__init__()

            stages = []
            upsample_layers = []
            n_stages = len(features)

            for s in range(1, n_stages):
                input_features_below = features[-s]
                input_features_skip = features[-(s + 1)]

                upsample_layers.append(
                    UpsampleLayer(
                        input_features_below,
                        input_features_skip,
                        scale_factor=2,
                    )
                )

                decoder_in = (
                    2 * input_features_skip
                    if s < n_stages - 1
                    else input_features_skip
                )

                stages.append(
                    BasicResBlock(
                        decoder_in,
                        input_features_skip,
                        stride=1,
                    )
                )

            self.upsample_layers = nn.ModuleList(
                upsample_layers
            )
            self.stages = nn.ModuleList(stages)

        def forward(self, skips):
            x = skips[-1]

            for s, (up, stage) in enumerate(
                zip(self.upsample_layers, self.stages)
            ):
                x = up(x)

                if s < len(self.stages) - 1:
                    x = torch.cat(
                        [x, skips[-(s + 2)]],
                        dim=1,
                    )

                x = stage(x)

            return x

    class UMambaBot2DPureTorch(nn.Module):
        def __init__(self):
            super().__init__()

            self.encoder = UResEncoder2D()

            self.mamba_layer = MambaLayer2D(
                dim=512,
                d_state=16,
                d_conv=4,
                expand=2,
            )

            self.decoder = UResDecoder2D(
                self.encoder.features
            )

            self.head = nn.Conv2d(
                self.encoder.features[0],
                1,
                kernel_size=1,
                bias=True,
            )

            self.apply(self._init_conv2d)

        @staticmethod
        def _init_conv2d(module):
            # nnU-Net/U-Mamba-style He initialization applies to Conv2d.
            # Mamba Linear and Conv1d modules retain their own initialization.
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    a=1e-2,
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        def forward(self, x):
            skips = self.encoder(x)

            # U-Mamba_Bot: Mamba only at the deepest encoder feature.
            skips[-1] = self.mamba_layer(skips[-1])

            x = self.decoder(skips)
            return self.head(x)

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
        "model": "UMAMBA_BOT_2D_PURE_TORCH",
        "architecture": (
            "U-Mamba_Bot 2D thesis adaptation: residual CNN encoder "
            "[32,64,128,256,512,512], Pure-PyTorch Mamba-1 selective "
            "state-space block at the 7x7 bottleneck, residual CNN decoder"
        ),
        "seed": seed,
        "input_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "parameters_expected": 23_186_657,
        "initialization": "from scratch",
        "pretrained_weights": None,
        "mamba_backend": "pure PyTorch; no external Mamba package or custom CUDA extension",
        "mamba_location": "bottleneck only",
        "mamba_d_model": 512,
        "mamba_d_state": 16,
        "mamba_d_conv": 4,
        "mamba_expand": 2,
        "mamba_sequence_length_at_224": 49,
        "encoder_features": [32, 64, 128, 256, 512, 512],
        "encoder_blocks_per_stage": [1, 3, 4, 1, 1, 1],
        "encoder_strides": [1, 2, 2, 2, 2, 2],
        "decoder_blocks_per_stage": [1, 1, 1, 1, 1],
        "cnn_normalization": "InstanceNorm2d(eps=1e-5, affine=True)",
        "cnn_activation": "LeakyReLU",
        "mamba_normalization": "LayerNorm",
        "mamba_activation": "SiLU",
        "deep_supervision": False,
        "split_csv": str(SPLIT_PATH),
        "train_pairs": len(train_rows),
        "validation_pairs": len(val_rows),
        "official_test_pairs": len(test_rows),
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
        "numerical_precision": "FP32",
        "tf32": False,
        "checkpoint_policy": (
            "BEST MODEL ONLY; atomic model-state-only checkpoint; "
            "no last_model.pth; no optimizer state"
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
        f"BRISC SEGMENTATION — U-MAMBA_BOT 2D PURE PYTORCH — SEED {seed}",
        flush=True,
    )
    print("=" * 78, flush=True)
    print(f"Input:            {IMAGE_SIZE}x{IMAGE_SIZE}", flush=True)
    print(f"Batch:            {BATCH_SIZE}", flush=True)
    print(f"Seed:             {seed}", flush=True)
    print("Initialization:   from scratch", flush=True)
    print("Encoder:          residual CNN", flush=True)
    print("Bottleneck:       Pure-PyTorch Mamba-1", flush=True)
    print("Mamba location:   bottleneck only", flush=True)
    print("Mamba d_model:    512", flush=True)
    print("Mamba d_state:    16", flush=True)
    print("Mamba d_conv:     4", flush=True)
    print("Mamba expand:     2", flush=True)
    print("Bottleneck grid:  7x7 = 49 tokens", flush=True)
    print("External Mamba:   NOT USED", flush=True)
    print("Custom CUDA ext.: NOT USED", flush=True)
    print("Optimizer:        SGD + Nesterov", flush=True)
    print(f"Initial LR:       {INITIAL_LR}", flush=True)
    print(f"Weight decay:     {WEIGHT_DECAY}", flush=True)
    print(f"Poly power:       {POLY_POWER}", flush=True)
    print("Loss:             0.5 BCEWithLogits + 0.5 Soft Dice", flush=True)
    print("HD95:             final validation/test only", flush=True)
    print("Checkpoint save:  BEST ONLY; atomic; model-state only", flush=True)
    print("last_model.pth:   DISABLED", flush=True)
    print("Split CSV:", flush=True)
    print(SPLIT_PATH, flush=True)
    print(f"Training pairs:   {len(train_rows)}", flush=True)
    print(f"Validation pairs: {len(val_rows)}", flush=True)
    print(f"Official test:    {len(test_rows)}", flush=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    disk = shutil.disk_usage(Path.cwd())
    free_gib = disk.free / 1024**3
    print(f"Free disk space:    {free_gib:.2f} GiB", flush=True)

    if free_gib < 4.0:
        raise RuntimeError(
            "Less than 4 GiB is free on the output drive. "
            "Free disk space before starting U-Mamba training."
        )

    device = torch.device("cuda")
    print(f"GPU:              {torch.cuda.get_device_name(0)}", flush=True)

    model = UMambaBot2DPureTorch().to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    pure_mamba_params = sum(
        p.numel()
        for p in model.mamba_layer.mamba.parameters()
    )
    mamba_wrapper_params = sum(
        p.numel()
        for p in model.mamba_layer.parameters()
    )
    encoder_params = sum(
        p.numel()
        for p in model.encoder.parameters()
    )
    decoder_params = sum(
        p.numel()
        for p in model.decoder.parameters()
    )
    head_params = sum(
        p.numel()
        for p in model.head.parameters()
    )

    print(f"Total parameters:       {total_params:,}", flush=True)
    print(f"Trainable parameters:   {trainable_params:,}", flush=True)
    print(f"Encoder parameters:     {encoder_params:,}", flush=True)
    print(f"Mamba core parameters:  {pure_mamba_params:,}", flush=True)
    print(f"Mamba+LayerNorm params: {mamba_wrapper_params:,}", flush=True)
    print(f"Decoder parameters:     {decoder_params:,}", flush=True)
    print(f"Head parameters:        {head_params:,}", flush=True)

    if total_params != 23_186_657:
        raise RuntimeError(
            f"Unexpected U-Mamba_Bot parameter count: "
            f"{total_params:,}; expected 23,186,657."
        )

    if trainable_params != total_params:
        raise RuntimeError(
            "Not all parameters are trainable; scratch training "
            "of the complete model was expected."
        )

    if pure_mamba_params != 1_694_720:
        raise RuntimeError(
            f"Unexpected PureTorchMamba parameter count: "
            f"{pure_mamba_params:,}; expected 1,694,720."
        )

    if mamba_wrapper_params != 1_695_744:
        raise RuntimeError(
            f"Unexpected MambaLayer2D parameter count: "
            f"{mamba_wrapper_params:,}; expected 1,695,744."
        )

    # Forward + backward smoke test before the long run.
    model.train()

    dummy = torch.randn(
        1, 3, IMAGE_SIZE, IMAGE_SIZE,
        device=device
    )
    dummy_target = torch.zeros(
        1, 1, IMAGE_SIZE, IMAGE_SIZE,
        device=device
    )

    dummy_out = model(dummy)

    if tuple(dummy_out.shape) != (
        1, 1, IMAGE_SIZE, IMAGE_SIZE
    ):
        raise RuntimeError(
            f"Bad forward shape: {tuple(dummy_out.shape)}"
        )

    smoke_loss = F.binary_cross_entropy_with_logits(
        dummy_out,
        dummy_target,
    )
    smoke_loss.backward()

    bad_grads = []
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            bad_grads.append(name)

    if bad_grads:
        raise RuntimeError(
            "Non-finite gradients in startup smoke test: "
            + ", ".join(bad_grads[:10])
        )

    model.zero_grad(set_to_none=True)
    del dummy, dummy_target, dummy_out, smoke_loss
    torch.cuda.empty_cache()

    print(
        "Forward-shape check: PASS (1,3,224,224 -> 1,1,224,224)",
        flush=True,
    )
    print(
        "Backward finite-gradient check: PASS",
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
                    "model_name": "UMAMBA_BOT_2D_PURE_TORCH",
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
        "model": "UMAMBA_BOT_2D_PURE_TORCH",
        "seed": seed,
        "architecture": (
            "U-Mamba_Bot 2D thesis adaptation with residual CNN encoder, "
            "Pure-PyTorch Mamba-1 bottleneck, residual CNN decoder"
        ),
        "input_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "parameters": total_params,
        "encoder_parameters": encoder_params,
        "mamba_core_parameters": pure_mamba_params,
        "mamba_wrapper_parameters": mamba_wrapper_params,
        "decoder_parameters": decoder_params,
        "head_parameters": head_params,
        "initialization": "from scratch",
        "pretrained_weights": None,
        "mamba_backend": "pure PyTorch",
        "uses_external_mamba_package": False,
        "uses_custom_cuda_extensions": False,
        "mamba_location": "bottleneck only",
        "mamba_d_model": 512,
        "mamba_d_state": 16,
        "mamba_d_conv": 4,
        "mamba_expand": 2,
        "mamba_sequence_length": 49,
        "deep_supervision": False,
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
        "peak_cuda_allocated_gib": peak_vram,
        "training_seconds": training_seconds,
        "training_hours": training_seconds / 3600.0,
        "forward_throughput_img_s": throughput,
        "checkpoint_policy": "best_model.pth only; no last_model.pth",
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
    print(f"U-MAMBA_BOT 2D PURE PYTORCH — FIGURES — SEED {seed}", flush=True)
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
        f"U-Mamba_Bot 2D Training and Validation Loss — Seed {seed}",
        "loss_curve.png",
    )

    curve(
        {"Train": history["train_dice"], "Validation": history["val_dice"]},
        "Dice",
        f"U-Mamba_Bot 2D Training and Validation Dice — Seed {seed}",
        "dice_curve.png",
    )

    curve(
        {"Train": history["train_iou"], "Validation": history["val_iou"]},
        "IoU",
        f"U-Mamba_Bot 2D Training and Validation IoU — Seed {seed}",
        "iou_curve.png",
    )

    curve(
        {
            "Validation Precision": history["val_precision"],
            "Validation Recall": history["val_recall"],
        },
        "Score",
        f"U-Mamba_Bot 2D Validation Precision / Recall — Seed {seed}",
        "precision_recall_curve.png",
    )

    curve(
        {"Learning Rate": history["learning_rate"]},
        "Learning Rate",
        f"U-Mamba_Bot 2D Polynomial LR Schedule — Seed {seed}",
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

    fig.suptitle(f"U-Mamba_Bot 2D — BRISC Segmentation — Seed {seed}")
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
        f"U-Mamba_Bot 2D Validation — Seed {seed}",
    )
    bmw(
        METRICS_DIR / "final_validation_per_image.csv",
        PRED_DIR / "validation",
        "validation_best_median_worst.png",
        f"U-Mamba_Bot 2D Validation Cases — Seed {seed}",
    )
    qualitative(
        METRICS_DIR / "test_per_image_metrics.csv",
        PRED_DIR / "test",
        "test_qualitative_examples.png",
        f"U-Mamba_Bot 2D Official Test — Seed {seed}",
    )
    bmw(
        METRICS_DIR / "test_per_image_metrics.csv",
        PRED_DIR / "test",
        "test_best_median_worst.png",
        f"U-Mamba_Bot 2D Official Test Cases — Seed {seed}",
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
    print(f"U-MAMBA_BOT 2D — SAFE MULTI-SEED PIPELINE — SEED {seed}")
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
