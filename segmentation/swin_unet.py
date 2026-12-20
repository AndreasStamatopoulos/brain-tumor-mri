# -*- coding: utf-8 -*-
r"""BRISC segmentation training and evaluation. Use run.py from the repository root."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
import os

SEED = int(os.environ.get("BRISC_SEED", "42"))
IMAGE_SIZE = 224
BATCH_SIZE = 24
THRESHOLD = 0.5
MODEL_NAME = "SWIN_UNET"

MODEL_ROOT = Path("runs/segmentation/Models/SWIN_UNET").resolve()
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

SWIN_TINY_URL = (
    "https://github.com/SwinTransformer/storage/releases/download/"
    "v1.0.0/swin_tiny_patch4_window7_224.pth"
)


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

    # ---------------- Common protocol ----------------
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

    # Official lite Swin-Unet config.
    PATCH_SIZE = 4
    EMBED_DIM = 96
    DEPTHS = (2, 2, 2, 2)
    NUM_HEADS = (3, 6, 12, 24)
    WINDOW_SIZE = 7
    MLP_RATIO = 4.0
    DROP_RATE = 0.0
    ATTN_DROP_RATE = 0.0
    DROP_PATH_RATE = 0.2

    for d in (
        CODE_DIR, CONFIG_DIR, CHECKPOINT_DIR, METRICS_DIR,
        FIGURES_DIR, PREDICTIONS_DIR, LOGS_DIR
    ):
        d.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # ---------------- File helpers ----------------

    def read_csv_rows(path):
        with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def write_csv_rows(path, rows, fieldnames=None):
        rows = list(rows)
        if fieldnames is None:
            if not rows:
                return
            fieldnames = list(rows[0].keys())
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            if rows:
                writer.writerows(rows)

    def save_json(path, values):
        clean = {}
        for key, value in values.items():
            if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                value = None
            clean[key] = value
        Path(path).write_text(json.dumps(clean, indent=4), encoding="utf-8")

    def sha256_file(path, chunk_size=1024 * 1024):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    try:
        source_path = Path(__file__).resolve()
        shutil.copy2(source_path, CODE_DIR / f"swin_unet_seed{SEED}.py")
        shutil.copy2(source_path, CONFIG_DIR / "source_snapshot.py")
        (CONFIG_DIR / "source_sha256.txt").write_text(
            sha256_file(source_path), encoding="utf-8"
        )
    except Exception as exc:
        print(f"[WARNING] Source snapshot failed: {exc}", flush=True)

    # =========================================================
    # SWIN-UNET
    # =========================================================

    def to_2tuple(x):
        return x if isinstance(x, tuple) else (x, x)

    def drop_path(x, drop_prob=0.0, training=False):
        if drop_prob == 0.0 or not training:
            return x
        keep_prob = 1.0 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor

    class DropPath(nn.Module):
        def __init__(self, drop_prob=0.0):
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x):
            return drop_path(x, self.drop_prob, self.training)

    class Mlp(nn.Module):
        def __init__(self, dim, hidden_dim=None, out_dim=None, drop=0.0):
            super().__init__()
            hidden_dim = hidden_dim or dim
            out_dim = out_dim or dim
            self.fc1 = nn.Linear(dim, hidden_dim)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hidden_dim, out_dim)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop(x)
            x = self.fc2(x)
            return self.drop(x)

    def window_partition(x, window_size):
        b, h, w, c = x.shape
        x = x.view(
            b, h // window_size, window_size,
            w // window_size, window_size, c
        )
        return (
            x.permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .view(-1, window_size, window_size, c)
        )

    def window_reverse(windows, window_size, height, width):
        b = int(
            windows.shape[0]
            / (height * width / window_size / window_size)
        )
        x = windows.view(
            b,
            height // window_size,
            width // window_size,
            window_size,
            window_size,
            -1,
        )
        return (
            x.permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .view(b, height, width, -1)
        )

    class WindowAttention(nn.Module):
        def __init__(
            self, dim, window_size, num_heads,
            qkv_bias=True, qk_scale=None,
            attn_drop=0.0, proj_drop=0.0
        ):
            super().__init__()
            self.dim = dim
            self.window_size = window_size
            self.num_heads = num_heads

            head_dim = dim // num_heads
            self.scale = qk_scale or head_dim ** -0.5

            table_size = (
                (2 * window_size[0] - 1)
                * (2 * window_size[1] - 1)
            )
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros(table_size, num_heads)
            )

            coords_h = torch.arange(window_size[0])
            coords_w = torch.arange(window_size[1])
            coords = torch.stack(
                torch.meshgrid(coords_h, coords_w, indexing="ij")
            )
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = (
                coords_flatten[:, :, None]
                - coords_flatten[:, None, :]
            )
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += window_size[0] - 1
            relative_coords[:, :, 1] += window_size[1] - 1
            relative_coords[:, :, 0] *= 2 * window_size[1] - 1
            relative_position_index = relative_coords.sum(-1)

            self.register_buffer(
                "relative_position_index",
                relative_position_index,
                persistent=True,
            )

            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.attn_drop = nn.Dropout(attn_drop)
            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)
            self.softmax = nn.Softmax(dim=-1)

            nn.init.trunc_normal_(
                self.relative_position_bias_table,
                std=0.02,
            )

        def forward(self, x, mask=None):
            b_windows, n_tokens, channels = x.shape

            qkv = (
                self.qkv(x)
                .reshape(
                    b_windows, n_tokens, 3,
                    self.num_heads,
                    channels // self.num_heads
                )
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]
            q = q * self.scale
            attention = q @ k.transpose(-2, -1)

            bias = (
                self.relative_position_bias_table[
                    self.relative_position_index.view(-1)
                ]
                .view(
                    self.window_size[0] * self.window_size[1],
                    self.window_size[0] * self.window_size[1],
                    -1,
                )
                .permute(2, 0, 1)
                .contiguous()
            )
            attention = attention + bias.unsqueeze(0)

            if mask is not None:
                n_windows = mask.shape[0]
                attention = (
                    attention.view(
                        b_windows // n_windows,
                        n_windows,
                        self.num_heads,
                        n_tokens,
                        n_tokens,
                    )
                    + mask.unsqueeze(1).unsqueeze(0)
                )
                attention = attention.view(
                    -1, self.num_heads, n_tokens, n_tokens
                )

            attention = self.attn_drop(self.softmax(attention))
            x = (
                (attention @ v)
                .transpose(1, 2)
                .reshape(b_windows, n_tokens, channels)
            )
            return self.proj_drop(self.proj(x))

    class SwinTransformerBlock(nn.Module):
        def __init__(
            self, dim, input_resolution, num_heads,
            window_size=7, shift_size=0,
            mlp_ratio=4.0, drop=0.0,
            attn_drop=0.0, drop_path_rate=0.0
        ):
            super().__init__()
            self.dim = dim
            self.input_resolution = input_resolution
            self.window_size = window_size
            self.shift_size = shift_size

            if min(input_resolution) <= self.window_size:
                self.shift_size = 0
                self.window_size = min(input_resolution)

            self.norm1 = nn.LayerNorm(dim)
            self.attn = WindowAttention(
                dim=dim,
                window_size=to_2tuple(self.window_size),
                num_heads=num_heads,
                attn_drop=attn_drop,
                proj_drop=drop,
            )
            self.drop_path = (
                DropPath(drop_path_rate)
                if drop_path_rate > 0.0
                else nn.Identity()
            )
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = Mlp(
                dim,
                hidden_dim=int(dim * mlp_ratio),
                drop=drop,
            )

            if self.shift_size > 0:
                h, w = input_resolution
                image_mask = torch.zeros((1, h, w, 1))

                h_slices = (
                    slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None),
                )
                w_slices = h_slices

                counter = 0
                for hs in h_slices:
                    for ws in w_slices:
                        image_mask[:, hs, ws, :] = counter
                        counter += 1

                mask_windows = window_partition(
                    image_mask,
                    self.window_size,
                )
                mask_windows = mask_windows.view(
                    -1,
                    self.window_size * self.window_size,
                )
                attention_mask = (
                    mask_windows.unsqueeze(1)
                    - mask_windows.unsqueeze(2)
                )
                attention_mask = (
                    attention_mask
                    .masked_fill(attention_mask != 0, -100.0)
                    .masked_fill(attention_mask == 0, 0.0)
                )
            else:
                attention_mask = None

            self.register_buffer(
                "attn_mask",
                attention_mask,
                persistent=False,
            )

        def forward(self, x):
            h, w = self.input_resolution
            b, length, channels = x.shape

            if length != h * w:
                raise RuntimeError("Swin block token count mismatch.")

            shortcut = x
            x = self.norm1(x).view(b, h, w, channels)

            if self.shift_size > 0:
                shifted = torch.roll(
                    x,
                    shifts=(-self.shift_size, -self.shift_size),
                    dims=(1, 2),
                )
            else:
                shifted = x

            x_windows = window_partition(
                shifted,
                self.window_size,
            ).view(
                -1,
                self.window_size * self.window_size,
                channels,
            )

            attention_windows = self.attn(
                x_windows,
                mask=self.attn_mask,
            ).view(
                -1,
                self.window_size,
                self.window_size,
                channels,
            )

            shifted = window_reverse(
                attention_windows,
                self.window_size,
                h,
                w,
            )

            if self.shift_size > 0:
                x = torch.roll(
                    shifted,
                    shifts=(self.shift_size, self.shift_size),
                    dims=(1, 2),
                )
            else:
                x = shifted

            x = x.view(b, h * w, channels)
            x = shortcut + self.drop_path(x)
            x = x + self.drop_path(
                self.mlp(self.norm2(x))
            )
            return x

    class PatchMerging(nn.Module):
        def __init__(self, input_resolution, dim):
            super().__init__()
            self.input_resolution = input_resolution
            self.dim = dim
            self.reduction = nn.Linear(
                4 * dim,
                2 * dim,
                bias=False,
            )
            self.norm = nn.LayerNorm(4 * dim)

        def forward(self, x):
            h, w = self.input_resolution
            b, length, channels = x.shape

            if length != h * w:
                raise RuntimeError("PatchMerging token mismatch.")

            x = x.view(b, h, w, channels)
            x0 = x[:, 0::2, 0::2, :]
            x1 = x[:, 1::2, 0::2, :]
            x2 = x[:, 0::2, 1::2, :]
            x3 = x[:, 1::2, 1::2, :]

            x = torch.cat(
                [x0, x1, x2, x3],
                dim=-1,
            ).view(
                b,
                -1,
                4 * channels,
            )

            return self.reduction(
                self.norm(x)
            )

    class PatchExpand(nn.Module):
        def __init__(self, input_resolution, dim):
            super().__init__()
            self.input_resolution = input_resolution
            self.expand = nn.Linear(
                dim,
                2 * dim,
                bias=False,
            )
            self.norm = nn.LayerNorm(
                dim // 2
            )

        def forward(self, x):
            h, w = self.input_resolution
            x = self.expand(x)
            b, length, channels = x.shape

            if length != h * w:
                raise RuntimeError("PatchExpand token mismatch.")

            out_channels = channels // 4

            x = (
                x.view(
                    b, h, w,
                    2, 2,
                    out_channels,
                )
                .permute(0, 1, 3, 2, 4, 5)
                .contiguous()
                .view(
                    b,
                    h * 2,
                    w * 2,
                    out_channels,
                )
                .view(
                    b,
                    -1,
                    out_channels,
                )
            )

            return self.norm(x)

    class FinalPatchExpandX4(nn.Module):
        def __init__(self, input_resolution, dim):
            super().__init__()
            self.input_resolution = input_resolution
            self.expand = nn.Linear(
                dim,
                16 * dim,
                bias=False,
            )
            self.norm = nn.LayerNorm(dim)

        def forward(self, x):
            h, w = self.input_resolution
            x = self.expand(x)
            b, length, channels = x.shape

            if length != h * w:
                raise RuntimeError("Final upsample token mismatch.")

            out_channels = channels // 16

            x = (
                x.view(
                    b, h, w,
                    4, 4,
                    out_channels,
                )
                .permute(0, 1, 3, 2, 4, 5)
                .contiguous()
                .view(
                    b,
                    h * 4,
                    w * 4,
                    out_channels,
                )
                .view(
                    b,
                    -1,
                    out_channels,
                )
            )

            return self.norm(x)

    class BasicLayer(nn.Module):
        def __init__(
            self, dim, input_resolution, depth, num_heads,
            window_size, drop_path_rates, downsample
        ):
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    SwinTransformerBlock(
                        dim=dim,
                        input_resolution=input_resolution,
                        num_heads=num_heads,
                        window_size=window_size,
                        shift_size=(
                            0 if index % 2 == 0
                            else window_size // 2
                        ),
                        mlp_ratio=MLP_RATIO,
                        drop=DROP_RATE,
                        attn_drop=ATTN_DROP_RATE,
                        drop_path_rate=drop_path_rates[index],
                    )
                    for index in range(depth)
                ]
            )
            self.downsample = (
                PatchMerging(
                    input_resolution,
                    dim,
                )
                if downsample
                else None
            )

        def forward(self, x):
            for block in self.blocks:
                x = block(x)

            if self.downsample is not None:
                x = self.downsample(x)

            return x

    class BasicLayerUp(nn.Module):
        def __init__(
            self, dim, input_resolution, depth, num_heads,
            window_size, drop_path_rates, upsample
        ):
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    SwinTransformerBlock(
                        dim=dim,
                        input_resolution=input_resolution,
                        num_heads=num_heads,
                        window_size=window_size,
                        shift_size=(
                            0 if index % 2 == 0
                            else window_size // 2
                        ),
                        mlp_ratio=MLP_RATIO,
                        drop=DROP_RATE,
                        attn_drop=ATTN_DROP_RATE,
                        drop_path_rate=drop_path_rates[index],
                    )
                    for index in range(depth)
                ]
            )
            self.upsample = (
                PatchExpand(
                    input_resolution,
                    dim,
                )
                if upsample
                else None
            )

        def forward(self, x):
            for block in self.blocks:
                x = block(x)

            if self.upsample is not None:
                x = self.upsample(x)

            return x

    class PatchEmbed(nn.Module):
        def __init__(
            self,
            img_size=224,
            patch_size=4,
            in_channels=3,
            embed_dim=96,
        ):
            super().__init__()
            self.img_size = to_2tuple(img_size)
            self.patch_size = to_2tuple(patch_size)
            self.patches_resolution = (
                self.img_size[0] // self.patch_size[0],
                self.img_size[1] // self.patch_size[1],
            )

            self.proj = nn.Conv2d(
                in_channels,
                embed_dim,
                kernel_size=self.patch_size,
                stride=self.patch_size,
            )
            self.norm = nn.LayerNorm(
                embed_dim
            )

        def forward(self, x):
            _, _, h, w = x.shape

            if (
                h != self.img_size[0]
                or w != self.img_size[1]
            ):
                raise RuntimeError(
                    f"Expected {self.img_size}, got {(h, w)}."
                )

            x = (
                self.proj(x)
                .flatten(2)
                .transpose(1, 2)
            )
            return self.norm(x)

    class SwinUNet(nn.Module):
        def __init__(self):
            super().__init__()

            self.patch_embed = PatchEmbed(
                img_size=IMAGE_SIZE,
                patch_size=PATCH_SIZE,
                in_channels=3,
                embed_dim=EMBED_DIM,
            )
            self.patches_resolution = (
                self.patch_embed.patches_resolution
            )
            self.pos_drop = nn.Dropout(
                DROP_RATE
            )

            dpr = [
                value.item()
                for value in torch.linspace(
                    0,
                    DROP_PATH_RATE,
                    sum(DEPTHS),
                )
            ]

            self.layers = nn.ModuleList()

            for stage in range(4):
                resolution = (
                    self.patches_resolution[0] // (2 ** stage),
                    self.patches_resolution[1] // (2 ** stage),
                )
                self.layers.append(
                    BasicLayer(
                        dim=EMBED_DIM * (2 ** stage),
                        input_resolution=resolution,
                        depth=DEPTHS[stage],
                        num_heads=NUM_HEADS[stage],
                        window_size=WINDOW_SIZE,
                        drop_path_rates=dpr[
                            sum(DEPTHS[:stage]):
                            sum(DEPTHS[:stage + 1])
                        ],
                        downsample=(stage < 3),
                    )
                )

            self.layers_up = nn.ModuleList()
            self.concat_back_dim = nn.ModuleList()

            for up_index in range(4):
                encoder_index = 3 - up_index
                dim = EMBED_DIM * (2 ** encoder_index)
                resolution = (
                    self.patches_resolution[0] // (2 ** encoder_index),
                    self.patches_resolution[1] // (2 ** encoder_index),
                )

                self.concat_back_dim.append(
                    nn.Linear(
                        2 * dim,
                        dim,
                    )
                    if up_index > 0
                    else nn.Identity()
                )

                if up_index == 0:
                    layer_up = PatchExpand(
                        resolution,
                        dim,
                    )
                else:
                    layer_up = BasicLayerUp(
                        dim=dim,
                        input_resolution=resolution,
                        depth=DEPTHS[encoder_index],
                        num_heads=NUM_HEADS[encoder_index],
                        window_size=WINDOW_SIZE,
                        drop_path_rates=dpr[
                            sum(DEPTHS[:encoder_index]):
                            sum(DEPTHS[:encoder_index + 1])
                        ],
                        upsample=(up_index < 3),
                    )

                self.layers_up.append(
                    layer_up
                )

            self.norm = nn.LayerNorm(
                EMBED_DIM * 8
            )
            self.norm_up = nn.LayerNorm(
                EMBED_DIM
            )
            self.up = FinalPatchExpandX4(
                self.patches_resolution,
                EMBED_DIM,
            )
            self.output = nn.Conv2d(
                EMBED_DIM,
                1,
                kernel_size=1,
                bias=False,
            )

            self.apply(
                self._init_weights
            )

        @staticmethod
        def _init_weights(module):
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(
                    module.weight,
                    std=0.02,
                )
                if module.bias is not None:
                    nn.init.constant_(
                        module.bias,
                        0,
                    )
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(
                    module.bias,
                    0,
                )
                nn.init.constant_(
                    module.weight,
                    1.0,
                )

        def forward(self, x):
            x = self.pos_drop(
                self.patch_embed(x)
            )

            skips = []

            for layer in self.layers:
                skips.append(x)
                x = layer(x)

            x = self.norm(x)

            for up_index, layer_up in enumerate(
                self.layers_up
            ):
                if up_index == 0:
                    x = layer_up(x)
                else:
                    x = torch.cat(
                        [
                            x,
                            skips[3 - up_index],
                        ],
                        dim=-1,
                    )
                    x = self.concat_back_dim[
                        up_index
                    ](x)
                    x = layer_up(x)

            x = self.norm_up(x)
            x = self.up(x)

            b, _, channels = x.shape
            x = x.view(
                b,
                IMAGE_SIZE,
                IMAGE_SIZE,
                channels,
            )
            x = x.permute(
                0,
                3,
                1,
                2,
            ).contiguous()

            return self.output(x)

    # ---------------- Pretraining ----------------

    def load_pretrained(model):
        print(
            "Loading official Swin-T ImageNet-1K checkpoint...",
            flush=True,
        )

        checkpoint = torch.hub.load_state_dict_from_url(
            SWIN_TINY_URL,
            map_location="cpu",
            progress=True,
            check_hash=False,
        )

        source = (
            checkpoint["model"]
            if isinstance(checkpoint, dict)
            and "model" in checkpoint
            else checkpoint
        )

        target = model.state_dict()
        mapped = {}

        # Direct matching encoder / patch embedding / encoder norm tensors.
        for key, tensor in source.items():
            if (
                key in target
                and tuple(target[key].shape) == tuple(tensor.shape)
            ):
                mapped[key] = tensor

        # Mirror matching encoder transformer blocks into decoder.
        # encoder layer 2 -> decoder stage 1
        # encoder layer 1 -> decoder stage 2
        # encoder layer 0 -> decoder stage 3
        mirror = {
            2: 1,
            1: 2,
            0: 3,
        }

        for source_key, tensor in source.items():
            for encoder_stage, decoder_stage in mirror.items():
                prefix = f"layers.{encoder_stage}."

                if not source_key.startswith(prefix):
                    continue

                suffix = source_key[len(prefix):]

                if not suffix.startswith("blocks."):
                    continue

                candidate = (
                    f"layers_up.{decoder_stage}.{suffix}"
                )

                if (
                    candidate in target
                    and tuple(target[candidate].shape)
                    == tuple(tensor.shape)
                ):
                    mapped[candidate] = tensor

        model.load_state_dict(
            mapped,
            strict=False,
        )

        parameter_names = {
            name
            for name, _
            in model.named_parameters()
        }

        loaded_params = sum(
            tensor.numel()
            for key, tensor in mapped.items()
            if key in parameter_names
        )

        decoder_loaded_params = sum(
            tensor.numel()
            for key, tensor in mapped.items()
            if (
                key in parameter_names
                and key.startswith("layers_up.")
            )
        )

        direct_count = sum(
            1
            for key in mapped
            if not key.startswith("layers_up.")
        )
        decoder_count = sum(
            1
            for key in mapped
            if key.startswith("layers_up.")
        )

        print(
            f"Pretrained tensors loaded: {len(mapped):,}",
            flush=True,
        )
        print(
            f"  direct encoder tensors: {direct_count:,}",
            flush=True,
        )
        print(
            f"  mirrored decoder tensors: {decoder_count:,}",
            flush=True,
        )
        print(
            f"Pretrained parameters loaded: {loaded_params:,}",
            flush=True,
        )
        print(
            f"Decoder pretrained parameters: "
            f"{decoder_loaded_params:,}",
            flush=True,
        )

        if loaded_params < 20_000_000:
            raise RuntimeError(
                "Too few pretrained Swin parameters loaded."
            )

        if decoder_loaded_params < 3_000_000:
            raise RuntimeError(
                "Decoder pretraining mapping failed."
            )

        return (
            len(mapped),
            loaded_params,
            decoder_loaded_params,
        )

    # =========================================================
    # DATA
    # =========================================================

    VALID_SUFFIXES = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff",
    }

    def normalize_stem(stem):
        text = stem.lower()
        for suffix in (
            "_mask", "-mask", " mask",
            "_seg", "-seg",
            "_segmentation", "-segmentation",
        ):
            if text.endswith(suffix):
                text = text[:-len(suffix)]
        return text

    def list_images(directory):
        return sorted(
            p for p in Path(directory).rglob("*")
            if p.is_file()
            and p.suffix.lower() in VALID_SUFFIXES
        )

    def pair_images_masks(images_dir, masks_dir):
        images = list_images(images_dir)
        masks = list_images(masks_dir)

        mask_map = {}
        for mask_path in masks:
            mask_map.setdefault(
                normalize_stem(mask_path.stem),
                [],
            ).append(mask_path)

        rows = []
        for image_path in images:
            candidates = mask_map.get(
                normalize_stem(image_path.stem),
                [],
            )

            if len(candidates) != 1:
                raise RuntimeError(
                    f"Expected one mask for {image_path.name}; "
                    f"found {len(candidates)}."
                )

            rows.append(
                {
                    "id": image_path.stem,
                    "image_path": str(image_path),
                    "mask_path": str(candidates[0]),
                }
            )

        return rows

    if not COMMON_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Common split not found:\n{COMMON_SPLIT_PATH}"
        )

    split_rows = read_csv_rows(
        COMMON_SPLIT_PATH
    )

    train_rows = [
        row for row in split_rows
        if row["split"] == "train"
    ]
    val_rows = [
        row for row in split_rows
        if row["split"] == "val"
    ]

    if (
        len(train_rows) != 3147
        or len(val_rows) != 786
    ):
        raise RuntimeError(
            "Unexpected common split counts."
        )

    if (
        split_rows
        and "image_sha256" in split_rows[0]
    ):
        train_hashes = {
            row["image_sha256"]
            for row in train_rows
        }
        val_hashes = {
            row["image_sha256"]
            for row in val_rows
        }
        if train_hashes & val_hashes:
            raise RuntimeError(
                "Duplicate image hashes cross "
                "train/validation."
            )

    test_rows = pair_images_masks(
        TEST_IMAGES_DIR,
        TEST_MASKS_DIR,
    )

    class BRISCDataset(Dataset):
        def __init__(self, rows, training):
            self.rows = list(rows)
            self.training = bool(training)
            self.epoch = 0

        def __len__(self):
            return len(self.rows)

        def set_epoch(self, epoch):
            self.epoch = int(epoch)

        def sample_rng(self, sample_id):
            token = (
                f"{SEED}:"
                f"{self.epoch}:"
                f"{sample_id}"
            )
            digest = hashlib.sha256(
                token.encode("utf-8")
            ).hexdigest()
            return random.Random(
                int(digest[:16], 16)
            )

        def __getitem__(self, index):
            row = self.rows[index]

            image = Image.open(
                row["image_path"]
            ).convert("L")

            mask = Image.open(
                row["mask_path"]
            ).convert("L")

            image = TF.resize(
                image,
                [IMAGE_SIZE, IMAGE_SIZE],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            mask = TF.resize(
                mask,
                [IMAGE_SIZE, IMAGE_SIZE],
                interpolation=InterpolationMode.NEAREST,
            )

            if self.training:
                rng = self.sample_rng(
                    str(row["id"])
                )

                if rng.random() < HFLIP_P:
                    image = TF.hflip(image)
                    mask = TF.hflip(mask)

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

                image = TF.adjust_brightness(
                    image,
                    rng.uniform(
                        1.0 - BRIGHTNESS_DELTA,
                        1.0 + BRIGHTNESS_DELTA,
                    ),
                )
                image = TF.adjust_contrast(
                    image,
                    rng.uniform(
                        1.0 - CONTRAST_DELTA,
                        1.0 + CONTRAST_DELTA,
                    ),
                )

            image_tensor = (
                TF.to_tensor(image)
                .repeat(3, 1, 1)
            )
            image_tensor = TF.normalize(
                image_tensor,
                IMAGENET_MEAN,
                IMAGENET_STD,
            )

            mask_tensor = (
                TF.pil_to_tensor(mask)[0]
                >= 128
            ).float().unsqueeze(0)

            return {
                "image": image_tensor,
                "mask": mask_tensor,
                "id": str(row["id"]),
                "image_path": str(row["image_path"]),
                "mask_path": str(row["mask_path"]),
            }

    def make_loader(dataset, shuffle):
        generator = torch.Generator()
        generator.manual_seed(SEED)

        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=False,
            generator=generator,
        )

    train_dataset = BRISCDataset(
        train_rows,
        training=True,
    )
    val_dataset = BRISCDataset(
        val_rows,
        training=False,
    )
    test_dataset = BRISCDataset(
        test_rows,
        training=False,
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

    # =========================================================
    # LOSS + METRICS
    # =========================================================

    class BCEDiceLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.bce = nn.BCEWithLogitsLoss()

        def forward(self, logits, targets):
            bce = self.bce(
                logits,
                targets,
            )
            probs = torch.sigmoid(
                logits
            )
            dims = (1, 2, 3)

            intersection = (
                probs * targets
            ).sum(dim=dims)

            denominator = (
                probs.sum(dim=dims)
                + targets.sum(dim=dims)
            )

            soft_dice = (
                2.0 * intersection
                + DICE_SMOOTH
            ) / (
                denominator
                + DICE_SMOOTH
            )

            dice_loss = (
                1.0
                - soft_dice.mean()
            )

            total = (
                BCE_WEIGHT * bce
                + DICE_WEIGHT * dice_loss
            )

            return (
                total,
                bce.detach(),
                dice_loss.detach(),
            )

    def safe_div(numerator, denominator):
        return (
            0.0
            if denominator == 0
            else numerator / denominator
        )

    def overlap_metrics(prediction, target):
        prediction = prediction.bool()
        target = target.bool()

        tp = int(
            (prediction & target)
            .sum()
            .item()
        )
        fp = int(
            (prediction & (~target))
            .sum()
            .item()
        )
        fn = int(
            ((~prediction) & target)
            .sum()
            .item()
        )
        tn = int(
            ((~prediction) & (~target))
            .sum()
            .item()
        )

        both_empty = (
            tp + fp == 0
            and tp + fn == 0
        )

        if both_empty:
            dice = 1.0
            iou = 1.0
        else:
            dice = safe_div(
                2 * tp,
                2 * tp + fp + fn,
            )
            iou = safe_div(
                tp,
                tp + fp + fn,
            )

        return {
            "dice": dice,
            "iou": iou,
            "precision": safe_div(
                tp,
                tp + fp,
            ),
            "recall": safe_div(
                tp,
                tp + fn,
            ),
            "pixel_accuracy": safe_div(
                tp + tn,
                tp + fp + fn + tn,
            ),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    def mean_metric(rows, key):
        if not rows:
            return float("nan")

        return sum(
            float(row[key])
            for row in rows
        ) / len(rows)

    def summarize_overlap(rows):
        return {
            key: mean_metric(rows, key)
            for key in (
                "dice",
                "iou",
                "precision",
                "recall",
                "pixel_accuracy",
            )
        }

    # ---------------- HD95, final only ----------------

    def boundary_coordinates(mask_bool):
        x = mask_bool.float()[
            None,
            None,
            :,
            :,
        ]

        neighborhood_mean = F.avg_pool2d(
            x,
            kernel_size=3,
            stride=1,
            padding=1,
        )[0, 0]

        interior = (
            mask_bool
            & (neighborhood_mean == 1.0)
        )
        boundary = (
            mask_bool
            & (~interior)
        )

        return torch.nonzero(
            boundary,
            as_tuple=False,
        ).float()

    def directed_min_distances(
        a,
        b,
        chunk_size=256,
    ):
        pieces = []

        for start in range(
            0,
            a.shape[0],
            chunk_size,
        ):
            chunk = a[
                start:
                start + chunk_size
            ]
            distances = torch.cdist(
                chunk,
                b,
                p=2.0,
            )
            pieces.append(
                distances.min(
                    dim=1
                ).values
            )

        return torch.cat(pieces)

    def hd95_torch(prediction, target):
        prediction = prediction.bool()
        target = target.bool()

        pred_any = bool(
            prediction.any().item()
        )
        target_any = bool(
            target.any().item()
        )

        if not pred_any and not target_any:
            return 0.0

        if pred_any != target_any:
            return float("nan")

        bp = boundary_coordinates(
            prediction
        )
        bg = boundary_coordinates(
            target
        )

        if (
            bp.shape[0] == 0
            or bg.shape[0] == 0
        ):
            return float("nan")

        distances = torch.cat(
            [
                directed_min_distances(
                    bp,
                    bg,
                ),
                directed_min_distances(
                    bg,
                    bp,
                ),
            ]
        )

        return float(
            torch.quantile(
                distances,
                0.95,
            ).item()
        )

    # =========================================================
    # TRAIN / EVALUATE
    # =========================================================

    def polynomial_lr(epoch_zero_based):
        progress = (
            epoch_zero_based
            / MAX_EPOCHS
        )
        progress = min(
            max(progress, 0.0),
            1.0,
        )
        return (
            INITIAL_LR
            * (1.0 - progress)
            ** POLY_POWER
        )

    def set_lr(optimizer, learning_rate):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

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
        rows = []

        for batch in loader:
            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )
            masks = batch[
                "mask"
            ].to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                images
            )
            loss, bce, dice_loss = criterion(
                logits,
                masks,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}."
                )

            loss.backward()

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    GRAD_CLIP,
                )
            )

            if not torch.isfinite(
                torch.as_tensor(grad_norm)
            ):
                raise RuntimeError(
                    "Non-finite gradient norm."
                )

            optimizer.step()

            batch_size = images.shape[0]
            total_loss += (
                float(loss.detach())
                * batch_size
            )
            total_bce += (
                float(bce)
                * batch_size
            )
            total_dice_loss += (
                float(dice_loss)
                * batch_size
            )
            sample_count += batch_size

            with torch.no_grad():
                predictions = (
                    torch.sigmoid(logits)
                    >= THRESHOLD
                )
                targets = (
                    masks >= 0.5
                )

                for index in range(batch_size):
                    rows.append(
                        overlap_metrics(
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

        summary = summarize_overlap(
            rows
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
            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )
            masks = batch[
                "mask"
            ].to(
                device,
                non_blocking=True,
            )

            logits = model(
                images
            )

            loss, bce, dice_loss = criterion(
                logits,
                masks,
            )

            predictions = (
                torch.sigmoid(logits)
                >= THRESHOLD
            )
            targets = (
                masks >= 0.5
            )

            batch_size = images.shape[0]

            total_loss += (
                float(loss)
                * batch_size
            )
            total_bce += (
                float(bce)
                * batch_size
            )
            total_dice_loss += (
                float(dice_loss)
                * batch_size
            )
            sample_count += batch_size

            for index in range(batch_size):
                metrics = overlap_metrics(
                    predictions[
                        index,
                        0,
                    ],
                    targets[
                        index,
                        0,
                    ],
                )
                rows.append(
                    {
                        "id": batch["id"][index],
                        "image_path": (
                            batch[
                                "image_path"
                            ][index]
                        ),
                        "mask_path": (
                            batch[
                                "mask_path"
                            ][index]
                        ),
                        **metrics,
                    }
                )

        summary = summarize_overlap(
            rows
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

    def mean_metric_skip_nan(rows, key):
        values = []

        for row in rows:
            value = float(
                row[key]
            )
            if math.isnan(value):
                continue
            values.append(value)

        return (
            float("nan")
            if not values
            else sum(values) / len(values)
        )

    @torch.inference_mode()
    def evaluate_final(
        model,
        loader,
        device,
        split_name,
    ):
        model.eval()

        prediction_dir = (
            PREDICTIONS_DIR
            / split_name
        )
        prediction_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        rows = []
        start = time.perf_counter()

        for batch_index, batch in enumerate(
            loader,
            start=1,
        ):
            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )

            targets = (
                batch["mask"]
                >= 0.5
            )

            logits = model(
                images
            )
            predictions = (
                torch.sigmoid(logits)
                >= THRESHOLD
            ).cpu()

            for index in range(
                predictions.shape[0]
            ):
                prediction = (
                    predictions[
                        index,
                        0,
                    ]
                )
                target = (
                    targets[
                        index,
                        0,
                    ]
                    .cpu()
                )

                metrics = overlap_metrics(
                    prediction,
                    target,
                )
                metrics[
                    "hd95_pixels"
                ] = hd95_torch(
                    prediction,
                    target,
                )

                sample_id = batch[
                    "id"
                ][index]

                rows.append(
                    {
                        "id": sample_id,
                        "image_path": (
                            batch[
                                "image_path"
                            ][index]
                        ),
                        "mask_path": (
                            batch[
                                "mask_path"
                            ][index]
                        ),
                        **metrics,
                    }
                )

                TF.to_pil_image(
                    prediction.float()
                    .unsqueeze(0)
                ).save(
                    prediction_dir
                    / f"{sample_id}.png"
                )

            if (
                batch_index % 10 == 0
                or batch_index == len(loader)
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
            summary[key] = (
                mean_metric_skip_nan(
                    rows,
                    key,
                )
                if key == "hd95_pixels"
                else mean_metric(
                    rows,
                    key,
                )
            )

        summary[
            "evaluation_seconds"
        ] = seconds
        summary[
            "evaluation_images_per_second"
        ] = (
            len(loader.dataset)
            / seconds
        )

        return (
            summary,
            rows,
        )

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
            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )

            if batch_index < 2:
                _ = model(images)
                torch.cuda.synchronize()
                continue

            start_event = torch.cuda.Event(
                enable_timing=True
            )
            end_event = torch.cuda.Event(
                enable_timing=True
            )

            start_event.record()
            _ = model(images)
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

        return (
            float("nan")
            if total_ms <= 0.0
            else total_images
            / (total_ms / 1000.0)
        )

    # =========================================================
    # CHECKPOINT / CONFIG
    # =========================================================

    def save_checkpoint(
        path,
        model,
        optimizer,
        epoch,
        best_val_dice,
        history,
        pretrained_tensor_count,
        pretrained_parameter_count,
        decoder_pretrained_parameter_count,
    ):
        torch.save(
            {
                "model_name": MODEL_NAME,
                "seed": SEED,
                "epoch": epoch,
                "best_val_dice": (
                    best_val_dice
                ),
                "model_state_dict": (
                    model.state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "history": history,
                "pretrained_source": (
                    "Microsoft Swin-T ImageNet-1K"
                ),
                "pretrained_tensor_count": (
                    pretrained_tensor_count
                ),
                "pretrained_parameter_count": (
                    pretrained_parameter_count
                ),
                "decoder_pretrained_parameter_count": (
                    decoder_pretrained_parameter_count
                ),
            },
            path,
        )

    config = {
        "model": MODEL_NAME,
        "architecture": (
            "Swin-Unet official lite configuration"
        ),
        "seed": SEED,
        "input_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "patch_size": PATCH_SIZE,
        "embed_dim": EMBED_DIM,
        "depths": list(DEPTHS),
        "num_heads": list(NUM_HEADS),
        "window_size": WINDOW_SIZE,
        "drop_path_rate": DROP_PATH_RATE,
        "pretraining": (
            "Microsoft Swin-T ImageNet-1K; "
            "matching Transformer blocks "
            "mirrored into decoder"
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
        "train_pairs": len(train_rows),
        "validation_pairs": len(val_rows),
        "official_test_pairs": len(test_rows),
    }

    save_json(
        CONFIG_DIR
        / "config.json",
        config,
    )

    environment = [
        f"Python: {sys.version}",
        f"Platform: {platform.platform()}",
        f"PyTorch: {torch.__version__}",
        f"CUDA build: {torch.version.cuda}",
        f"CUDA available: {torch.cuda.is_available()}",
        "Matplotlib in train/eval process: no",
        "pandas in train/eval process: no",
        "SciPy in train/eval process: no",
    ]

    if torch.cuda.is_available():
        environment.extend(
            [
                (
                    "GPU: "
                    + torch.cuda.get_device_name(0)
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
        "\n".join(environment),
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

    # =========================================================
    # MODEL + TRAINING
    # =========================================================

    print("=" * 78, flush=True)
    print(
        f"BRISC SEGMENTATION — SWIN-UNET — SEED {SEED}",
        flush=True,
    )
    print("=" * 78, flush=True)
    print("Mode:             benchmark", flush=True)
    print(f"Input:            {IMAGE_SIZE}x{IMAGE_SIZE}", flush=True)
    print(f"Batch:            {BATCH_SIZE}", flush=True)
    print(f"Seed:             {SEED}", flush=True)
    print("Config:           official Swin-Unet lite", flush=True)
    print("Patch / embed:    4 / 96", flush=True)
    print("Depths:           [2, 2, 2, 2]", flush=True)
    print("Heads:            [3, 6, 12, 24]", flush=True)
    print("Window size:      7", flush=True)
    print(
        "Pretraining:      Swin-T ImageNet-1K + mirrored decoder blocks",
        flush=True,
    )
    print("Optimizer:        SGD + Nesterov", flush=True)
    print(f"Initial LR:       {INITIAL_LR}", flush=True)
    print(f"Weight decay:     {WEIGHT_DECAY}", flush=True)
    print(f"Poly power:       {POLY_POWER}", flush=True)
    print(
        "Loss:             0.5 BCEWithLogits + 0.5 Soft Dice",
        flush=True,
    )
    print(
        "HD95:             final validation/test only",
        flush=True,
    )
    print(
        "Figures:          isolated second process",
        flush=True,
    )
    print("", flush=True)
    print(f"Training pairs:   {len(train_rows)}", flush=True)
    print(f"Validation pairs: {len(val_rows)}", flush=True)
    print(f"Official test:    {len(test_rows)}", flush=True)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required."
        )

    device = torch.device("cuda")
    print(
        f"GPU:              {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    model = SwinUNet().to(
        device
    )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )
    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"Total parameters:     {total_parameters:,}",
        flush=True,
    )
    print(
        f"Trainable parameters: {trainable_parameters:,}",
        flush=True,
    )

    # Exact count for this binary-output implementation is 27,168,132.
    if not (
        27_000_000
        <= total_parameters
        <= 27_300_000
    ):
        raise RuntimeError(
            "Unexpected Swin-Unet parameter count: "
            f"{total_parameters:,}"
        )

    (
        pretrained_tensor_count,
        pretrained_parameter_count,
        decoder_pretrained_parameter_count,
    ) = load_pretrained(
        model
    )

    model = model.to(
        device
    )

    criterion = BCEDiceLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=INITIAL_LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        nesterov=True,
    )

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

    best_val_dice = -float(
        "inf"
    )
    best_epoch = 0
    non_improving_epochs = 0

    torch.cuda.reset_peak_memory_stats(
        device
    )

    training_start = time.perf_counter()

    print("", flush=True)
    print("=" * 78, flush=True)
    print("TRAINING", flush=True)
    print("=" * 78, flush=True)

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):
        epoch_start = time.perf_counter()

        learning_rate = polynomial_lr(
            epoch - 1
        )
        set_lr(
            optimizer,
            learning_rate,
        )

        train_stats = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch,
        )

        val_stats, val_per_image = evaluate_overlap(
            model,
            val_loader,
            criterion,
            device,
        )

        epoch_seconds = (
            time.perf_counter()
            - epoch_start
        )

        history_row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "epoch_seconds": epoch_seconds,
            "train_loss": train_stats["loss"],
            "train_dice": train_stats["dice"],
            "train_iou": train_stats["iou"],
            "train_precision": train_stats["precision"],
            "train_recall": train_stats["recall"],
            "val_loss": val_stats["loss"],
            "val_dice": val_stats["dice"],
            "val_iou": val_stats["iou"],
            "val_precision": val_stats["precision"],
            "val_recall": val_stats["recall"],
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
            val_stats["dice"]
            > best_val_dice
        )

        if improved:
            best_val_dice = val_stats[
                "dice"
            ]
            best_epoch = epoch
            non_improving_epochs = 0

            save_checkpoint(
                CHECKPOINT_DIR
                / "best_model.pth",
                model,
                optimizer,
                epoch,
                best_val_dice,
                history,
                pretrained_tensor_count,
                pretrained_parameter_count,
                decoder_pretrained_parameter_count,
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

            marker = "  <-- BEST"

        else:
            non_improving_epochs += 1
            marker = ""

        save_checkpoint(
            CHECKPOINT_DIR
            / "last_model.pth",
            model,
            optimizer,
            epoch,
            best_val_dice,
            history,
            pretrained_tensor_count,
            pretrained_parameter_count,
            decoder_pretrained_parameter_count,
        )

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"LR {learning_rate:.6f} | "
            f"Train Loss {train_stats['loss']:.4f} | "
            f"Train Dice {train_stats['dice']:.4f} | "
            f"Val Loss {val_stats['loss']:.4f} | "
            f"Val Dice {val_stats['dice']:.4f} | "
            f"IoU {val_stats['iou']:.4f} | "
            f"P {val_stats['precision']:.4f} | "
            f"R {val_stats['recall']:.4f} | "
            f"{epoch_seconds:.1f}s"
            f"{marker}",
            flush=True,
        )

        if (
            epoch >= MIN_EPOCH_BEFORE_STOP
            and non_improving_epochs
            >= PATIENCE
        ):
            print(
                f"Early stopping at epoch {epoch}. "
                f"Best epoch={best_epoch}, "
                f"Dice={best_val_dice:.6f}",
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
        / 1024**3
    )

    # ---------------- Restore best ----------------

    print("", flush=True)
    print(
        "Restoring best checkpoint...",
        flush=True,
    )

    best_checkpoint = torch.load(
        CHECKPOINT_DIR
        / "best_model.pth",
        map_location=device,
        weights_only=False,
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

    # ---------------- Final validation ----------------

    print("", flush=True)
    print("=" * 78, flush=True)
    print("FINAL VALIDATION", flush=True)
    print("=" * 78, flush=True)

    final_val_stats, final_val_rows = evaluate_final(
        model,
        val_loader,
        device,
        "validation",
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
        f"Validation Dice:      {final_val_stats['dice']:.6f}",
        flush=True,
    )
    print(
        f"Validation IoU:       {final_val_stats['iou']:.6f}",
        flush=True,
    )
    print(
        f"Validation Precision: {final_val_stats['precision']:.6f}",
        flush=True,
    )
    print(
        f"Validation Recall:    {final_val_stats['recall']:.6f}",
        flush=True,
    )
    print(
        f"Validation HD95(px):  {final_val_stats['hd95_pixels']:.6f}",
        flush=True,
    )

    # ---------------- Official test ----------------

    print("", flush=True)
    print("=" * 78, flush=True)
    print("OFFICIAL TEST", flush=True)
    print("=" * 78, flush=True)

    test_stats, test_metric_rows = evaluate_final(
        model,
        test_loader,
        device,
        "test",
    )

    write_csv_rows(
        METRICS_DIR
        / "test_per_image_metrics.csv",
        test_metric_rows,
    )

    save_json(
        METRICS_DIR
        / "test_metrics.json",
        test_stats,
    )

    print(
        f"Test Dice:      {test_stats['dice']:.6f}",
        flush=True,
    )
    print(
        f"Test IoU:       {test_stats['iou']:.6f}",
        flush=True,
    )
    print(
        f"Test Precision: {test_stats['precision']:.6f}",
        flush=True,
    )
    print(
        f"Test Recall:    {test_stats['recall']:.6f}",
        flush=True,
    )
    print(
        f"Test HD95(px):  {test_stats['hd95_pixels']:.6f}",
        flush=True,
    )

    forward_throughput = measure_forward_throughput(
        model,
        test_loader,
        device,
    )

    print(
        f"GPU-only forward throughput: "
        f"{forward_throughput:.2f} img/s",
        flush=True,
    )

    final_summary = {
        "model": MODEL_NAME,
        "seed": SEED,
        "architecture": (
            "Swin-Unet official lite configuration"
        ),
        "input_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "patch_size": PATCH_SIZE,
        "embed_dim": EMBED_DIM,
        "depths": list(DEPTHS),
        "num_heads": list(NUM_HEADS),
        "window_size": WINDOW_SIZE,
        "parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "pretraining": (
            "Official Microsoft Swin-T ImageNet-1K; "
            "matching transformer blocks mirrored into decoder"
        ),
        "pretrained_tensor_count": pretrained_tensor_count,
        "pretrained_parameter_count": pretrained_parameter_count,
        "decoder_pretrained_parameter_count": (
            decoder_pretrained_parameter_count
        ),
        "optimizer": "SGD + Nesterov",
        "initial_lr": INITIAL_LR,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "Polynomial",
        "poly_power": POLY_POWER,
        "loss": (
            "0.5 BCEWithLogits + 0.5 Soft Dice"
        ),
        "best_epoch": best_checkpoint["epoch"],
        "best_val_dice": best_checkpoint["best_val_dice"],
        "validation_dice": final_val_stats["dice"],
        "validation_iou": final_val_stats["iou"],
        "validation_precision": final_val_stats["precision"],
        "validation_recall": final_val_stats["recall"],
        "validation_hd95_pixels": final_val_stats["hd95_pixels"],
        "test_dice": test_stats["dice"],
        "test_iou": test_stats["iou"],
        "test_precision": test_stats["precision"],
        "test_recall": test_stats["recall"],
        "test_hd95_pixels": test_stats["hd95_pixels"],
        "gpu_only_forward_images_per_second": (
            forward_throughput
        ),
        "peak_cuda_allocated_gib": peak_vram_gib,
        "training_time_seconds": training_seconds,
        "training_time_hours": training_seconds / 3600.0,
        "hd95_empty_case_rule": (
            "both empty -> 0; one empty -> NaN; "
            "mean ignores NaN"
        ),
    }

    save_json(
        METRICS_DIR
        / "final_summary.json",
        final_summary,
    )

    print("", flush=True)
    print("=" * 78, flush=True)
    print(
        "TRAINING + EVALUATION COMPLETE",
        flush=True,
    )
    print("=" * 78, flush=True)
    print(
        f"Best epoch:          {best_checkpoint['epoch']}",
        flush=True,
    )
    print(
        f"Best Val Dice:       "
        f"{best_checkpoint['best_val_dice']:.6f}",
        flush=True,
    )
    print(
        f"Test Dice:           {test_stats['dice']:.6f}",
        flush=True,
    )
    print(
        f"Peak CUDA allocated: {peak_vram_gib:.2f} GiB",
        flush=True,
    )
    print(
        f"Training time:       "
        f"{training_seconds / 3600.0:.2f} h",
        flush=True,
    )
    print(
        f"Outputs:\n{RUN_DIR}",
        flush=True,
    )


def figures_stage():
    import numpy as np
    import pandas as pd
    from PIL import Image

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78, flush=True)
    print("SWIN-UNET — FIGURES", flush=True)
    print("=" * 78, flush=True)
    print("NO PyTorch | NO SciPy", flush=True)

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
            figsize=(8, 5)
        )

        for label, values in series.items():
            plt.plot(
                epochs,
                values,
                label=label,
            )

        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(alpha=0.25)

        if len(series) > 1:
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
            "Train": history["train_loss"],
            "Validation": history["val_loss"],
        },
        "Loss",
        "Swin-Unet Training and Validation Loss",
        "loss_curve.png",
    )

    save_curve(
        {
            "Train": history["train_dice"],
            "Validation": history["val_dice"],
        },
        "Dice",
        "Swin-Unet Training and Validation Dice",
        "dice_curve.png",
    )

    save_curve(
        {
            "Train": history["train_iou"],
            "Validation": history["val_iou"],
        },
        "IoU",
        "Swin-Unet Training and Validation IoU",
        "iou_curve.png",
    )

    save_curve(
        {
            "Validation Precision": history["val_precision"],
            "Validation Recall": history["val_recall"],
        },
        "Score",
        "Swin-Unet Validation Precision / Recall",
        "precision_recall_curve.png",
    )

    save_curve(
        {
            "Learning Rate": history["learning_rate"],
        },
        "Learning Rate",
        "Swin-Unet Polynomial LR Schedule",
        "learning_rate_curve.png",
    )

    # Dashboard.
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
    )

    axes[0, 0].plot(
        epochs,
        history["train_loss"],
        label="Train",
    )
    axes[0, 0].plot(
        epochs,
        history["val_loss"],
        label="Validation",
    )
    axes[0, 0].set_title("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(
        epochs,
        history["train_dice"],
        label="Train",
    )
    axes[0, 1].plot(
        epochs,
        history["val_dice"],
        label="Validation",
    )

    best_index = history[
        "val_dice"
    ].idxmax()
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

    axes[0, 1].axvline(
        best_epoch,
        linestyle="--",
        alpha=0.7,
    )
    axes[0, 1].set_title(
        f"Dice — Best epoch "
        f"{best_epoch}, {best_dice:.4f}"
    )
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].plot(
        epochs,
        history["val_iou"],
        label="IoU",
    )
    axes[1, 0].plot(
        epochs,
        history["val_precision"],
        label="Precision",
    )
    axes[1, 0].plot(
        epochs,
        history["val_recall"],
        label="Recall",
    )
    axes[1, 0].set_title(
        "Validation Metrics"
    )
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(
        epochs,
        history["learning_rate"],
    )
    axes[1, 1].set_title(
        "Learning Rate"
    )
    axes[1, 1].grid(alpha=0.25)

    for axis in axes.flat:
        axis.set_xlabel("Epoch")

    fig.suptitle(
        f"Swin-Unet — BRISC Segmentation — Seed {SEED}"
    )
    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )
    fig.savefig(
        FIGURES_DIR
        / "training_summary.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(
        "Saved: training_summary.png",
        flush=True,
    )

    def load_gray(path):
        image = (
            Image.open(path)
            .convert("L")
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

    def load_mask(path):
        image = (
            Image.open(path)
            .convert("L")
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
        ).astype(np.uint8)

    def overlay(
        image,
        ground_truth,
        prediction,
    ):
        result = np.stack(
            [image, image, image],
            axis=-1,
        )

        tp = (
            (ground_truth == 1)
            & (prediction == 1)
        )
        fp = (
            (ground_truth == 0)
            & (prediction == 1)
        )
        fn = (
            (ground_truth == 1)
            & (prediction == 0)
        )

        alpha = 0.70

        # TP -> green.
        result[tp, 0] *= 1 - alpha
        result[tp, 1] = (
            result[tp, 1]
            * (1 - alpha)
            + alpha
        )
        result[tp, 2] *= 1 - alpha

        # FP -> red.
        result[fp, 0] = (
            result[fp, 0]
            * (1 - alpha)
            + alpha
        )
        result[fp, 1] *= 1 - alpha
        result[fp, 2] *= 1 - alpha

        # FN -> blue.
        result[fn, 0] *= 1 - alpha
        result[fn, 1] *= 1 - alpha
        result[fn, 2] = (
            result[fn, 2]
            * (1 - alpha)
            + alpha
        )

        return np.clip(
            result,
            0,
            1,
        )

    def qualitative(
        csv_path,
        prediction_dir,
        filename,
        title,
        count=12,
    ):
        dataframe = (
            pd.read_csv(csv_path)
            .sort_values("dice")
            .reset_index(drop=True)
        )

        indices = (
            np.linspace(
                0,
                len(dataframe) - 1,
                min(
                    count,
                    len(dataframe),
                ),
            )
            .round()
            .astype(int)
        )

        selected = (
            dataframe.iloc[indices]
            .reset_index(drop=True)
        )

        fig, axes = plt.subplots(
            len(selected),
            4,
            figsize=(
                12,
                2.8 * len(selected),
            ),
        )

        if len(selected) == 1:
            axes = np.expand_dims(
                axes,
                0,
            )

        for row_index, row in selected.iterrows():
            image = load_gray(
                Path(row["image_path"])
            )
            gt = load_mask(
                Path(row["mask_path"])
            )
            pred = load_mask(
                prediction_dir
                / f"{row['id']}.png"
            )
            ov = overlay(
                image,
                gt,
                pred,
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
                f"MRI\n{row['id']}"
            )

            axes[
                row_index,
                1,
            ].imshow(
                gt,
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
                pred,
                cmap="gray",
                vmin=0,
                vmax=1,
            )
            axes[
                row_index,
                2,
            ].set_title(
                f"Prediction\n"
                f"Dice={row['dice']:.3f}"
            )

            axes[
                row_index,
                3,
            ].imshow(ov)
            axes[
                row_index,
                3,
            ].set_title(
                "TP / FP / FN"
            )

            for column in range(4):
                axes[
                    row_index,
                    column,
                ].axis("off")

        fig.suptitle(
            title
            + "\nGreen=TP, Red=FP, Blue=FN",
            fontsize=14,
            y=0.999,
        )
        fig.tight_layout(
            rect=[0, 0, 1, 0.985]
        )
        fig.savefig(
            FIGURES_DIR
            / filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        print(
            f"Saved: {filename}",
            flush=True,
        )

    def best_median_worst(
        csv_path,
        prediction_dir,
        filename,
        title,
    ):
        dataframe = (
            pd.read_csv(csv_path)
            .sort_values("dice")
            .reset_index(drop=True)
        )

        selected = pd.DataFrame(
            [
                dataframe.iloc[0],
                dataframe.iloc[
                    len(dataframe) // 2
                ],
                dataframe.iloc[-1],
            ]
        ).reset_index(drop=True)

        labels = (
            "Worst",
            "Median",
            "Best",
        )

        fig, axes = plt.subplots(
            3,
            4,
            figsize=(12, 9),
        )

        for row_index, row in selected.iterrows():
            image = load_gray(
                Path(row["image_path"])
            )
            gt = load_mask(
                Path(row["mask_path"])
            )
            pred = load_mask(
                prediction_dir
                / f"{row['id']}.png"
            )
            ov = overlay(
                image,
                gt,
                pred,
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
                gt,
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
                pred,
                cmap="gray",
                vmin=0,
                vmax=1,
            )
            axes[
                row_index,
                2,
            ].set_title(
                f"Prediction\n"
                f"Dice={row['dice']:.3f}"
            )

            axes[
                row_index,
                3,
            ].imshow(ov)
            axes[
                row_index,
                3,
            ].set_title(
                "TP / FP / FN"
            )

            for column in range(4):
                axes[
                    row_index,
                    column,
                ].axis("off")

        fig.suptitle(
            title
            + "\nGreen=TP, Red=FP, Blue=FN",
            fontsize=14,
        )
        fig.tight_layout(
            rect=[0, 0, 1, 0.96]
        )
        fig.savefig(
            FIGURES_DIR
            / filename,
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        print(
            f"Saved: {filename}",
            flush=True,
        )

    qualitative(
        METRICS_DIR
        / "final_validation_per_image.csv",
        PREDICTIONS_DIR
        / "validation",
        "validation_qualitative_examples.png",
        f"Swin-Unet Validation — Seed {SEED}",
    )

    best_median_worst(
        METRICS_DIR
        / "final_validation_per_image.csv",
        PREDICTIONS_DIR
        / "validation",
        "validation_best_median_worst.png",
        "Swin-Unet Validation Cases",
    )

    qualitative(
        METRICS_DIR
        / "test_per_image_metrics.csv",
        PREDICTIONS_DIR
        / "test",
        "test_qualitative_examples.png",
        f"Swin-Unet Official Test — Seed {SEED}",
    )

    best_median_worst(
        METRICS_DIR
        / "test_per_image_metrics.csv",
        PREDICTIONS_DIR
        / "test",
        "test_best_median_worst.png",
        "Swin-Unet Official Test Cases",
    )

    print("", flush=True)
    print("=" * 78, flush=True)
    print(
        "FIGURE GENERATION COMPLETE",
        flush=True,
    )
    print("=" * 78, flush=True)
    print(
        FIGURES_DIR,
        flush=True,
    )


def run_child_stream(stage, log_filename):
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
        str(script_path),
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
    print("=" * 78)
    print(
        "SWIN-UNET — SAFE TWO-PROCESS PIPELINE"
    )
    print("=" * 78)
    print(
        "1) train/eval child: PyTorch only "
        "(no Matplotlib/pandas/SciPy)"
    )
    print(
        "2) figures child: Matplotlib only "
        "(no PyTorch/SciPy)"
    )
    print(f"Batch 24 | Seed {SEED}")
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
    print("=" * 78)
    print("ALL COMPLETE")
    print("=" * 78)
    print(
        f"Outputs:\n{RUN_DIR}"
    )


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
    args = parser.parse_args()

    if args.stage == "train_eval":
        train_eval_stage()
    elif args.stage == "figures":
        figures_stage()
    else:
        parent()
