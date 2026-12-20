# -*- coding: utf-8 -*-
"""BRISC segmentation training and evaluation. Use run.py from the repository root."""

from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
import os

DEFAULT_SEED = int(os.environ.get("BRISC_SEED", "42"))

IMAGE_SIZE = 224
BATCH_SIZE = 24
THRESHOLD = 0.5

BASE_ROOT = Path("runs/segmentation").resolve()
MODEL_ROOT = BASE_ROOT / "Models" / "LEVIT_UNET"
COMMON_SPLITS_DIR = BASE_ROOT / "Common_Splits"

TRAIN_IMAGES_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/train/images"
TRAIN_MASKS_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/train/masks"
TEST_IMAGES_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/test/images"
TEST_MASKS_DIR = Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task/test/masks"

LEVIT_192_URL = (
    "https://dl.fbaipublicfiles.com/LeViT/"
    "LeViT-192-92712e41.pth"
)

EXPECTED_PARAMS = 19_894_150
EXPECTED_PRETRAINED_TENSORS = 400
EXPECTED_PRETRAINED_PARAMS = 10_175_533


def paths_for_seed(seed):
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


def train_eval(seed):
    import csv, hashlib, itertools, json, math, platform, random, shutil, time
    from PIL import Image
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torchvision.transforms import functional as TF
    from torchvision.transforms import InterpolationMode

    P = paths_for_seed(seed)
    RUN = P["run"]
    CONFIG = P["config"]
    CKPT = P["checkpoints"]
    METRICS = P["metrics"]
    PREDS = P["predictions"]
    SPLIT = P["split"]

    MAX_EPOCHS = 200
    EARLIEST_STOP = 50
    PATIENCE = 30
    INITIAL_LR = 0.01
    MOMENTUM = 0.9
    WEIGHT_DECAY = 1e-4
    POLY_POWER = 0.9
    GRAD_CLIP = 1.0
    SMOOTH = 1e-6
    HFLIP_P = 0.5
    ROT_DEG = 10.0
    BRIGHT = 0.10
    CONTRAST = 0.10
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    # Refuse mixed reruns.
    if any(p.exists() for p in (
        METRICS / "history.csv",
        CKPT / "best_model.pth",
        CKPT / "last_model.pth",
    )):
        raise RuntimeError(
            f"Existing LeViT seed_{seed} run detected.\n"
            f"Delete or rename before rerun:\n{RUN}"
        )

    for d in (
        RUN, P["code"], CONFIG, CKPT, METRICS,
        P["figures"], PREDS, P["logs"], COMMON_SPLITS_DIR
    ):
        d.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def sha(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    def read_csv(path):
        with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def write_csv(path, rows, fieldnames=None):
        rows = list(rows)
        if not rows:
            return
        fieldnames = fieldnames or list(rows[0].keys())
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    def write_json(path, obj):
        clean = {}
        for k, v in obj.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                v = None
            clean[k] = v
        Path(path).write_text(json.dumps(clean, indent=4), encoding="utf-8")

    try:
        src = Path(__file__).resolve()
        shutil.copy2(src, P["code"] / "levit_unet_192_multiseed.py")
        shutil.copy2(src, CONFIG / "source_snapshot.py")
        (CONFIG / "source_sha256.txt").write_text(sha(src), encoding="utf-8")
    except Exception as exc:
        print(f"[WARNING] source snapshot failed: {exc}", flush=True)

    VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def norm_stem(stem):
        s = stem.lower()
        for suffix in (
            "_mask", "-mask", " mask", "_seg", "-seg",
            "_segmentation", "-segmentation"
        ):
            if s.endswith(suffix):
                s = s[:-len(suffix)]
        return s

    def files(folder):
        return sorted(
            p for p in Path(folder).rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXT
        )

    def pair(images_dir, masks_dir):
        masks = {}
        for m in files(masks_dir):
            masks.setdefault(norm_stem(m.stem), []).append(m)
        rows = []
        for im in files(images_dir):
            matches = masks.get(norm_stem(im.stem), [])
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected one mask for {im.name}; found {len(matches)}"
                )
            rows.append({
                "id": im.stem,
                "image_path": str(im),
                "mask_path": str(matches[0]),
            })
        return rows

    def get_split():
        if SPLIT.exists():
            print("Using existing common split:", flush=True)
            print(SPLIT, flush=True)
            rows = read_csv(SPLIT)
        else:
            print("=" * 78, flush=True)
            print(f"CREATING DUPLICATE-AWARE SPLIT — SEED {seed}", flush=True)
            print("=" * 78, flush=True)
            rows = pair(TRAIN_IMAGES_DIR, TRAIN_MASKS_DIR)
            if len(rows) != 3933:
                raise RuntimeError(f"Expected 3933 train pairs; found {len(rows)}")

            for i, row in enumerate(rows, 1):
                row["image_sha256"] = sha(row["image_path"])
                if i % 500 == 0 or i == len(rows):
                    print(f"  hashing: {i}/{len(rows)}", flush=True)

            groups = {}
            for row in rows:
                groups.setdefault(row["image_sha256"], []).append(row)

            grouped = [groups[k] for k in sorted(groups)]
            rng = random.Random(seed)
            rng.shuffle(grouped)

            val_hashes, val_count = set(), 0
            for group in grouped:
                size = len(group)
                if val_count + size <= 786:
                    val_hashes.add(group[0]["image_sha256"])
                    val_count += size
                if val_count == 786:
                    break

            if val_count != 786:
                raise RuntimeError(
                    f"Could not create exact 786-image duplicate-aware val set; "
                    f"reached {val_count}"
                )

            out = []
            for row in rows:
                out.append({
                    "id": row["id"],
                    "image_path": row["image_path"],
                    "mask_path": row["mask_path"],
                    "image_sha256": row["image_sha256"],
                    "split": "val" if row["image_sha256"] in val_hashes else "train",
                })
            write_csv(
                SPLIT, out,
                ["id", "image_path", "mask_path", "image_sha256", "split"]
            )
            rows = out
            print(f"Saved split:\n{SPLIT}", flush=True)

        tr = [r for r in rows if r["split"] == "train"]
        va = [r for r in rows if r["split"] == "val"]
        if len(tr) != 3147 or len(va) != 786:
            raise RuntimeError(f"Bad split: train={len(tr)}, val={len(va)}")

        if rows and "image_sha256" in rows[0]:
            trh = {r["image_sha256"] for r in tr}
            vah = {r["image_sha256"] for r in va}
            if trh & vah:
                raise RuntimeError("Duplicate SHA group crosses train/val")
        return tr, va

    train_rows, val_rows = get_split()
    test_rows = pair(TEST_IMAGES_DIR, TEST_MASKS_DIR)

    if len(test_rows) != 860:
        raise RuntimeError(f"Expected 860 test pairs; found {len(test_rows)}")

    class BRISCDataset(Dataset):
        def __init__(self, rows, training):
            self.rows = list(rows)
            self.training = bool(training)
            self.epoch = 0

        def __len__(self):
            return len(self.rows)

        def set_epoch(self, epoch):
            self.epoch = int(epoch)

        def rng(self, sample_id):
            token = f"{seed}:{self.epoch}:{sample_id}"
            digest = hashlib.sha256(token.encode()).hexdigest()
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
                rng = self.rng(row["id"])
                if rng.random() < HFLIP_P:
                    image, mask = TF.hflip(image), TF.hflip(mask)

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
                    image, rng.uniform(1.0 - BRIGHT, 1.0 + BRIGHT)
                )
                image = TF.adjust_contrast(
                    image, rng.uniform(1.0 - CONTRAST, 1.0 + CONTRAST)
                )

            x = TF.to_tensor(image).repeat(3, 1, 1)
            x = TF.normalize(x, MEAN, STD)
            y = (TF.pil_to_tensor(mask)[0] >= 128).float().unsqueeze(0)

            return {
                "image": x,
                "mask": y,
                "id": str(row["id"]),
                "image_path": str(row["image_path"]),
                "mask_path": str(row["mask_path"]),
            }

    def loader(ds, shuffle):
        g = torch.Generator().manual_seed(seed)
        return DataLoader(
            ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0,
            pin_memory=True, drop_last=False, generator=g
        )

    train_loader = loader(BRISCDataset(train_rows, True), True)
    val_loader = loader(BRISCDataset(val_rows, False), False)
    test_loader = loader(BRISCDataset(test_rows, False), False)

    # ========================================================
    # LeViT-UNet-192 architecture
    # ========================================================

    class Conv2d_BN(nn.Sequential):
        def __init__(
            self, a, b, ks=1, stride=1, pad=0,
            dilation=1, groups=1, bn_weight_init=1
        ):
            super().__init__()
            self.add_module(
                "c",
                nn.Conv2d(
                    a, b, ks, stride, pad, dilation, groups, bias=False
                ),
            )
            bn = nn.BatchNorm2d(b)
            nn.init.constant_(bn.weight, bn_weight_init)
            nn.init.constant_(bn.bias, 0)
            self.add_module("bn", bn)

    class Linear_BN(nn.Sequential):
        def __init__(self, a, b, bn_weight_init=1):
            super().__init__()
            self.add_module("c", nn.Linear(a, b, bias=False))
            bn = nn.BatchNorm1d(b)
            nn.init.constant_(bn.weight, bn_weight_init)
            nn.init.constant_(bn.bias, 0)
            self.add_module("bn", bn)

        def forward(self, x):
            linear, bn = self._modules.values()
            x = linear(x)
            return bn(x.flatten(0, 1)).reshape_as(x)

    class Residual(nn.Module):
        def __init__(self, module, drop=0):
            super().__init__()
            self.m = module
            self.drop = drop

        def forward(self, x):
            if self.training and self.drop > 0:
                mask = (
                    torch.rand(x.size(0), 1, 1, device=x.device)
                    .ge_(self.drop).div(1 - self.drop).detach()
                )
                return x + self.m(x) * mask
            return x + self.m(x)

    class Attention(nn.Module):
        def __init__(
            self, dim, key_dim, num_heads,
            attn_ratio, activation, resolution
        ):
            super().__init__()
            self.num_heads = num_heads
            self.scale = key_dim ** -0.5
            self.key_dim = key_dim
            self.d = int(attn_ratio * key_dim)
            self.dh = self.d * num_heads
            nh_kd = key_dim * num_heads

            self.qkv = Linear_BN(dim, self.dh + 2 * nh_kd)
            self.proj = nn.Sequential(
                activation(),
                Linear_BN(self.dh, dim, bn_weight_init=0),
            )

            points = list(itertools.product(range(resolution), repeat=2))
            offsets, idxs = {}, []
            for p1 in points:
                for p2 in points:
                    off = (abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                    if off not in offsets:
                        offsets[off] = len(offsets)
                    idxs.append(offsets[off])

            self.attention_biases = nn.Parameter(
                torch.zeros(num_heads, len(offsets))
            )
            self.register_buffer(
                "attention_bias_idxs",
                torch.LongTensor(idxs).view(len(points), len(points)),
            )

        def forward(self, x):
            B, N, _ = x.shape
            qkv = self.qkv(x)
            q, k, v = qkv.view(B, N, self.num_heads, -1).split(
                [self.key_dim, self.key_dim, self.d], dim=3
            )
            q = q.permute(0, 2, 1, 3)
            k = k.permute(0, 2, 1, 3)
            v = v.permute(0, 2, 1, 3)

            attn = (
                (q @ k.transpose(-2, -1)) * self.scale
                + self.attention_biases[:, self.attention_bias_idxs]
            ).softmax(dim=-1)

            x = (attn @ v).transpose(1, 2).reshape(B, N, self.dh)
            return self.proj(x)

    class Subsample(nn.Module):
        def __init__(self, stride, resolution):
            super().__init__()
            self.stride = stride
            self.resolution = resolution

        def forward(self, x):
            B, _, C = x.shape
            return (
                x.view(B, self.resolution, self.resolution, C)
                [:, ::self.stride, ::self.stride]
                .reshape(B, -1, C)
            )

    class AttentionSubsample(nn.Module):
        def __init__(
            self, in_dim, out_dim, key_dim, num_heads,
            attn_ratio, activation, stride, resolution, resolution_
        ):
            super().__init__()
            self.num_heads = num_heads
            self.scale = key_dim ** -0.5
            self.key_dim = key_dim
            self.d = int(attn_ratio * key_dim)
            self.dh = self.d * num_heads
            self.resolution_2 = resolution_ ** 2
            nh_kd = key_dim * num_heads

            self.kv = Linear_BN(in_dim, self.dh + nh_kd)
            self.q = nn.Sequential(
                Subsample(stride, resolution),
                Linear_BN(in_dim, nh_kd),
            )
            self.proj = nn.Sequential(
                activation(),
                Linear_BN(self.dh, out_dim),
            )

            points = list(itertools.product(range(resolution), repeat=2))
            points_ = list(itertools.product(range(resolution_), repeat=2))
            offsets, idxs = {}, []

            for p1 in points_:
                for p2 in points:
                    off = (
                        abs(p1[0] * stride - p2[0]),
                        abs(p1[1] * stride - p2[1]),
                    )
                    if off not in offsets:
                        offsets[off] = len(offsets)
                    idxs.append(offsets[off])

            self.attention_biases = nn.Parameter(
                torch.zeros(num_heads, len(offsets))
            )
            self.register_buffer(
                "attention_bias_idxs",
                torch.LongTensor(idxs).view(len(points_), len(points)),
            )

        def forward(self, x):
            B, N, _ = x.shape

            k, v = self.kv(x).view(B, N, self.num_heads, -1).split(
                [self.key_dim, self.d], dim=3
            )
            k = k.permute(0, 2, 1, 3)
            v = v.permute(0, 2, 1, 3)

            q = (
                self.q(x)
                .view(B, self.resolution_2, self.num_heads, self.key_dim)
                .permute(0, 2, 1, 3)
            )

            attn = (
                (q @ k.transpose(-2, -1)) * self.scale
                + self.attention_biases[:, self.attention_bias_idxs]
            ).softmax(dim=-1)

            x = (attn @ v).transpose(1, 2).reshape(B, -1, self.dh)
            return self.proj(x)

    class Conv2dReLU(nn.Sequential):
        def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
            super().__init__(
                nn.Conv2d(
                    in_ch, out_ch, kernel_size,
                    padding=padding, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

    class DecoderBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.up = nn.UpsamplingBilinear2d(scale_factor=2)
            self.conv1 = Conv2dReLU(in_ch, out_ch)
            self.conv2 = Conv2dReLU(out_ch, out_ch)

        def forward(self, x):
            x = self.up(x)
            x = self.conv1(x)
            return self.conv2(x)

    class LeViTUNet192(nn.Module):
        def __init__(self):
            super().__init__()
            n = 192
            act = nn.Hardswish

            # 3-channel adaptation: allows exact ImageNet first-conv reuse.
            self.cnn_b1 = nn.Sequential(
                Conv2d_BN(3, n // 8, 3, 2, 1), act()
            )
            self.cnn_b2 = nn.Sequential(
                Conv2d_BN(n // 8, n // 4, 3, 2, 1), act()
            )
            self.cnn_b3 = nn.Sequential(
                Conv2d_BN(n // 4, n // 2, 3, 2, 1), act()
            )
            self.cnn_b4 = nn.Sequential(
                Conv2d_BN(n // 2, n, 3, 2, 1)
            )

            self.decoderBlock_1 = DecoderBlock(
                n + (192 + 288 + 384), 512
            )
            self.decoderBlock_2 = DecoderBlock(
                n // 2 + 512, 256
            )
            self.decoderBlock_3 = DecoderBlock(
                n // 4 + 256, 128
            )
            self.segmentation_head = nn.Sequential(
                nn.Conv2d(n // 8 + 128, 1, 3, padding=1),
                nn.UpsamplingBilinear2d(scale_factor=2),
            )

            embed_dim = [192, 288, 384]
            num_heads = [3, 5, 6]
            depth = [4, 4, 4]
            key_dim = [32, 32, 32]
            down_ops = [
                ["Subsample", 32, 192 // 32, 4, 2, 2],
                ["Subsample", 32, 288 // 32, 4, 2, 2],
                [""],
            ]

            blocks = []
            resolution = 14

            for stage, (ed, kd, dpth, nh, do) in enumerate(
                zip(embed_dim, key_dim, depth, num_heads, down_ops)
            ):
                for _ in range(dpth):
                    blocks.append(
                        Residual(
                            Attention(
                                ed, kd, nh, 2, act, resolution
                            )
                        )
                    )
                    h = ed * 2
                    blocks.append(
                        Residual(
                            nn.Sequential(
                                Linear_BN(ed, h),
                                act(),
                                Linear_BN(h, ed, bn_weight_init=0),
                            )
                        )
                    )

                if do[0] == "Subsample":
                    resolution_ = (resolution - 1) // do[5] + 1
                    blocks.append(
                        AttentionSubsample(
                            embed_dim[stage],
                            embed_dim[stage + 1],
                            key_dim=do[1],
                            num_heads=do[2],
                            attn_ratio=do[3],
                            activation=act,
                            stride=do[5],
                            resolution=resolution,
                            resolution_=resolution_,
                        )
                    )

                    resolution = resolution_

                    if do[4] > 0:
                        h = embed_dim[stage + 1] * do[4]
                        blocks.append(
                            Residual(
                                nn.Sequential(
                                    Linear_BN(embed_dim[stage + 1], h),
                                    act(),
                                    Linear_BN(
                                        h, embed_dim[stage + 1],
                                        bn_weight_init=0
                                    ),
                                )
                            )
                        )

            self.blocks = nn.Sequential(*blocks)
            self.block_1 = self.blocks[0:8]
            self.block_2 = self.blocks[8:18]
            self.block_3 = self.blocks[18:]
            self.up = nn.UpsamplingBilinear2d(scale_factor=2)

        def forward(self, x):
            x1 = self.cnn_b1(x)       # 112, 24
            x2 = self.cnn_b2(x1)      # 56, 48
            x3 = self.cnn_b3(x2)      # 28, 96
            xc = self.cnn_b4(x3)      # 14, 192

            x = xc.flatten(2).transpose(1, 2)

            x = self.block_1(x)
            B, N, _ = x.shape
            s = int(N ** 0.5)
            r1 = x.reshape(B, s, s, -1).permute(0, 3, 1, 2)

            x = self.block_2(x)
            B, N, _ = x.shape
            s = int(N ** 0.5)
            r2 = x.reshape(B, s, s, -1).permute(0, 3, 1, 2)
            r2u = self.up(r2)

            x = self.block_3(x)
            B, N, _ = x.shape
            s = int(N ** 0.5)
            r3 = x.reshape(B, s, s, -1).permute(0, 3, 1, 2)
            r3u = self.up(self.up(r3))

            if r3u.shape != r2u.shape:
                r3u = F.interpolate(
                    r3u, size=r2u.shape[2:],
                    mode="bilinear", align_corners=True
                )

            att_all = torch.cat([r1, r2u, r3u], dim=1)
            dec = self.decoderBlock_1(
                torch.cat([xc, att_all], dim=1)
            )
            dec = self.decoderBlock_2(
                torch.cat([dec, x3], dim=1)
            )
            dec = self.decoderBlock_3(
                torch.cat([dec, x2], dim=1)
            )
            return self.segmentation_head(
                torch.cat([dec, x1], dim=1)
            )

    def load_pretrained(model):
        print("Loading official LeViT-192 ImageNet checkpoint...", flush=True)

        checkpoint = torch.hub.load_state_dict_from_url(
            LEVIT_192_URL,
            map_location="cpu",
            progress=True,
            check_hash=False,
        )

        if "model" not in checkpoint:
            raise RuntimeError("Unexpected LeViT checkpoint format")

        source = checkpoint["model"]
        target = model.state_dict()
        mapped = {}

        # Transformer blocks.
        for key, tensor in source.items():
            if (
                key in target
                and tuple(target[key].shape) == tuple(tensor.shape)
            ):
                mapped[key] = tensor

        # ImageNet convolutional stem -> LeViT-UNet CNN stem.
        prefix_map = {
            "patch_embed.0.": "cnn_b1.0.",
            "patch_embed.2.": "cnn_b2.0.",
            "patch_embed.4.": "cnn_b3.0.",
            "patch_embed.6.": "cnn_b4.0.",
        }

        for key, tensor in source.items():
            for source_prefix, target_prefix in prefix_map.items():
                if key.startswith(source_prefix):
                    candidate = target_prefix + key[len(source_prefix):]
                    if (
                        candidate in target
                        and tuple(target[candidate].shape)
                        == tuple(tensor.shape)
                    ):
                        mapped[candidate] = tensor

        model.load_state_dict(mapped, strict=False)

        parameter_names = {name for name, _ in model.named_parameters()}
        loaded_params = sum(
            tensor.numel()
            for key, tensor in mapped.items()
            if key in parameter_names
        )

        print(f"Pretrained tensors loaded: {len(mapped):,}", flush=True)
        print(f"Pretrained parameters loaded: {loaded_params:,}", flush=True)

        if len(mapped) != EXPECTED_PRETRAINED_TENSORS:
            raise RuntimeError(
                f"Expected {EXPECTED_PRETRAINED_TENSORS} pretrained tensors; "
                f"got {len(mapped)}"
            )

        if loaded_params != EXPECTED_PRETRAINED_PARAMS:
            raise RuntimeError(
                f"Expected {EXPECTED_PRETRAINED_PARAMS:,} pretrained params; "
                f"got {loaded_params:,}"
            )

        return len(mapped), loaded_params

    # ---------------- loss / metrics ----------------

    class BCEDiceLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.bce = nn.BCEWithLogitsLoss()

        def forward(self, logits, targets):
            bce = self.bce(logits, targets)
            probs = torch.sigmoid(logits)
            intersection = (probs * targets).sum((1, 2, 3))
            denominator = probs.sum((1, 2, 3)) + targets.sum((1, 2, 3))
            soft_dice = (
                2.0 * intersection + SMOOTH
            ) / (
                denominator + SMOOTH
            )
            dice_loss = 1.0 - soft_dice.mean()
            return 0.5 * bce + 0.5 * dice_loss

    def safe_div(a, b):
        return 0.0 if b == 0 else a / b

    def image_metrics(pred, target):
        pred, target = pred.bool(), target.bool()
        tp = int((pred & target).sum().item())
        fp = int((pred & ~target).sum().item())
        fn = int((~pred & target).sum().item())
        tn = int((~pred & ~target).sum().item())

        if tp + fp == 0 and tp + fn == 0:
            dice, iou = 1.0, 1.0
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

    def mean(rows, key):
        return sum(float(r[key]) for r in rows) / len(rows)

    def summarize(rows):
        return {
            k: mean(rows, k)
            for k in ("dice", "iou", "precision", "recall", "pixel_accuracy")
        }

    # ---------------- HD95 final-only ----------------

    def boundary_coords(mask):
        x = mask.float()[None, None]
        local = F.avg_pool2d(x, 3, 1, 1)[0, 0]
        boundary = mask.bool() & ~(mask.bool() & (local == 1.0))
        return torch.nonzero(boundary, as_tuple=False).float()

    def directed_min(a, b, chunk=256):
        out = []
        for start in range(0, a.shape[0], chunk):
            d = torch.cdist(a[start:start + chunk], b)
            out.append(d.min(dim=1).values)
        return torch.cat(out)

    def hd95(pred, target):
        pred, target = pred.bool(), target.bool()
        pa, ta = bool(pred.any()), bool(target.any())

        if not pa and not ta:
            return 0.0
        if pa != ta:
            return float("nan")

        bp, bt = boundary_coords(pred), boundary_coords(target)
        if bp.shape[0] == 0 or bt.shape[0] == 0:
            return float("nan")

        d = torch.cat([directed_min(bp, bt), directed_min(bt, bp)])
        return float(torch.quantile(d, 0.95).item())

    def lr_for_epoch(epoch0):
        return INITIAL_LR * (1.0 - epoch0 / MAX_EPOCHS) ** POLY_POWER

    def train_epoch(model, loader_, criterion, optimizer, device, epoch):
        model.train()
        loader_.dataset.set_epoch(epoch)
        rows, total_loss, count = [], 0.0, 0

        for batch in loader_:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")

            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP
            )
            if not torch.isfinite(torch.as_tensor(grad)):
                raise RuntimeError("Non-finite gradient norm")

            optimizer.step()

            bs = images.shape[0]
            total_loss += float(loss.detach()) * bs
            count += bs

            with torch.no_grad():
                pred = torch.sigmoid(logits) >= THRESHOLD
                target = masks >= 0.5
                for i in range(bs):
                    rows.append(image_metrics(pred[i, 0], target[i, 0]))

        s = summarize(rows)
        s["loss"] = total_loss / count
        return s

    @torch.inference_mode()
    def validate(model, loader_, criterion, device):
        model.eval()
        rows, total_loss, count = [], 0.0, 0

        for batch in loader_:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, masks)
            pred = torch.sigmoid(logits) >= THRESHOLD
            target = masks >= 0.5

            bs = images.shape[0]
            total_loss += float(loss) * bs
            count += bs

            for i in range(bs):
                rows.append({
                    "id": batch["id"][i],
                    "image_path": batch["image_path"][i],
                    "mask_path": batch["mask_path"][i],
                    **image_metrics(pred[i, 0], target[i, 0]),
                })

        s = summarize(rows)
        s["loss"] = total_loss / count
        return s, rows

    def nanmean(rows, key):
        vals = [
            float(r[key]) for r in rows
            if not math.isnan(float(r[key]))
        ]
        return float("nan") if not vals else sum(vals) / len(vals)

    @torch.inference_mode()
    def final_eval(model, loader_, device, split_name):
        model.eval()
        pred_dir = PREDS / split_name
        pred_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        start = time.perf_counter()

        for batch_index, batch in enumerate(loader_, 1):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["mask"] >= 0.5
            logits = model(images)
            predictions = (torch.sigmoid(logits) >= THRESHOLD).cpu()

            for i in range(predictions.shape[0]):
                pred = predictions[i, 0]
                target = targets[i, 0].cpu()
                metrics = image_metrics(pred, target)
                metrics["hd95_pixels"] = hd95(pred, target)

                sample_id = batch["id"][i]
                rows.append({
                    "id": sample_id,
                    "image_path": batch["image_path"][i],
                    "mask_path": batch["mask_path"][i],
                    **metrics,
                })

                TF.to_pil_image(pred.float().unsqueeze(0)).save(
                    pred_dir / f"{sample_id}.png"
                )

            if batch_index % 10 == 0 or batch_index == len(loader_):
                print(
                    f"  {split_name}: batch {batch_index}/{len(loader_)}",
                    flush=True,
                )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        summary = {
            "dice": mean(rows, "dice"),
            "iou": mean(rows, "iou"),
            "precision": mean(rows, "precision"),
            "recall": mean(rows, "recall"),
            "pixel_accuracy": mean(rows, "pixel_accuracy"),
            "hd95_pixels": nanmean(rows, "hd95_pixels"),
            "evaluation_seconds": elapsed,
            "evaluation_images_per_second": len(loader_.dataset) / elapsed,
        }
        return summary, rows

    @torch.inference_mode()
    def throughput(model, loader_, device):
        model.eval()
        total_images, total_ms = 0, 0.0

        for batch_index, batch in enumerate(loader_):
            images = batch["image"].to(device, non_blocking=True)

            if batch_index < 2:
                _ = model(images)
                torch.cuda.synchronize()
                continue

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = model(images)
            end.record()
            torch.cuda.synchronize()

            total_ms += start.elapsed_time(end)
            total_images += images.shape[0]

        return total_images / (total_ms / 1000.0)

    # ---------------- config / startup ----------------

    write_json(CONFIG / "config.json", {
        "model": "LEVIT_UNET_192",
        "seed": seed,
        "input_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "parameters_expected": EXPECTED_PARAMS,
        "encoder_dims": "192/288/384",
        "heads": "3/5/6",
        "depths": "4/4/4",
        "key_dim": 32,
        "pretraining": "Official LeViT-192 ImageNet",
        "pretrained_url": LEVIT_192_URL,
        "split_csv": str(SPLIT),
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
    })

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
            f"GPU total memory GiB: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.4f}",
        ]

    (CONFIG / "environment.txt").write_text(
        "\n".join(env), encoding="utf-8"
    )
    write_csv(CONFIG / "train_manifest.csv", train_rows)
    write_csv(CONFIG / "val_manifest.csv", val_rows)
    write_csv(CONFIG / "test_manifest.csv", test_rows)

    print("=" * 78, flush=True)
    print(f"BRISC SEGMENTATION — LeViT-UNet-192 — SEED {seed}", flush=True)
    print("=" * 78, flush=True)
    print(f"Input:            {IMAGE_SIZE}x{IMAGE_SIZE}", flush=True)
    print(f"Batch:            {BATCH_SIZE}", flush=True)
    print(f"Seed:             {seed}", flush=True)
    print("Encoder dims:     192 / 288 / 384", flush=True)
    print("Heads:            3 / 5 / 6", flush=True)
    print("Depths:           4 / 4 / 4", flush=True)
    print("Key dim:          32", flush=True)
    print("Pretraining:      Official LeViT-192 ImageNet", flush=True)
    print("Optimizer:        SGD + Nesterov", flush=True)
    print(f"Initial LR:       {INITIAL_LR}", flush=True)
    print("Loss:             0.5 BCEWithLogits + 0.5 Soft Dice", flush=True)
    print("HD95:             final validation/test only", flush=True)
    print(f"Split:\n{SPLIT}", flush=True)
    print(f"Training pairs:   {len(train_rows)}", flush=True)
    print(f"Validation pairs: {len(val_rows)}", flush=True)
    print(f"Official test:    {len(test_rows)}", flush=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    device = torch.device("cuda")
    print(f"GPU:              {torch.cuda.get_device_name(0)}", flush=True)

    model = LeViTUNet192().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}", flush=True)

    if total_params != EXPECTED_PARAMS:
        raise RuntimeError(
            f"Expected {EXPECTED_PARAMS:,} params; got {total_params:,}"
        )

    pretrained_tensors, pretrained_params = load_pretrained(model)
    model = model.to(device)

    model.eval()
    with torch.inference_mode():
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        output = model(dummy)

    if tuple(output.shape) != (1, 1, 224, 224):
        raise RuntimeError(f"Bad forward output shape: {tuple(output.shape)}")

    del dummy, output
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

    # ---------------- training loop ----------------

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
        va, va_rows = validate(model, val_loader, criterion, device)
        epoch_seconds = time.perf_counter() - epoch_start

        row = {
            "epoch": epoch,
            "learning_rate": lr,
            "epoch_seconds": epoch_seconds,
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
        write_csv(METRICS / "history.csv", history, fields)

        improved = va["dice"] > best_dice

        if improved:
            best_dice = va["dice"]
            best_epoch = epoch
            non_improving = 0

            torch.save({
                "model_name": "LEVIT_UNET_192",
                "seed": seed,
                "epoch": epoch,
                "best_val_dice": best_dice,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "pretrained_tensor_count": pretrained_tensors,
                "pretrained_parameter_count": pretrained_params,
            }, CKPT / "best_model.pth")

            write_csv(
                METRICS / "best_validation_per_image.csv",
                va_rows,
            )
            write_json(
                METRICS / "best_validation_metrics.json",
                {"epoch": epoch, **va},
            )
            marker = "  <-- BEST"
        else:
            non_improving += 1
            marker = ""

        torch.save({
            "model_name": "LEVIT_UNET_192",
            "seed": seed,
            "epoch": epoch,
            "best_val_dice": best_dice,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "pretrained_tensor_count": pretrained_tensors,
            "pretrained_parameter_count": pretrained_params,
        }, CKPT / "last_model.pth")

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
            f"{epoch_seconds:.1f}s"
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

    print("\nRestoring best checkpoint...", flush=True)
    best = torch.load(
        CKPT / "best_model.pth",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(best["model_state_dict"])

    print(
        f"Restored epoch {best['epoch']} "
        f"(Dice={best['best_val_dice']:.6f})",
        flush=True,
    )

    print("\n" + "=" * 78, flush=True)
    print("FINAL VALIDATION", flush=True)
    print("=" * 78, flush=True)

    final_val, final_val_rows = final_eval(
        model, val_loader, device, "validation"
    )
    write_csv(
        METRICS / "final_validation_per_image.csv",
        final_val_rows,
    )
    write_json(
        METRICS / "final_validation_metrics.json",
        final_val,
    )

    print(f"Validation Dice:      {final_val['dice']:.6f}", flush=True)
    print(f"Validation IoU:       {final_val['iou']:.6f}", flush=True)
    print(f"Validation Precision: {final_val['precision']:.6f}", flush=True)
    print(f"Validation Recall:    {final_val['recall']:.6f}", flush=True)
    print(f"Validation HD95(px):  {final_val['hd95_pixels']:.6f}", flush=True)

    print("\n" + "=" * 78, flush=True)
    print("OFFICIAL TEST", flush=True)
    print("=" * 78, flush=True)

    final_test, final_test_rows = final_eval(
        model, test_loader, device, "test"
    )
    write_csv(
        METRICS / "test_per_image_metrics.csv",
        final_test_rows,
    )
    write_json(
        METRICS / "test_metrics.json",
        final_test,
    )

    print(f"Test Dice:      {final_test['dice']:.6f}", flush=True)
    print(f"Test IoU:       {final_test['iou']:.6f}", flush=True)
    print(f"Test Precision: {final_test['precision']:.6f}", flush=True)
    print(f"Test Recall:    {final_test['recall']:.6f}", flush=True)
    print(f"Test HD95(px):  {final_test['hd95_pixels']:.6f}", flush=True)

    forward_ips = throughput(model, test_loader, device)
    print(
        f"GPU-only forward throughput: {forward_ips:.2f} img/s",
        flush=True,
    )

    write_json(METRICS / "final_summary.json", {
        "model": "LEVIT_UNET_192",
        "seed": seed,
        "architecture": "LeViT-UNet-192 BRISC binary adaptation",
        "input_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "parameters": total_params,
        "encoder_dims": "192/288/384",
        "heads": "3/5/6",
        "depths": "4/4/4",
        "key_dim": 32,
        "pretraining": "Official LeViT-192 ImageNet",
        "pretrained_tensor_count": pretrained_tensors,
        "pretrained_parameter_count": pretrained_params,
        "split_csv": str(SPLIT),
        "optimizer": "SGD + Nesterov",
        "initial_lr": INITIAL_LR,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "Polynomial",
        "poly_power": POLY_POWER,
        "loss": "0.5 BCEWithLogits + 0.5 Soft Dice",
        "best_epoch": best["epoch"],
        "best_val_dice": best["best_val_dice"],
        "validation_dice": final_val["dice"],
        "validation_iou": final_val["iou"],
        "validation_precision": final_val["precision"],
        "validation_recall": final_val["recall"],
        "validation_hd95_pixels": final_val["hd95_pixels"],
        "test_dice": final_test["dice"],
        "test_iou": final_test["iou"],
        "test_precision": final_test["precision"],
        "test_recall": final_test["recall"],
        "test_hd95_pixels": final_test["hd95_pixels"],
        "gpu_only_forward_images_per_second": forward_ips,
        "peak_cuda_allocated_gib": peak_vram,
        "training_time_seconds": training_seconds,
        "training_time_hours": training_seconds / 3600.0,
        "hd95_empty_case_rule": (
            "both empty -> 0; one empty -> NaN; mean ignores NaN"
        ),
    })

    print("\n" + "=" * 78, flush=True)
    print("TRAINING + EVALUATION COMPLETE", flush=True)
    print("=" * 78, flush=True)
    print(f"Seed:                {seed}", flush=True)
    print(f"Best epoch:          {best['epoch']}", flush=True)
    print(f"Best Val Dice:       {best['best_val_dice']:.6f}", flush=True)
    print(f"Test Dice:           {final_test['dice']:.6f}", flush=True)
    print(f"Peak CUDA allocated: {peak_vram:.2f} GiB", flush=True)
    print(f"Training time:       {training_seconds / 3600.0:.2f} h", flush=True)
    print(f"Split:\n{SPLIT}", flush=True)
    print(f"Outputs:\n{RUN}", flush=True)


def figures(seed):
    import numpy as np
    import pandas as pd
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = paths_for_seed(seed)
    METRICS = P["metrics"]
    FIGURES = P["figures"]
    PREDS = P["predictions"]

    FIGURES.mkdir(parents=True, exist_ok=True)

    print("=" * 78, flush=True)
    print(f"LeViT-UNet-192 — FIGURES — SEED {seed}", flush=True)
    print("=" * 78, flush=True)
    print("NO PyTorch | NO torchvision | NO SciPy", flush=True)

    history = pd.read_csv(METRICS / "history.csv")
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
        plt.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: {filename}", flush=True)

    curve(
        {"Train": history["train_loss"], "Validation": history["val_loss"]},
        "Loss",
        f"LeViT-UNet-192 Training and Validation Loss — Seed {seed}",
        "loss_curve.png",
    )
    curve(
        {"Train": history["train_dice"], "Validation": history["val_dice"]},
        "Dice",
        f"LeViT-UNet-192 Training and Validation Dice — Seed {seed}",
        "dice_curve.png",
    )
    curve(
        {"Train": history["train_iou"], "Validation": history["val_iou"]},
        "IoU",
        f"LeViT-UNet-192 Training and Validation IoU — Seed {seed}",
        "iou_curve.png",
    )
    curve(
        {
            "Validation Precision": history["val_precision"],
            "Validation Recall": history["val_recall"],
        },
        "Score",
        f"LeViT-UNet-192 Validation Precision / Recall — Seed {seed}",
        "precision_recall_curve.png",
    )
    curve(
        {"Learning Rate": history["learning_rate"]},
        "Learning Rate",
        f"LeViT-UNet-192 Polynomial LR Schedule — Seed {seed}",
        "learning_rate_curve.png",
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(epochs, history["train_loss"], label="Train")
    axes[0, 0].plot(epochs, history["val_loss"], label="Validation")
    axes[0, 0].set_title("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(epochs, history["train_dice"], label="Train")
    axes[0, 1].plot(epochs, history["val_dice"], label="Validation")
    bi = history["val_dice"].idxmax()
    be = int(history.loc[bi, "epoch"])
    bd = float(history.loc[bi, "val_dice"])
    axes[0, 1].axvline(be, linestyle="--", alpha=0.7)
    axes[0, 1].set_title(f"Dice — Best epoch {be}, {bd:.4f}")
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

    fig.suptitle(f"LeViT-UNet-192 — BRISC Segmentation — Seed {seed}")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(
        FIGURES / "training_summary.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    print("Saved: training_summary.png", flush=True)

    def load_gray(path):
        image = Image.open(path).convert("L").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )
        return np.asarray(image, dtype=np.float32) / 255.0

    def load_mask(path):
        image = Image.open(path).convert("L").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST,
        )
        return (np.asarray(image, dtype=np.uint8) >= 128).astype(np.uint8)

    def overlay(image, gt, pred):
        result = np.stack([image, image, image], axis=-1)
        tp = (gt == 1) & (pred == 1)
        fp = (gt == 0) & (pred == 1)
        fn = (gt == 1) & (pred == 0)
        a = 0.70

        result[tp, 0] *= 1 - a
        result[tp, 1] = result[tp, 1] * (1 - a) + a
        result[tp, 2] *= 1 - a

        result[fp, 0] = result[fp, 0] * (1 - a) + a
        result[fp, 1] *= 1 - a
        result[fp, 2] *= 1 - a

        result[fn, 0] *= 1 - a
        result[fn, 1] *= 1 - a
        result[fn, 2] = result[fn, 2] * (1 - a) + a

        return np.clip(result, 0, 1)

    def panel(csv_path, pred_dir, filename, title, count=12):
        df = pd.read_csv(csv_path).sort_values("dice").reset_index(drop=True)
        idx = np.linspace(
            0, len(df) - 1, min(count, len(df))
        ).round().astype(int)
        selected = df.iloc[idx].reset_index(drop=True)

        fig, axes = plt.subplots(
            len(selected), 4, figsize=(12, 2.8 * len(selected))
        )
        if len(selected) == 1:
            axes = np.expand_dims(axes, 0)

        for r, row in selected.iterrows():
            image = load_gray(Path(row["image_path"]))
            gt = load_mask(Path(row["mask_path"]))
            pred = load_mask(pred_dir / f"{row['id']}.png")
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
        fig.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {filename}", flush=True)

    def best_median_worst(csv_path, pred_dir, filename, title):
        df = pd.read_csv(csv_path).sort_values("dice").reset_index(drop=True)
        selected = pd.DataFrame(
            [df.iloc[0], df.iloc[len(df) // 2], df.iloc[-1]]
        ).reset_index(drop=True)
        labels = ("Worst", "Median", "Best")

        fig, axes = plt.subplots(3, 4, figsize=(12, 9))

        for r, row in selected.iterrows():
            image = load_gray(Path(row["image_path"]))
            gt = load_mask(Path(row["mask_path"]))
            pred = load_mask(pred_dir / f"{row['id']}.png")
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
        fig.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {filename}", flush=True)

    panel(
        METRICS / "final_validation_per_image.csv",
        PREDS / "validation",
        "validation_qualitative_examples.png",
        f"LeViT-UNet-192 Validation — Seed {seed}",
    )
    best_median_worst(
        METRICS / "final_validation_per_image.csv",
        PREDS / "validation",
        "validation_best_median_worst.png",
        f"LeViT-UNet-192 Validation Cases — Seed {seed}",
    )
    panel(
        METRICS / "test_per_image_metrics.csv",
        PREDS / "test",
        "test_qualitative_examples.png",
        f"LeViT-UNet-192 Official Test — Seed {seed}",
    )
    best_median_worst(
        METRICS / "test_per_image_metrics.csv",
        PREDS / "test",
        "test_best_median_worst.png",
        f"LeViT-UNet-192 Official Test Cases — Seed {seed}",
    )

    print("\n" + "=" * 78, flush=True)
    print("FIGURE GENERATION COMPLETE", flush=True)
    print("=" * 78, flush=True)
    print(FIGURES, flush=True)


def run_child(stage, seed, log_name):
    script = Path(__file__).resolve()
    P = paths_for_seed(seed)
    P["logs"].mkdir(parents=True, exist_ok=True)
    log_path = P["logs"] / log_name

    process = subprocess.Popen(
        [
            sys.executable, "-u", str(script),
            "--stage", stage, "--seed", str(seed),
        ],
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

    rc = process.wait()
    if rc != 0:
        raise RuntimeError(
            f"Stage '{stage}' failed with exit code {rc}.\n"
            f"Full log:\n{log_path}"
        )


def parent(seed):
    P = paths_for_seed(seed)

    print("=" * 78)
    print(f"LeViT-UNet-192 — SAFE MULTI-SEED PIPELINE — SEED {seed}")
    print("=" * 78)
    print("Change only DEFAULT_SEED near the top, or use --seed.")
    print()
    print(f"Split:\n{P['split']}")
    print()
    print(f"Outputs:\n{P['run']}")
    print()
    print("1) train/eval child: PyTorch only")
    print("2) figures child: Matplotlib only")
    print(f"Batch {BATCH_SIZE} | Seed {seed}")
    print()

    run_child("train_eval", seed, "training_and_evaluation.log")

    print()
    print("Training/evaluation process closed cleanly.")
    print("Starting isolated figure process...")
    print()

    run_child("figures", seed, "figure_generation.log")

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
