"""Reference functions extracted unchanged from the user-supplied baseline.
Only used for protocol parity tests; never imported by the experiment.
"""
import hashlib
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF, InterpolationMode
CFG = None

class BRISCSegmentationDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        training: bool,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.training = training
        self.epoch = 0

    def __len__(self):
        return len(self.df)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def _sample_rng(self, sample_id: str) -> random.Random:
        token = f"{CFG.seed}:{self.epoch}:{sample_id}"

        digest = hashlib.sha256(
            token.encode("utf-8")
        ).hexdigest()

        return random.Random(
            int(digest[:16], 16)
        )

    def __getitem__(self, index):
        row = self.df.iloc[index]

        image = Image.open(
            row["image_path"]
        ).convert("L")

        mask = Image.open(
            row["mask_path"]
        ).convert("L")

        # Grayscale -> Resize
        image = TF.resize(
            image,
            [CFG.image_size, CFG.image_size],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )

        mask = TF.resize(
            mask,
            [CFG.image_size, CFG.image_size],
            interpolation=InterpolationMode.NEAREST,
        )

        # Training augmentation only
        if self.training:
            rng = self._sample_rng(
                str(row["id"])
            )

            # Same geometric transform for MRI and mask
            if rng.random() < CFG.hflip_probability:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

            angle = rng.uniform(
                -CFG.rotation_degrees,
                CFG.rotation_degrees,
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

            # MRI-only intensity transforms
            brightness_factor = rng.uniform(
                1.0 - CFG.brightness_delta,
                1.0 + CFG.brightness_delta,
            )

            contrast_factor = rng.uniform(
                1.0 - CFG.contrast_delta,
                1.0 + CFG.contrast_delta,
            )

            image = TF.adjust_brightness(
                image,
                brightness_factor,
            )

            image = TF.adjust_contrast(
                image,
                contrast_factor,
            )

        # ToTensor
        image = TF.to_tensor(
            image
        ).repeat(3, 1, 1)

        # Normalize MRI
        image = TF.normalize(
            image,
            CFG.imagenet_mean,
            CFG.imagenet_std,
        )

        # Binary mask
        mask_np = (
            np.asarray(mask, dtype=np.uint8) >= 128
        ).astype(np.float32)

        mask_tensor = torch.from_numpy(
            mask_np
        ).unsqueeze(0)

        return {
            "image": image,
            "mask": mask_tensor,
            "id": str(row["id"]),
            "image_path": str(row["image_path"]),
            "mask_path": str(row["mask_path"]),
        }

class BCEDiceLoss(nn.Module):
    def __init__(
        self,
        bce_weight=0.5,
        dice_weight=0.5,
        smooth=1e-6,
    ):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self,
        logits,
        targets,
    ):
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

        dice = (
            2.0 * intersection
            + self.smooth
        ) / (
            denominator
            + self.smooth
        )

        dice_loss = (
            1.0
            - dice.mean()
        )

        total = (
            self.bce_weight * bce
            + self.dice_weight * dice_loss
        )

        return (
            total,
            bce.detach(),
            dice_loss.detach(),
        )
