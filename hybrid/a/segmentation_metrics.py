"""Metric definitions retained from the supplied ResNet34-U-Net benchmark. No SciPy."""
from typing import Dict
import numpy as np

def boundary_pixels(
    mask: np.ndarray,
) -> np.ndarray:

    m = mask.astype(bool)

    if not m.any():
        return np.empty(
            (0, 2),
            dtype=np.float32,
        )

    p = np.pad(
        m,
        1,
        mode="constant",
        constant_values=False,
    )

    center = p[
        1:-1,
        1:-1,
    ]

    interior = center.copy()

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue

            interior &= p[
                1 + dy :
                1 + dy + m.shape[0],
                1 + dx :
                1 + dx + m.shape[1],
            ]

    boundary = (
        center
        & (~interior)
    )

    return np.argwhere(
        boundary
    ).astype(np.float32)

def directed_min_distances(
    a: np.ndarray,
    b: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:

    outputs = []

    for start in range(
        0,
        len(a),
        chunk_size,
    ):
        chunk = a[
            start :
            start + chunk_size
        ].astype(np.float32)

        diff = (
            chunk[:, None, :]
            - b[None, :, :].astype(np.float32)
        )

        d2 = np.sum(
            diff * diff,
            axis=2,
        )

        outputs.append(
            np.sqrt(
                np.min(
                    d2,
                    axis=1,
                )
            )
        )

    return np.concatenate(
        outputs
    )

def hd95_numpy(
    pred: np.ndarray,
    target: np.ndarray,
) -> float:

    pred = pred.astype(bool)
    target = target.astype(bool)

    if (
        not pred.any()
        and not target.any()
    ):
        return 0.0

    if pred.any() != target.any():
        return float("nan")

    bp = boundary_pixels(
        pred
    )

    bg = boundary_pixels(
        target
    )

    if len(bp) == 0 or len(bg) == 0:
        return float("nan")

    d1 = directed_min_distances(
        bp,
        bg,
    )

    d2 = directed_min_distances(
        bg,
        bp,
    )

    return float(
        np.percentile(
            np.concatenate(
                [d1, d2]
            ),
            95,
        )
    )

def safe_div(
    numerator,
    denominator,
    default=0.0,
):
    if denominator == 0:
        return default
    return numerator / denominator

def image_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    compute_hd95: bool = True,
) -> Dict[str, float]:

    p = pred.astype(np.uint8)
    g = gt.astype(np.uint8)

    tp = int(
        np.logical_and(
            p == 1,
            g == 1,
        ).sum()
    )

    fp = int(
        np.logical_and(
            p == 1,
            g == 0,
        ).sum()
    )

    fn = int(
        np.logical_and(
            p == 0,
            g == 1,
        ).sum()
    )

    tn = int(
        np.logical_and(
            p == 0,
            g == 0,
        ).sum()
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
        "hd95_pixels": hd95_numpy(
            p,
            g,
        ) if compute_hd95 else float("nan"),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
