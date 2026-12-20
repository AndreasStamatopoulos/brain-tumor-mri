"""Exact Euclidean signed distances. Imported only by the SciPy worker/tests.

Discrete convention follows LIVIAETS/boundary-loss one_hot2dist.
The fixed diagonal normalization and weights are this experiment's choices.
"""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt


def normalized_sdf(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or not np.isin(mask, (0, 1)).all():
        raise ValueError("SDF requires a nonempty 2-D binary mask.")
    pos = mask.astype(bool)
    if not pos.any() or pos.all():
        # No foreground/background interface exists within this reference.
        return np.zeros(pos.shape, dtype=np.float32)
    neg = ~pos
    phi = distance_transform_edt(neg) * neg - (distance_transform_edt(pos) - 1.0) * pos
    return (phi / math.hypot(*pos.shape)).astype(np.float32)


def batch_sdf(masks):
    masks = np.asarray(masks)
    if masks.ndim != 4 or masks.shape[1] != 1 or masks.shape[0] == 0:
        raise ValueError("Expected binary masks shaped B,1,H,W.")
    return np.stack([normalized_sdf(m[0]) for m in masks], axis=0)[:, None]
