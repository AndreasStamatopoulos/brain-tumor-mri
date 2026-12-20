import os
"""Experiment B: the fixed A protocol, with only the prescribed loss changed."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json

SEEDS = (42, 100, 2026)
MODEL_NAME = "R34_SWIN_SS2D_CA_B"
IMPLEMENTATION_VERSION = "1.0.0"


@dataclass(frozen=True)
class Config:
    seed: int = 42
    data_root: str = str(Path(os.environ.get("BRISC_ROOT", "data/brisc2025")).resolve() / "segmentation_task")
    split_root: str = str(Path("runs/segmentation/Common_Splits").resolve())
    output_root: str = str(Path("runs/segmentation/Models/HYBRID_EXPERIMENT_B").resolve())
    a_output_root: str = str(Path("runs/segmentation/Models/HYBRID_EXPERIMENT_A").resolve())
    resnet34_weights_path: str = ""
    image_size: int = 224
    batch_size: int = 24
    max_epochs: int = 200
    min_epochs_before_stop: int = 50
    patience: int = 30
    initial_lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    nesterov: bool = True
    poly_power: float = 0.9
    gradient_clip_norm: float = 1.0
    bce_weight: float = 0.45
    dice_weight: float = 0.45
    sdf_weight: float = 0.10
    dice_smooth: float = 1e-6
    threshold: float = 0.5
    hflip_probability: float = 0.5
    rotation_degrees: float = 10.0
    brightness_delta: float = 0.10
    contrast_delta: float = 0.10
    imagenet_mean: tuple = (0.485, 0.456, 0.406)
    imagenet_std: tuple = (0.229, 0.224, 0.225)
    num_workers: int = 0
    pin_memory: bool = True
    preflight_steps: int = 3
    progress_every_batches: int = 20

    @property
    def common_split_path(self):
        return Path(self.split_root) / f"brisc_segmentation_seed_{self.seed}.csv"

    @property
    def run_dir(self):
        return Path(self.output_root) / "Outputs" / f"seed_{self.seed}"

    @property
    def a_run_dir(self):
        return Path(self.a_output_root) / "Outputs" / f"seed_{self.seed}"

    def protocol(self):
        d = asdict(self)
        for k in ("data_root", "split_root", "output_root", "a_output_root", "resnet34_weights_path",
                  "preflight_steps", "progress_every_batches"):
            d.pop(k)
        return d

    def validate(self):
        if self.seed not in SEEDS:
            raise ValueError(f"Use the existing seeds {SEEDS}.")
        fixed = Config(seed=self.seed).protocol()
        if self.protocol() != fixed:
            raise ValueError("Experiment B protocol changed. Restore the fixed configuration.")
        a, b = Path(self.a_output_root).resolve(), Path(self.output_root).resolve()
        if a == b or a in b.parents or b in a.parents:
            raise ValueError("A and B output folders must be separate, non-overlapping directories.")


def architecture_spec():
    return {
        # Architecture identity is deliberately byte-compatible with A.
        "name": "R34_SWIN_SS2D_CA_A", "implementation_version": IMPLEMENTATION_VERSION,
        "input": [3, 224, 224], "output": [1, 224, 224],
        "encoder": "torchvision ResNet34, IMAGENET1K_V1, all layers trainable",
        "encoder_output_stride": 16,
        "layer4": "first conv1 and projection stride=1; all 3x3 convolutions dilation=padding=2",
        "swin": {"scales": [28, 14], "channels": [128, 256], "depths": [2, 2],
                 "heads": [4, 8], "window": 7, "shifts": [0, 3], "mlp_ratio": 4,
                 "dropout": 0.0, "attention_dropout": 0.0, "drop_path": 0.0,
                 "norm_eps": 1e-5, "implementation": "torchvision SwinTransformerBlock V1"},
        "ss2d": {"resolution": [14, 14], "channels": 512, "state_size": 16,
                 "expand": 2, "dt_rank": 32, "depthwise_conv": 3,
                 "directions": ["row-forward", "column-forward", "row-reverse", "column-reverse"],
                 "merge": "sum after inverse reordering", "residual": True,
                 "extra_mlp": False, "norm_eps": 1e-5,
                 "backend": "pure PyTorch scripted recurrence, checkpoint chunks of 16 positions",
                 "dt_initial_range": [0.001, 0.1], "dt_floor": 0.0001},
        "cross_attention": {"resolution": [14, 14], "channels": 256,
                            "latent_width": 128, "heads": 4, "dropout": 0.0,
                            "queries": "projected post-SS2D bottleneck",
                            "keys_values": "post-Swin layer3 skip, before layer4",
                            "output": "256-channel residual + DoubleConv"},
        "decoder_channels": [256, 128, 64, 32, 16],
        "decoder": "2x2 stride-2 transposed convolutions; two Conv3x3-BN-ReLU per refinement",
        "skip_resolutions": [14, 28, 56, 112],
        "output_head": "1x1 convolution, one logit; no sigmoid inside model",
        "new_linear_init": "Swin/CA truncated normal std=0.02; SS2D uses explicit module and dt initializers",
        "new_conv_init": "Kaiming fan_out for decoder/fusion; SS2D uses module initialization",
        "deep_supervision": False, "tta": False, "postprocessing": False,
    }


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def loss_spec():
    return {"name": "BCE_Dice_normalized_SDF", "weights": [0.45, 0.45, 0.10],
            "dice": "mean per-image Soft Dice, epsilon=1e-6, unchanged from A",
            "sdf": "EDT(background)*background - (EDT(foreground)-1)*foreground",
            "normalization": "sqrt(H**2+W**2); H=W=224 in the benchmark",
            "reduction": "mean(probability * normalized_SDF) over batch/channel/pixels",
            "mask": "final binarized mask after resize and geometric augmentation",
            "boundary_convention": "inner foreground pixels at EDT=1 have phi=0",
            "empty_or_full_reference": "zero SDF contribution; BCE and Dice remain active",
            "schedule": "fixed weights from epoch 1; no ramp or adaptive tuning",
            "negative_values": "permitted; no clamp", "distance_units": "pixels before normalization"}


def load_config(path, seed=None):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if seed is not None:
        d["seed"] = seed
    for name in ("imagenet_mean", "imagenet_std"):
        if name in d:
            d[name] = tuple(d[name])
    cfg = Config(**d)
    cfg.validate()
    return cfg
