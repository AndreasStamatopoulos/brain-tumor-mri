"""Training/evaluation child. Deliberately imports neither Matplotlib nor SciPy."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time
import traceback
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
import torchvision

from artifact_io import atomic_write, save_csv, save_json, sha256_file, source_identity
from experiment_config import load_config, architecture_spec, canonical_hash, MODEL_NAME
from hybrid_model import HybridExperimentA
from segmentation_data import prepare_data, make_loader, sample_metadata
from segmentation_metrics import image_metrics

ROOT = Path(__file__).resolve().parent


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
        p = logits.sigmoid()
        intersection = (p * target).sum(dim=(1, 2, 3))
        denominator = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice_loss = 1 - ((2 * intersection + self.smooth) / (denominator + self.smooth)).mean()
        return 0.5 * bce + 0.5 * dice_loss, bce.detach(), dice_loss.detach()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)


def capture_rng(loaders=None):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loaders": {name: loader.generator.get_state() for name, loader in (loaders or {}).items()}}


def restore_rng(state, loaders=None):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
    for name, value in state["loaders"].items():
        if loaders and name in loaders:
            loaders[name].generator.set_state(value.cpu())


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def save_torch(path, value):
    atomic_write(path, lambda f: torch.save(value, f))


def load_own_checkpoint(path):
    # These files include Python/NumPy RNG states. Load only checkpoints generated
    # by this trusted local pipeline; do not load arbitrary downloaded .pth files.
    return torch.load(path, map_location="cpu", weights_only=False)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_memory(device):
    if device.type != "cuda":
        return 0.0, 0.0
    return (torch.cuda.max_memory_allocated(device) / 1024**3,
            torch.cuda.max_memory_reserved(device) / 1024**3)


def environment_info():
    result = {"python": sys.version, "platform": platform.platform(),
              "torch": torch.__version__, "torchvision": torchvision.__version__,
              "numpy": np.__version__, "cuda_build": torch.version.cuda,
              "cudnn": torch.backends.cudnn.version(),
              "cuda_available": torch.cuda.is_available(),
              "cudnn_benchmark": True, "cudnn_deterministic": False,
              "tf32_matmul": False, "tf32_cudnn": False, "precision": "FP32",
              "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                           if d.metadata.get("Name")}}
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        result.update(gpu=prop.name, gpu_total_gib=prop.total_memory / 1024**3)
    return result


def run_identity(cfg, audit):
    hashes = source_identity(ROOT)
    training_files = ("experiment_config.py", "artifact_io.py", "hybrid_model.py",
                      "segmentation_data.py", "segmentation_metrics.py", "train_experiment_a.py")
    return canonical_hash({"protocol": cfg.protocol(), "architecture": architecture_spec(),
                           "data": audit["data_fingerprint"],
                           "source": {k: hashes[k] for k in training_files}})


def validate_checkpoint(checkpoint, identity):
    if checkpoint.get("run_identity") != identity:
        raise RuntimeError("Checkpoint belongs to different code, data, architecture or protocol. "
                           "Use a separate output folder; do not overwrite this run.")
    env = checkpoint["environment"]
    if env["torch"] != torch.__version__ or env["torchvision"] != torchvision.__version__:
        raise RuntimeError("PyTorch/torchvision changed since this run was created. Restore the original environment.")
    if torch.cuda.is_available() and env.get("gpu") != torch.cuda.get_device_name(0):
        raise RuntimeError("GPU model changed within this run. Resume on the original GPU model.")


def save_setup(cfg, frames, audit, identity, env):
    run = cfg.run_dir
    for name in ("Config", "Checkpoints", "Metrics", "Figures", "Predictions", "Probabilities", "Logs"):
        (run / name).mkdir(parents=True, exist_ok=True)
    saved_identity = run / "Config" / "run_identity.json"
    if saved_identity.exists():
        previous = json.loads(saved_identity.read_text())["run_identity"]
        if previous != identity:
            raise RuntimeError("Existing output folder contains a different run. Choose a new output_root.")
    save_json(saved_identity, {"run_identity": identity})
    save_json(run / "Config" / "config.json", asdict(cfg))
    save_json(run / "Config" / "architecture.json", architecture_spec())
    save_json(run / "Config" / "data_audit.json", audit)
    save_json(run / "Config" / "environment.json", env)
    save_json(run / "Config" / "source_hashes.json", source_identity(ROOT))
    shutil.copy2(cfg.common_split_path, run / "Config" / "original_common_split.csv")
    snapshot = run / "Config" / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for p in sorted(ROOT.glob("*.py")):
        shutil.copy2(p, snapshot / p.name)
    for part, frame in frames.items():
        save_csv(run / "Config" / f"{part}_manifest.csv", frame)


def optimizer_for(model, cfg):
    # Same weight decay on all trainable parameters as the supplied benchmark.
    return torch.optim.SGD(model.parameters(), lr=cfg.initial_lr, momentum=cfg.momentum,
                           weight_decay=cfg.weight_decay, nesterov=cfg.nesterov)


def update_step(model, images, masks, optimizer, criterion, cfg):
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    loss, bce, dice = criterion(logits, masks)
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite training loss; training stopped.")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm,
                                             error_if_nonfinite=True)
    optimizer.step()
    return logits.detach(), float(loss.detach()), float(bce), float(dice), float(grad_norm)


def preflight(cfg, frames, audit, identity, env, device):
    run, ckpt = cfg.run_dir, cfg.run_dir / "Checkpoints"
    initial_path = ckpt / "initial_model.pth"
    last_path = ckpt / "last_checkpoint.pth"
    report_path = run / "Config" / "preflight.json"
    if last_path.exists():
        validate_checkpoint(load_own_checkpoint(last_path), identity)
        if not report_path.exists():
            raise RuntimeError("A training checkpoint exists but its preflight record is missing.")
        return
    save_json(report_path, {"status": "running", "run_identity": identity})
    if initial_path.exists():
        initial = load_own_checkpoint(initial_path)
        validate_checkpoint(initial, identity)
        model = HybridExperimentA(pretrained=False)
        model.load_state_dict(initial["model_state_dict"], strict=True)
        restore_rng(initial["rng"])
    else:
        seed_everything(cfg.seed)
        model = HybridExperimentA(pretrained=True, weights_path=cfg.resnet34_weights_path)
        initial = {"kind": "initial", "model_state_dict": cpu_tree(model.state_dict()),
                   "rng": capture_rng(), "seed": cfg.seed, "run_identity": identity,
                   "environment": env, "architecture": architecture_spec(),
                   "protocol": cfg.protocol(), "pretrained_encoder": "ResNet34_Weights.IMAGENET1K_V1",
                   "encoder_checkpoint_sha256": model.encoder_checkpoint_sha256}
        save_torch(initial_path, initial)
        save_json(run / "Config" / "initial_model_identity.json",
                  {"sha256": sha256_file(initial_path), "seed": cfg.seed,
                   "encoder_checkpoint_sha256": model.encoder_checkpoint_sha256,
                   "purpose": "Preserve this exact initial state for independently training Experiment B."})
    del initial
    model = model.to(device).train()
    parameters = model.parameter_report()
    if parameters["total"] != 27_532_121:
        raise RuntimeError(f"Unexpected architecture parameter count: {parameters['total']}")
    save_json(run / "Config" / "parameter_counts.json", parameters)
    (run / "Config" / "model_structure.txt").write_text(str(model), encoding="utf-8")
    loader = make_loader(frames["train"], True, cfg)
    loader.dataset.set_epoch(1)
    batch = next(iter(loader))
    images, masks = batch["image"].to(device), batch["mask"].to(device)
    if images.shape != (24, 3, 224, 224):
        raise RuntimeError("Preflight must use a real batch of 24 at 224x224.")
    optimizer, criterion = optimizer_for(model, cfg), BCEDiceLoss(cfg.dice_smooth)
    torch.cuda.reset_peak_memory_stats(device)
    shapes, handles = {}, []
    for name in ("stem", "layer1", "swin28", "swin14", "ss2d", "deep_fusion", "up28", "up56", "up112", "head"):
        handles.append(getattr(model, name).register_forward_hook(
            lambda m, args, out, key=name: shapes.update({key: list(out.shape)})))
    steps = []
    print("Preflight: FP32 / batch 24 / forward + loss + backward + SGD step", flush=True)
    try:
        for i in range(cfg.preflight_steps):
            synchronize(device)
            t = time.perf_counter()
            logits, loss, bce, dice, grad = update_step(model, images, masks, optimizer, criterion, cfg)
            synchronize(device)
            steps.append({"step": i + 1, "seconds": time.perf_counter() - t,
                          "loss": loss, "grad_norm_before_clip": grad})
            print(f"  step {i+1}: {steps[-1]['seconds']:.2f}s, loss={loss:.5f}", flush=True)
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        if missing or bad:
            raise RuntimeError(f"Missing/non-finite gradients: {missing + bad}")
        peak = torch.cuda.max_memory_allocated(device) / 1024**3
        report = {"status": "passed", "run_identity": identity, "parameters": parameters,
                  "gpu": env.get("gpu"), "shapes": shapes, "steps": steps,
                  "peak_allocated_gib": peak,
                  "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
                  "timing_note": "First step includes warm-up; short technical check, not final benchmark timing.",
                  "initial_weights_preserved": True, "precision": "FP32", "batch": 24}
        save_json(report_path, report)
        print(f"Preflight PASSED: {peak:.2f} GiB allocated. Training will reload initial weights.", flush=True)
    finally:
        for h in handles:
            h.remove()


def summarize_rows(rows):
    df = pd.DataFrame(rows)
    result = {k: float(df[k].mean()) for k in ("dice", "iou", "precision", "recall", "pixel_accuracy")}
    hd = pd.to_numeric(df["hd95_pixels"], errors="coerce")
    result.update(n_images=len(df), hd95_pixels=float(hd.mean()), hd95_valid=int(hd.notna().sum()),
                  hd95_undefined=int(hd.isna().sum()), dice_zero=int((df["dice"] == 0).sum()),
                  empty_prediction=int(((df["tp"] + df["fp"]) == 0).sum()),
                  empty_reference=int(((df["tp"] + df["fn"]) == 0).sum()))
    for k in ("tp", "fp", "fn", "tn"):
        result[k + "_total"] = int(df[k].sum())
    return result


def train_epoch(model, loader, optimizer, criterion, cfg, device, epoch):
    model.train()
    loader.dataset.set_epoch(epoch)
    rows, order = [], []
    losses = np.zeros(3, dtype=np.float64)
    n, grads = 0, []
    for index, batch in enumerate(loader, 1):
        images, masks = batch["image"].to(device), batch["mask"].to(device)
        logits, loss, bce, dice, grad = update_step(model, images, masks, optimizer, criterion, cfg)
        pred = (logits.sigmoid() >= cfg.threshold).cpu().numpy()[:, 0]
        gt = batch["mask"].numpy()[:, 0] >= 0.5
        rows.extend(image_metrics(p, g, compute_hd95=False) for p, g in zip(pred, gt))
        size = len(batch["id"])
        losses += size * np.array([loss, bce, dice])
        n += size
        grads.append(grad)
        order.extend(batch["id"])
        if index == 1 or index % cfg.progress_every_batches == 0 or index == len(loader):
            print(f"  epoch {epoch:03d} batch {index:03d}/{len(loader)} loss={loss:.4f}", flush=True)
    result = summarize_rows(rows)
    result.update(zip(("loss", "bce", "dice_loss"), losses / n))
    result.update(grad_norm_mean=float(np.mean(grads)), grad_norm_max=float(np.max(grads)),
                  gradient_clip_fraction=float(np.mean(np.asarray(grads) > cfg.gradient_clip_norm)),
                  order_sha256=hashlib.sha256("\n".join(order).encode()).hexdigest())
    return result, order


@torch.inference_mode()
def evaluate(model, loader, criterion, cfg, device, split, export=False, hd95=False):
    model.eval()
    rows, totals, count = [], np.zeros(3, dtype=np.float64), 0
    synchronize(device)
    start = time.perf_counter()
    for bi, batch in enumerate(loader, 1):
        images, target = batch["image"].to(device), batch["mask"].to(device)
        logits = model(images)
        loss, bce, dice = criterion(logits, target)
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite predictions in {split}.")
        probability = logits.sigmoid().cpu().numpy()[:, 0].astype(np.float32)
        raw = logits.cpu().numpy()[:, 0].astype(np.float32) if export else None
        gt = (batch["mask"].numpy()[:, 0] >= 0.5).astype(np.uint8)
        pred = (probability >= cfg.threshold).astype(np.uint8)
        totals += len(gt) * np.array([float(loss), float(bce), float(dice)])
        count += len(gt)
        for i, sid in enumerate(batch["id"]):
            metric = image_metrics(pred[i], gt[i], compute_hd95=hd95)
            row = {"id": sid, "image_path": batch["image_path"][i], "mask_path": batch["mask_path"][i],
                   **metric, **sample_metadata(sid, int(gt[i].sum())),
                   "pred_pixels": int(pred[i].sum()),
                   "hd95_defined": bool(np.isfinite(metric["hd95_pixels"])),
                   "mean_foreground_probability": float(probability[i].mean())}
            rows.append(row)
            if export:
                png = cfg.run_dir / "Predictions" / split / f"{sid}.png"
                npz = cfg.run_dir / "Probabilities" / split / f"{sid}.npz"
                atomic_write(png, lambda f, j=i: Image.fromarray(pred[j] * 255).save(f, format="PNG"))
                atomic_write(npz, lambda f, j=i: np.savez_compressed(
                    f, probability=probability[j], logit=raw[j], target=gt[j],
                    image=batch["gray"][j].numpy().astype(np.uint8), sample_id=np.array(sid),
                    threshold=np.array(cfg.threshold, dtype=np.float32)))
        if export and (bi == 1 or bi % 10 == 0 or bi == len(loader)):
            print(f"  export {split}: {count}/{len(loader.dataset)} images", flush=True)
    synchronize(device)
    summary = summarize_rows(rows)
    summary.update(zip(("loss", "bce", "dice_loss"), totals / count))
    summary.update(evaluation_seconds=time.perf_counter() - start,
                   includes_hd95=hd95, includes_prediction_io=export)
    if not hd95:
        summary["hd95_valid"] = None
        summary["hd95_undefined"] = None
    return summary, pd.DataFrame(rows)


@torch.inference_mode()
def forward_benchmark(model, sample, device, warmup=5, iterations=20):
    model.eval()
    for _ in range(warmup):
        model(sample)
    synchronize(device)
    t = time.perf_counter()
    for _ in range(iterations):
        model(sample)
    synchronize(device)
    seconds = time.perf_counter() - t
    return {"forward_images_per_second": len(sample) * iterations / seconds,
            "forward_ms_per_batch": 1000 * seconds / iterations,
            "batch": len(sample), "warmup": warmup, "iterations": iterations,
            "excludes": "data loading, metrics, HD95 and disk I/O", "precision": "FP32"}


def save_subgroups(run, split, df):
    rows = []
    for grouping in ("tumor_type", "plane", "size_group"):
        for group, data in df.groupby(grouping, sort=True):
            rows.append({"grouping": grouping, "group": group,
                         **summarize_rows(data.to_dict("records"))})
    save_csv(run / "Metrics" / f"{split}_subgroups.csv", pd.DataFrame(rows))
    failures = df.loc[(df["dice"] == 0) | ~df["hd95_defined"]].copy()
    save_csv(run / "Metrics" / f"{split}_failures.csv", failures)


def best_payload(last):
    return {"kind": "best", "epoch": last["best_epoch"], "best_val_dice": last["best_val_dice"],
            "model_state_dict": last["best_model_state_dict"], "run_identity": last["run_identity"],
            "environment": last["environment"], "architecture": last["architecture"],
            "protocol": last["protocol"]}


def train_and_evaluate(cfg, frames, audit, identity, env, device):
    run, ckpt = cfg.run_dir, cfg.run_dir / "Checkpoints"
    pre = json.loads((run / "Config" / "preflight.json").read_text())
    if pre.get("status") != "passed" or pre.get("run_identity") != identity:
        raise RuntimeError("A matching successful preflight is required before training.")
    loaders = {p: make_loader(frame, p == "train", cfg) for p, frame in frames.items()}
    criterion = BCEDiceLoss(cfg.dice_smooth)
    model = HybridExperimentA(pretrained=False).to(device)
    optimizer = optimizer_for(model, cfg)
    last_path = ckpt / "last_checkpoint.pth"
    if last_path.exists():
        state = load_own_checkpoint(last_path)
        validate_checkpoint(state, identity)
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        restore_rng(state["rng"], loaders)
        history, best_state = state["history"], state["best_model_state_dict"]
        best_rows, best_stats = state["best_validation_rows"], state["best_validation_stats"]
        best, best_epoch, patience = state["best_val_dice"], state["best_epoch"], state["non_improving"]
        start_epoch, training_complete = state["epoch"] + 1, state["training_complete"]
        cumulative_seconds = state["training_compute_seconds"]
        peak_allocated, peak_reserved = state["peak_allocated_gib"], state["peak_reserved_gib"]
        print(f"Resume from completed epoch {state['epoch']}; best epoch {best_epoch}.", flush=True)
        # last_checkpoint is authoritative if interruption happened between its
        # atomic commit and updating best_model.pth/history.csv.
        save_torch(ckpt / "best_model.pth", best_payload(state))
        save_csv(run / "Metrics" / "history.csv", pd.DataFrame(history))
        save_csv(run / "Metrics" / "best_validation_per_image.csv", pd.DataFrame(best_rows))
        save_json(run / "Metrics" / "best_validation_metrics.json", {"epoch": best_epoch, **best_stats})
        del state
    else:
        state = load_own_checkpoint(ckpt / "initial_model.pth")
        validate_checkpoint(state, identity)
        model.load_state_dict(state["model_state_dict"], strict=True)
        restore_rng(state["rng"])
        history, best_state = [], None
        best_rows, best_stats = [], {}
        best, best_epoch, patience = -float("inf"), 0, 0
        start_epoch, training_complete, cumulative_seconds = 1, False, 0.0
        peak_allocated = peak_reserved = 0.0
        del state
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, cfg.max_epochs + 1) if not training_complete else ():
        synchronize(device)
        start = time.perf_counter()
        lr = cfg.initial_lr * (1 - (epoch - 1) / cfg.max_epochs) ** cfg.poly_power
        for group in optimizer.param_groups:
            group["lr"] = lr
        tr, order = train_epoch(model, loaders["train"], optimizer, criterion, cfg, device, epoch)
        va, val_rows = evaluate(model, loaders["val"], criterion, cfg, device, "validation")
        synchronize(device)
        elapsed = time.perf_counter() - start
        cumulative_seconds += elapsed
        allocated, reserved = peak_memory(device)
        peak_allocated = max(peak_allocated, allocated)
        peak_reserved = max(peak_reserved, reserved)
        row = {"epoch": epoch, "learning_rate": lr, "epoch_seconds": elapsed,
               "peak_allocated_gib": peak_allocated, "peak_reserved_gib": peak_reserved,
               "grad_norm_mean": tr["grad_norm_mean"], "grad_norm_max": tr["grad_norm_max"],
               "gradient_clip_fraction": tr["gradient_clip_fraction"],
               "train_order_sha256": tr["order_sha256"]}
        for prefix, stats in (("train", tr), ("val", va)):
            for name in ("loss", "bce", "dice_loss", "dice", "iou", "precision", "recall"):
                row[prefix + "_" + name] = stats[name]
        history.append(row)
        improved = va["dice"] > best
        if improved:
            best, best_epoch, patience = va["dice"], epoch, 0
            best_state = cpu_tree(model.state_dict())
            best_rows, best_stats = val_rows.to_dict("records"), va
        else:
            patience += 1
        training_complete = ((epoch >= cfg.min_epochs_before_stop and patience >= cfg.patience)
                             or epoch == cfg.max_epochs)
        state = {"kind": "resume", "epoch": epoch, "model_state_dict": cpu_tree(model.state_dict()),
                 "optimizer_state_dict": cpu_tree(optimizer.state_dict()), "rng": capture_rng(loaders),
                 "best_model_state_dict": best_state, "best_val_dice": best, "best_epoch": best_epoch,
                 "best_validation_rows": best_rows, "best_validation_stats": best_stats,
                 "non_improving": patience, "history": history, "training_complete": training_complete,
                 "training_compute_seconds": cumulative_seconds, "run_identity": identity,
                 "environment": env, "architecture": architecture_spec(), "protocol": cfg.protocol(),
                 "peak_allocated_gib": peak_allocated, "peak_reserved_gib": peak_reserved}
        checkpoint_start = time.perf_counter()
        atomic_write(run / "Config" / "training_orders" / f"epoch_{epoch:03d}.txt",
                     lambda f: f.write("\n".join(order) + "\n"), False)
        save_torch(last_path, state)
        if improved:
            save_torch(ckpt / "best_model.pth", best_payload(state))
            save_csv(run / "Metrics" / "best_validation_per_image.csv", val_rows)
            save_json(run / "Metrics" / "best_validation_metrics.json", {"epoch": epoch, **va})
        checkpoint_seconds = time.perf_counter() - checkpoint_start
        save_csv(run / "Metrics" / "history.csv", pd.DataFrame(history))
        print(f"Epoch {epoch:03d} | LR={lr:.6f} | train Dice={tr['dice']:.4f} | "
              f"val Dice={va['dice']:.4f} | {elapsed:.1f}s + save {checkpoint_seconds:.1f}s"
              f"{' BEST' if improved else ''}", flush=True)
        del state
        if training_complete:
            break
    if best_state is None:
        raise RuntimeError("No completed training epoch exists.")
    # Persisted best-validation Dice selected this checkpoint; no test feedback.
    model.load_state_dict(best_state, strict=True)
    del best_state, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    results = {}
    for part, export_name, csv_name, json_name in (
        ("val", "validation", "final_validation_per_image.csv", "final_validation_metrics.json"),
        ("test", "test", "test_per_image_metrics.csv", "test_metrics.json")):
        result, frame = evaluate(model, loaders[part], criterion, cfg, device,
                                 export_name, export=True, hd95=True)
        save_csv(run / "Metrics" / csv_name, frame)
        save_json(run / "Metrics" / json_name, result)
        save_subgroups(run, export_name, frame)
        results[part] = result
    sample = next(iter(loaders["val"]))["image"].to(device)
    efficiency = forward_benchmark(model, sample, device)
    save_json(run / "Metrics" / "efficiency.json", efficiency)
    parameters = model.parameter_report()
    summary = {"model": MODEL_NAME, "seed": cfg.seed, "run_identity": identity,
               "parameters": parameters["total"], "trainable_parameters": parameters["trainable"],
               "best_epoch": best_epoch, "best_val_dice": best, "epochs_completed": len(history),
               "training_time_seconds": cumulative_seconds,
               "training_time_note": "Sum of train+validation epoch times; checkpoint/figure/export I/O excluded.",
               "peak_vram_gib": peak_allocated, "peak_reserved_gib": peak_reserved,
               "initial_model_sha256": sha256_file(ckpt / "initial_model.pth"),
               "best_model_sha256": sha256_file(ckpt / "best_model.pth"),
               "input_size": cfg.image_size, "batch_size": cfg.batch_size, "precision": "FP32",
               "loss": "0.5 BCEWithLogits + 0.5 per-image Soft Dice", **efficiency}
    for prefix, part in (("final_val", "val"), ("test", "test")):
        for k, v in results[part].items():
            summary[prefix + "_" + k] = v
    save_json(run / "Metrics" / "final_summary.json", summary)
    save_json(run / "run_status.json", {"status": "evaluation_complete", "run_identity": identity,
                                       "best_epoch": best_epoch, "figures_pending": True})
    print(f"Completed seed {cfg.seed}: test Dice={results['test']['dice']:.6f}; "
          f"HD95={results['test']['hd95_pixels']:.4f}px "
          f"(valid {results['test']['hd95_valid']}/{results['test']['n_images']}).", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=("preflight", "train_eval"), required=True)
    args = parser.parse_args()
    cfg = load_config(args.config, args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the actual benchmark. CPU is supported only by the tests.")
    seed_everything(cfg.seed)
    device = torch.device("cuda:0")
    print(f"{MODEL_NAME} / seed {cfg.seed} / {args.mode} / {torch.cuda.get_device_name(0)}", flush=True)
    frames, audit = prepare_data(cfg)
    identity, env = run_identity(cfg, audit), environment_info()
    # Validate existing checkpoint before rewriting its environment metadata.
    for name in ("last_checkpoint.pth", "initial_model.pth"):
        p = cfg.run_dir / "Checkpoints" / name
        if p.exists():
            validate_checkpoint(load_own_checkpoint(p), identity)
            break
    save_setup(cfg, frames, audit, identity, env)
    try:
        if args.mode == "preflight":
            preflight(cfg, frames, audit, identity, env, device)
        else:
            train_and_evaluate(cfg, frames, audit, identity, env, device)
    except BaseException as exc:
        save_json(cfg.run_dir / "run_status.json", {"status": "interrupted_or_failed",
                  "mode": args.mode, "error": str(exc), "traceback": traceback.format_exc(),
                  "resume": "Rerun the same command; restore last completed epoch. No partial batch resume."})
        raise


if __name__ == "__main__":
    main()
