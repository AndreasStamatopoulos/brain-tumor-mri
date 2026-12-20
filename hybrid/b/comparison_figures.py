"""Post-training A/B reports. Imports plotting libraries only, never torch/SciPy."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from artifact_io import save_csv, save_json
from experiment_config import SEEDS

COLORS = {42: "#2878B5", 100: "#DC7633", 2026: "#27916B"}


def a_benchmark_row(folder):
    values = {str(seed): json.loads((Path(folder) / "Outputs" / f"seed_{seed}" / "Config" / "paired_A" / "final_summary.json").read_text()) for seed in SEEDS}
    mapping = {"dice": "test_dice", "iou": "test_iou", "precision": "test_precision",
               "recall": "test_recall", "hd95": "test_hd95_pixels"}
    row = {"model": "Hybrid A", "seeds": {}, "means": {}, "sds": {},
           "source": "Verified paired A snapshots"}
    for seed, result in values.items():
        row["seeds"][seed] = {key: result[field] for key, field in mapping.items()}
    for key, field in mapping.items():
        v = [result[field] for result in values.values()]
        row["means"][key], row["sds"][key] = float(np.mean(v)), float(np.std(v, ddof=1))
    return row


def paired_image_table(a, b):
    if a["id"].duplicated().any() or b["id"].duplicated().any() or set(a["id"]) != set(b["id"]):
        raise RuntimeError("A/B per-image comparison requires identical unique IDs.")
    fields = ["id", "dice", "iou", "precision", "recall", "hd95_pixels", "gt_pixels"]
    joined = a[fields].merge(b[fields], on="id", how="inner", suffixes=("_A", "_B"), validate="one_to_one")
    if not (joined["gt_pixels_A"] == joined["gt_pixels_B"]).all():
        raise RuntimeError("A/B ground-truth areas differ for the same image IDs.")
    for metric in ("dice", "iou", "precision", "recall", "hd95_pixels"):
        joined["delta_" + metric] = joined[metric + "_B"] - joined[metric + "_A"]
    fa, fb = np.isfinite(joined["hd95_pixels_A"]), np.isfinite(joined["hd95_pixels_B"])
    joined["hd95_status"] = np.select([fa & fb, fa & ~fb, ~fa & fb],
                                     ["both_defined", "A_only", "B_only"], default="neither_defined")
    joined["zero_dice_A"] = joined["dice_A"] == 0
    joined["zero_dice_B"] = joined["dice_B"] == 0
    common = joined.loc[fa & fb]
    stats = {"n_images": len(joined), "delta_definition": "B minus A",
             "mean_delta_dice": float(joined["delta_dice"].mean()),
             "hd95_status_counts": joined["hd95_status"].value_counts().to_dict(),
             "hd95_on_common_defined_images": {"n": len(common),
                 "A_mean": float(common["hd95_pixels_A"].mean()),
                 "B_mean": float(common["hd95_pixels_B"].mean()),
                 "mean_delta": float(common["delta_hd95_pixels"].mean())},
             "dice_zero_A": int(joined["zero_dice_A"].sum()),
             "dice_zero_B": int(joined["zero_dice_B"].sum()),
             "zero_dice_recovered": int((joined["zero_dice_A"] & ~joined["zero_dice_B"]).sum()),
             "new_zero_dice": int((~joined["zero_dice_A"] & joined["zero_dice_B"]).sum()),
             "note": "Descriptive image pairing, not patient-level independence or a significance test."}
    return joined, stats


def paired_case_panels(run, a_run, split, joined, save_figure, overlay):
    ranked = joined.sort_values(["dice_A", "id"]).reset_index(drop=True)
    indices = np.unique(np.linspace(0, len(ranked) - 1, min(6, len(ranked))).round().astype(int))
    selected = ranked.iloc[indices].copy()
    selected["rule"] = "six evenly spaced A Dice ranks; selection independent of B score"
    save_csv(run / "Metrics" / f"{split}_A_B_case_selection.csv", selected)
    missing = [str(a_run / "Probabilities" / split / f"{sid}.npz") for sid in selected["id"]
               if not (a_run / "Probabilities" / split / f"{sid}.npz").is_file()]
    if missing:
        print(f"A/B qualitative panels skipped for {split}: A NPZ files are unavailable; numeric comparisons are saved.", flush=True)
        return {"status": "skipped_missing_A_npz", "missing": missing}
    for page, start in enumerate(range(0, len(selected), 3), 1):
        records = selected.iloc[start:start + 3].to_dict("records")
        fig, axes = plt.subplots(len(records), 4, figsize=(12, 3 * len(records)), squeeze=False)
        for row, record in enumerate(records):
            sid = record["id"]
            with np.load(run / "Probabilities" / split / f"{sid}.npz", allow_pickle=False) as b:
                im, target = b["image"], b["target"]
                pb = (b["probability"] >= float(b["threshold"])).astype(np.uint8)
            with np.load(a_run / "Probabilities" / split / f"{sid}.npz", allow_pickle=False) as a:
                if not np.array_equal(a["target"], target) or not np.array_equal(a["image"], im):
                    raise RuntimeError(f"A/B qualitative references differ: {sid}.")
                pa = (a["probability"] >= float(a["threshold"])).astype(np.uint8)
            axes[row, 0].imshow(im, cmap="gray", vmin=0, vmax=255)
            axes[row, 0].set_title(sid, fontsize=8)
            axes[row, 1].imshow(target, cmap="gray", vmin=0, vmax=1)
            axes[row, 1].set_title("Ground truth")
            for col, label, prediction in ((2, "A", pa), (3, "B", pb)):
                axes[row, col].imshow(overlay(im, target, prediction))
                axes[row, col].set_title(f"{label} | Dice {record['dice_' + label]:.3f}")
            for ax in axes[row]:
                ax.axis("off")
        fig.suptitle(f"{split.title()} | Same cases selected by A Dice ranks | TP green, FP red, FN blue", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        save_figure(fig, run / "Figures", f"{split}_A_B_same_cases_{page:02d}")
    return {"status": "created", "cases": len(selected)}


def additional_seed_figures(run, seed, summary, save_figure, overlay):
    figures, metrics = run / "Figures", run / "Metrics"
    hist = pd.read_csv(metrics / "history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for prefix, label in (("train", "Training"), ("val", "Validation")):
        axes[0].plot(hist["epoch"], hist[prefix + "_sdf_loss"], label=label)
        axes[2].plot(hist["epoch"], hist[prefix + "_region_loss_a_definition"], label=label)
    for key, weight, label in (("bce", 0.45, "0.45 BCE"), ("dice_loss", 0.45, "0.45 Dice"),
                              ("sdf_loss", 0.10, "0.10 SDF")):
        axes[1].plot(hist["epoch"], weight * hist["val_" + key], label=label)
    for ax, label in zip(axes, ("Raw normalized SDF loss", "Weighted validation components",
                              "0.5 BCE + 0.5 Dice diagnostic")):
        ax.set(xlabel="Epoch", ylabel=label); ax.grid(alpha=0.2); ax.legend(fontsize=8)
    fig.suptitle(f"Experiment B loss decomposition | Seed {seed}")
    fig.tight_layout(); save_figure(fig, figures, "loss_components_with_sdf")
    source = run / "Config" / "loss_sanity_examples.npz"
    if source.exists():
        with np.load(source, allow_pickle=False) as data:
            images, targets, maps = data["image"], data["target"], data["sdf"]
        fig, axes = plt.subplots(len(images), 3, figsize=(9, 2.6 * len(images)), squeeze=False)
        vmax = max(float(np.abs(maps).max()), 1e-6)
        for i in range(len(images)):
            axes[i, 0].imshow(images[i], cmap="gray", vmin=0, vmax=255)
            axes[i, 1].imshow(targets[i], cmap="gray", vmin=0, vmax=1)
            im = axes[i, 2].imshow(maps[i], cmap="coolwarm", vmin=-vmax, vmax=vmax)
            fig.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.04)
            for ax, label in zip(axes[i], ("Augmented training MRI", "Augmented binary target", "Normalized SDF")):
                ax.set_title(label, fontsize=9); ax.axis("off")
        fig.suptitle("Preflight geometry check | Negative inside, zero at inner boundary, positive outside", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96)); save_figure(fig, figures, "sdf_preflight_maps")
    reference = run / "Config" / "paired_A"
    if not (reference / "final_summary.json").is_file():
        raise RuntimeError("Verified A reference snapshot is missing; cannot produce A/B figures.")
    a_summary = json.loads((reference / "final_summary.json").read_text())
    ah = pd.read_csv(reference / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ah["epoch"], ah["val_dice"], label="A")
    axes[0].plot(hist["epoch"], hist["val_dice"], label="B")
    axes[1].plot(ah["epoch"], 0.5 * ah["val_bce"] + 0.5 * ah["val_dice_loss"], label="A")
    axes[1].plot(hist["epoch"], hist["val_region_loss_a_definition"], label="B")
    for ax, label in zip(axes, ("Validation Dice", "Validation 0.5 BCE + 0.5 Dice")):
        ax.set(xlabel="Epoch", ylabel=label); ax.grid(alpha=0.2); ax.legend()
    fig.suptitle(f"A/B learning curves | Seed {seed} | Selected epochs: A={a_summary['best_epoch']}, B={summary['best_epoch']}")
    fig.tight_layout(); save_figure(fig, figures, "A_B_learning_curves")
    provenance = json.loads((reference / "provenance.json").read_text())
    reports = {}
    for split, filename in (("validation", "final_validation_per_image.csv"), ("test", "test_per_image_metrics.csv")):
        joined, stats = paired_image_table(pd.read_csv(reference / filename), pd.read_csv(metrics / filename))
        save_csv(metrics / f"{split}_A_B_per_image.csv", joined)
        save_json(metrics / f"{split}_A_B_paired_metrics.json", stats)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        axes[0].scatter(joined["dice_A"], joined["dice_B"], s=10, alpha=0.5)
        axes[0].plot([0, 1], [0, 1], ls="--", color="0.5")
        axes[0].set(xlabel="A Dice", ylabel="B Dice", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        both = joined.loc[joined["hd95_status"] == "both_defined"]
        axes[1].scatter(both["delta_dice"], both["delta_hd95_pixels"], s=10, alpha=0.5)
        axes[1].axhline(0, color="0.5", lw=0.8); axes[1].axvline(0, color="0.5", lw=0.8)
        axes[1].set(xlabel="Dice difference (B minus A)", ylabel="HD95 difference (B minus A), px",
                    title=f"HD95 defined in both: {len(both)}/{len(joined)}")
        for ax in axes:ax.grid(alpha=0.2)
        fig.suptitle(f"{split.title()} paired image comparison | Seed {seed}")
        fig.tight_layout(); save_figure(fig, figures, f"{split}_A_B_paired_changes")
        reports[split] = paired_case_panels(run, Path(provenance["a_run_dir"]), split, joined, save_figure, overlay)
    save_json(figures / "A_B_comparison_notes.json", {"qualitative": reports,
              "delta": "B minus A; positive Dice and negative HD95 are improvements",
              "loss_comparison": "Raw A and B total objectives differ; the regional diagnostic uses the same 0.5/0.5 formula.",
              "hd95": "Full-run means can exclude different cases; paired common-defined HD95 and undefined counts are saved separately."})


def comparison_aggregate(root, b_table, save_figure):
    folder = root / "Summary"
    keys = ("test_dice", "test_iou", "test_precision", "test_recall", "test_hd95_pixels",
            "test_hd95_valid", "test_hd95_undefined", "test_dice_zero", "test_empty_prediction",
            "best_epoch", "epochs_completed", "training_time_seconds", "peak_vram_gib", "forward_images_per_second")
    rows, per_seed = [], {}
    for b in b_table.to_dict("records"):
        seed = int(b["seed"])
        path = root / "Outputs" / f"seed_{seed}" / "Config" / "paired_A" / "final_summary.json"
        a = json.loads(path.read_text())
        per_seed[seed] = (a, b)
        for key in keys:
            rows.append({"seed": seed, "metric": key, "A": a[key], "B": b[key], "B_minus_A": b[key] - a[key]})
    table = pd.DataFrame(rows)
    save_csv(folder / "A_B_per_seed_comparison.csv", table)
    stats = []
    for metric, data in table.groupby("metric", sort=False):
        record = {"metric": metric, "n_paired_seeds": len(data)}
        for field in ("A", "B", "B_minus_A"):
            record[field + "_mean"] = float(data[field].mean())
            record[field + "_sample_sd"] = float(data[field].std(ddof=1)) if len(data) > 1 else None
        stats.append(record)
    save_csv(folder / "A_B_mean_sd.csv", pd.DataFrame(stats))
    save_json(folder / "A_B_mean_sd.json", {"complete_three_seeds": len(per_seed) == 3,
              "paired_seeds": sorted(per_seed), "statistics": stats,
              "note": "Paired B-minus-A differences across seeds; sample SD is not a confidence interval. No significance claim from three seeds.",
              "timing": "B epoch time additionally includes CPU SDF calculation/transport; GPU-only forward throughput excludes the loss."})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, key, label in zip(axes, ("test_dice", "test_hd95_pixels", "test_dice_zero"),
                              ("Test Dice (higher is better)", "HD95 pixels (lower is better)", "Zero-Dice test images")):
        for seed, (a, b) in per_seed.items():
            ax.plot([0, 1], [a[key], b[key]], marker="o", color=COLORS[seed], label=f"Seed {seed}")
        ax.set(xticks=[0, 1], xticklabels=["A", "B"], ylabel=label, xlim=(-0.15, 1.15))
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Paired A/B comparison | {len(per_seed)}/3 seeds complete")
    fig.tight_layout(); save_figure(fig, folder, "A_B_paired_seed_comparison")
