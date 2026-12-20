"""Figure-only child: NumPy/Pandas/Pillow/Matplotlib, no torch or SciPy imports."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from artifact_io import save_json, save_csv, artifact_manifest
from experiment_config import SEEDS, MODEL_NAME
from comparison_figures import additional_seed_figures, comparison_aggregate, a_benchmark_row

ROOT = Path(__file__).resolve().parent
COLORS = {42: "#2878B5", 100: "#DC7633", 2026: "#27916B"}
SYNTHETIC_ONLY = False
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.facecolor": "white"})


def save_figure(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    if SYNTHETIC_ONLY:
        fig.text(0.5, -0.12, "SYNTHETIC PIPELINE TEST — NOT BRISC RESULTS", ha="center", color="#AA2222", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def overlay(image, target, prediction):
    result = np.repeat((image.astype(np.float32) / 255)[..., None], 3, axis=2)
    for selection, color in (((target == 1) & (prediction == 1), [0, 1, 0]),
                             ((target == 0) & (prediction == 1), [1, 0, 0]),
                             ((target == 1) & (prediction == 0), [0, 0.35, 1])):
        result[selection] = 0.3 * result[selection] + 0.7 * np.array(color)
    return np.clip(result, 0, 1)


def case_panel(run, split, selection, name, title):
    fig, axes = plt.subplots(len(selection), 5, figsize=(15, 2.5 * len(selection)), squeeze=False)
    for r, record in enumerate(selection.to_dict("records")):
        path = run / "Probabilities" / split / f"{record['id']}.npz"
        with np.load(path, allow_pickle=False) as data:
            image, target, probability = data["image"], data["target"], data["probability"]
            pred = (probability >= float(data["threshold"])).astype(np.uint8)
        axes[r, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_title(record["id"], fontsize=8)
        axes[r, 1].imshow(target, cmap="gray", vmin=0, vmax=1)
        axes[r, 1].set_title("Ground truth")
        axes[r, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[r, 2].set_title(f"Prediction | Dice {record['dice']:.3f}")
        axes[r, 3].imshow(overlay(image, target, pred))
        axes[r, 3].set_title("TP / FP / FN")
        im = axes[r, 4].imshow(probability, cmap="magma", vmin=0, vmax=1)
        axes[r, 4].set_title("Foreground probability")
        fig.colorbar(im, ax=axes[r, 4], fraction=0.046, pad=0.04)
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle(title, y=1.01, fontsize=13)
    fig.legend(handles=[Patch(color="green", label="True positive"), Patch(color="red", label="False positive"),
                        Patch(color="#0059FF", label="False negative")], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.025), frameon=False)
    fig.tight_layout()
    save_figure(fig, run / "Figures", name)


def seed_figures(output_root, seed):
    global SYNTHETIC_ONLY
    run = Path(output_root) / "Outputs" / f"seed_{seed}"
    metrics, figures = run / "Metrics", run / "Figures"
    if not (metrics / "final_summary.json").exists():
        raise RuntimeError("Final evaluation is incomplete; figures will not use partial predictions.")
    summary = json.loads((metrics / "final_summary.json").read_text())
    SYNTHETIC_ONLY = summary.get("synthetic_validation_only", False)
    history = pd.read_csv(metrics / "history.csv")
    epochs = history["epoch"]
    curves = [("loss", "Loss"), ("dice", "Dice"), ("iou", "IoU")]
    for key, label in curves:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.plot(epochs, history["train_" + key], label="Training", color="#2878B5")
        ax.plot(epochs, history["val_" + key], label="Validation", color="#DC7633")
        ax.axvline(summary["best_epoch"], ls="--", lw=1, color="0.4", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=label, title=f"Experiment B | Seed {seed}")
        ax.grid(alpha=0.2); ax.legend(); fig.tight_layout()
        save_figure(fig, figures, key + "_curve")
    for keys, labels, title, name in [
        (["val_precision", "val_recall"], ["Precision", "Recall"], "Validation score", "precision_recall_curve"),
        (["learning_rate"], ["Learning rate"], "Learning rate", "learning_rate_curve"),
        (["train_bce", "train_dice_loss", "val_bce", "val_dice_loss"],
         ["Train BCE", "Train Dice loss", "Validation BCE", "Validation Dice loss"], "Loss components", "loss_components")]:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for key, label in zip(keys, labels):
            ax.plot(epochs, history[key], label=label)
        ax.set(xlabel="Epoch", ylabel=title, title=f"Experiment B | Seed {seed}")
        ax.grid(alpha=0.2); ax.legend(); fig.tight_layout()
        save_figure(fig, figures, name)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, key in zip(axes.flat, ("loss", "dice", "iou", "bce", "dice_loss", "recall")):
        for prefix, label in (("train", "Training"), ("val", "Validation")):
            ax.plot(epochs, history[prefix + "_" + key], label=label)
        ax.axvline(summary["best_epoch"], color="0.5", ls="--", lw=0.8)
        ax.set(xlabel="Epoch", ylabel=key.replace("_", " ").title()); ax.grid(alpha=0.2)
    axes.flat[0].legend(); fig.suptitle(f"Experiment B training history | Seed {seed}")
    fig.tight_layout(); save_figure(fig, figures, "training_summary")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for ax, key, label in zip(axes, ("epoch_seconds", "peak_allocated_gib", "grad_norm_mean"),
                              ("Epoch compute time (s)", "Peak allocated VRAM (GiB)", "Mean gradient norm before clip")):
        ax.plot(epochs, history[key]); ax.set(xlabel="Epoch", ylabel=label); ax.grid(alpha=0.2)
    fig.tight_layout(); save_figure(fig, figures, "training_resources")
    selections = []
    for split, csv_name in (("validation", "final_validation_per_image.csv"), ("test", "test_per_image_metrics.csv")):
        df = pd.read_csv(metrics / csv_name).sort_values(["dice", "id"]).reset_index(drop=True)
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, key, label in zip(axes, ("dice", "iou", "hd95_pixels"), ("Dice", "IoU", "HD95 (pixels)")):
            values = df[key].dropna()
            ax.hist(values, bins=25, color="#2878B5", alpha=0.8)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set(xlabel=label, ylabel="Images", title=f"Defined: {len(values)}/{len(df)}")
        fig.suptitle(f"{split.title()} distributions | Seed {seed}")
        fig.tight_layout(); save_figure(fig, figures, f"{split}_metric_distributions")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, key in zip(axes, ("dice", "hd95_pixels")):
            sel = df.loc[(df["gt_area_fraction"] > 0) & df[key].notna()]
            ax.scatter(100 * sel["gt_area_fraction"], sel[key], s=10, alpha=0.45)
            ax.set_xscale("log"); ax.set(xlabel="Reference area (% of 224x224 image)", ylabel=key)
            ax.grid(alpha=0.2)
        fig.suptitle(f"{split.title()}: performance and reference area | Seed {seed}")
        fig.tight_layout(); save_figure(fig, figures, f"{split}_area_analysis")
        indices = np.unique(np.linspace(0, len(df) - 1, min(12, len(df))).round().astype(int))
        chosen = df.iloc[indices]
        for page, start in enumerate(range(0, len(chosen), 4), 1):
            case_panel(run, split, chosen.iloc[start:start + 4], f"{split}_qualitative_examples_{page:02d}",
                       f"{split.title()} cases sampled across Dice ranks | Seed {seed} | Page {page}")
        for sid in chosen["id"]:
            selections.append({"split": split, "id": sid, "rule": "12 evenly spaced Dice ranks; ID breaks ties"})
        bmw = df.iloc[[0, len(df) // 2, len(df) - 1]]
        case_panel(run, split, bmw, f"{split}_best_median_worst",
                   f"{split.title()}: worst / median / best by Dice | Seed {seed}")
        for label, sid in zip(("worst", "median", "best"), bmw["id"]):
            selections.append({"split": split, "id": sid, "rule": label + " Dice; ID breaks ties"})
        failures = df.loc[df["dice"] == 0].head(4)
        if not failures.empty:
            case_panel(run, split, failures, f"{split}_zero_dice_examples",
                       f"{split.title()}: first four zero-Dice cases by ID | Seed {seed}")
        counts = np.array([[df["tn"].sum(), df["fp"].sum()], [df["fn"].sum(), df["tp"].sum()]], dtype=np.int64)
        normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{counts[i,j]:,}\n{normalized[i,j]:.1%}", ha="center", va="center",
                        color="white" if normalized[i,j] > 0.5 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Background", "Tumor"],
               yticklabels=["Background", "Tumor"], xlabel="Prediction", ylabel="Reference",
               title=f"{split.title()} pixel counts | Row-normalized")
        fig.tight_layout(); save_figure(fig, figures, f"{split}_pixel_confusion")
    save_csv(metrics / "figure_case_selection.csv", pd.DataFrame(selections))
    save_json(figures / "figure_notes.json", {
        "formats": ["PNG 300 dpi", "PDF"],
        "qualitative_selection": "12 equally spaced Dice ranks; worst/median/best panels are descriptive selections, not random samples.",
        "undefined_hd95": "Excluded from HD95 histograms; counts shown and failures saved separately.",
        "pixel_confusion": "Pooled pixel counts; not a replacement for per-image macro Dice/IoU.",
        "probability": "Raw sigmoid foreground probability; no calibration claim.",
        "image_geometry": "All arrays and metrics are at the evaluated 224x224 resolution, not original MRI spacing."})
    additional_seed_figures(run, seed, summary, save_figure, overlay)
    artifact_manifest(run)
    save_json(run / "run_status.json", {"status": "complete", "run_identity": summary["run_identity"],
                                       "best_epoch": summary["best_epoch"], "figures_pending": False})
    print(f"Figures saved for seed {seed}: {figures}", flush=True)


def aggregate(output_root):
    global SYNTHETIC_ONLY
    root, folder = Path(output_root), Path(output_root) / "Summary"
    folder.mkdir(parents=True, exist_ok=True)
    summaries = []
    for seed in SEEDS:
        p = root / "Outputs" / f"seed_{seed}" / "Metrics" / "final_summary.json"
        if p.is_file():
            summaries.append(json.loads(p.read_text()))
    if not summaries:
        print("No completed evaluations available for aggregation.", flush=True)
        return
    table = pd.DataFrame(summaries).sort_values("seed")
    SYNTHETIC_ONLY = any(x.get("synthetic_validation_only", False) for x in summaries)
    save_csv(folder / "experiment_b_per_seed.csv", table)
    keys = ["test_dice", "test_iou", "test_precision", "test_recall", "test_hd95_pixels",
            "best_epoch", "peak_vram_gib", "training_time_seconds", "forward_images_per_second"]
    stats = {key: {"mean": float(table[key].mean()),
                   "sample_sd": float(table[key].std(ddof=1)) if len(table) > 1 else None,
                   "n_seeds": len(table)} for key in keys}
    save_json(folder / "experiment_b_mean_sd.json", {"complete_three_seeds": len(table) == 3,
              "seeds": table["seed"].tolist(), "statistics": stats,
              "note": "Mean and sample SD across runs, not across pooled images. SD is not a confidence interval."})
    baseline = json.loads((ROOT.parents[1] / "results" / "segmentation.json").read_text())
    if len(summaries) == len(SEEDS):
        baseline.append(a_benchmark_row(root))
    comparison = []
    for model in baseline:
        row = {"model": model["model"], "n_seeds": 3}
        for metric in ("dice", "iou", "precision", "recall", "hd95"):
            row[metric + "_mean"] = model["means"][metric]
            row[metric + "_sd"] = model["sds"][metric]
        comparison.append(row)
    row = {"model": "Hybrid B", "n_seeds": len(table)}
    for metric in ("dice", "iou", "precision", "recall", "hd95"):
        key = "test_" + ("hd95_pixels" if metric == "hd95" else metric)
        row[metric + "_mean"] = stats[key]["mean"]
        row[metric + "_sd"] = stats[key]["sample_sd"]
    comparison.append(row)
    save_csv(folder / "baseline_comparison.csv", pd.DataFrame(comparison))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, metric, label in zip(axes, ("dice", "hd95"), ("Test Dice (higher is better)", "HD95 in pixels (lower is better)")):
        for y, model in enumerate(baseline):
            ax.errorbar(model["means"][metric], y, xerr=model["sds"][metric], fmt="o", color="black", capsize=3)
            for offset, seed in zip((-0.15, 0, 0.15), SEEDS):
                ax.scatter(model["seeds"][str(seed)][metric], y + offset, c=COLORS[seed], s=20)
        y = len(baseline)
        key = "test_" + ("hd95_pixels" if metric == "hd95" else metric)
        ax.errorbar(stats[key]["mean"], y, xerr=stats[key]["sample_sd"] or 0,
                    fmt="D", color="black", capsize=3)
        for _, result in table.iterrows():
            offset = {-1: 0, 42: -0.15, 100: 0, 2026: 0.15}[int(result["seed"])]
            ax.scatter(result[key], y + offset, c=COLORS[int(result["seed"])], s=25)
        ax.set(yticks=range(len(baseline) + 1), yticklabels=[m["model"] for m in baseline] + [f"Hybrid B (n={len(table)})"],
               xlabel=label); ax.invert_yaxis(); ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Common BRISC protocol | Seed values and mean ± sample SD" + (" | PARTIAL HYBRID RESULTS" if len(table) < 3 else ""))
    fig.legend(handles=[Patch(color=COLORS[s], label=f"Seed {s}") for s in SEEDS], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.0), bbox_transform=fig.transFigure, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96)); save_figure(fig, folder, "test_dice_hd95_comparison")
    merged = None
    for seed in table["seed"].astype(int):
        df = pd.read_csv(root / "Outputs" / f"seed_{seed}" / "Metrics" / "test_per_image_metrics.csv")
        piece = df[["id", "dice", "iou", "hd95_pixels"]].set_index("id").add_suffix(f"_seed_{seed}")
        if merged is not None and set(piece.index) != set(merged.index):
            raise RuntimeError("Cannot aggregate different test image sets.")
        merged = piece if merged is None else merged.join(piece, how="inner")
    save_csv(folder / "test_per_image_across_seeds.csv", merged.reset_index())
    comparison_aggregate(root, table, save_figure)
    print(f"Aggregate saved: {len(table)}/3 completed seeds. {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        aggregate(args.output_root)
    elif args.seed is not None:
        seed_figures(args.output_root, args.seed)
    else:
        parser.error("Specify --seed or --aggregate.")
