"""Generate explicitly synthetic fixtures to exercise every figure export.

Usage: python tests/figure_smoke.py --output /a/temporary/folder
This does NOT train or evaluate BRISC and must not be used as thesis results.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from artifact_io import save_json, save_csv
from segmentation_metrics import image_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "SYNTHETIC_TEST_ONLY.txt").write_text("NOT BRISC RESULTS. Figure and export validation only.\n")
    yy, xx = np.mgrid[:224, :224]
    for seed in (42, 100, 2026):
        run = output / "Outputs" / f"seed_{seed}"
        rows = []
        for split in ("validation", "test"):
            pdir = run / "Probabilities" / split
            pdir.mkdir(parents=True, exist_ok=True)
            rows = []
            for i in range(12):
                sid = f"SYNTHETIC_TEST_{i:02d}_gl_ax_t1"
                radius = 5 + i * 3
                gt = (((xx - 112) ** 2 + (yy - 112) ** 2) < radius**2).astype(np.uint8)
                prediction = np.roll(gt, 12 - i, axis=1) if i else np.zeros_like(gt)
                probability = (0.1 + 0.8 * prediction).astype(np.float32)
                logit = np.log(probability / (1 - probability)).astype(np.float32)
                image = (30 + xx / 3 + gt * 75).clip(0, 255).astype(np.uint8)
                np.savez_compressed(pdir / f"{sid}.npz", probability=probability, logit=logit,
                                    image=image, target=gt, threshold=np.array(0.5), sample_id=np.array(sid))
                row = {"id": sid, **image_metrics(prediction, gt), "gt_area_fraction": gt.mean(),
                       "gt_pixels": int(gt.sum()), "hd95_defined": bool(i),
                       "tumor_type": "glioma", "plane": "axial", "size_group": "synthetic"}
                rows.append(row)
            filename = "test_per_image_metrics.csv" if split == "test" else "final_validation_per_image.csv"
            save_csv(run / "Metrics" / filename, pd.DataFrame(rows))
        history = []
        for epoch in range(1, 6):
            row = {"epoch": epoch, "learning_rate": 0.01 * (1 - (epoch - 1) / 200)**0.9,
                   "epoch_seconds": 1 + epoch * 0.01, "peak_allocated_gib": 0,
                   "grad_norm_mean": 1 / epoch}
            for prefix in ("train", "val"):
                for key in ("dice", "iou", "precision", "recall"):
                    row[prefix + "_" + key] = 0.2 + epoch * 0.1
                for key in ("loss", "bce", "dice_loss"):
                    row[prefix + "_" + key] = 0.8 / epoch
            history.append(row)
        save_csv(run / "Metrics" / "history.csv", pd.DataFrame(history))
        df = pd.DataFrame(rows)
        summary = {"synthetic_validation_only": True, "seed": seed, "best_epoch": 5,
                   "run_identity": "SYNTHETIC_TEST_ONLY", "peak_vram_gib": 0,
                   "training_time_seconds": 1, "forward_images_per_second": 1}
        for metric in ("dice", "iou", "precision", "recall", "hd95_pixels"):
            summary["test_" + metric] = float(df[metric].mean())
        save_json(run / "Metrics" / "final_summary.json", summary)
        subprocess.run([sys.executable, str(ROOT / "make_figures.py"), "--output-root", str(output),
                        "--seed", str(seed)], check=True)
    subprocess.run([sys.executable, str(ROOT / "make_figures.py"), "--output-root", str(output),
                    "--aggregate"], check=True)
    pngs, pdfs = list(output.rglob("*.png")), list(output.rglob("*.pdf"))
    assert len(pngs) == len(pdfs) and len(pngs) > 60
    for path in pngs:
        with Image.open(path) as img:
            img.verify()
    save_json(output / "figure_smoke_report.json", {"synthetic_only": True,
              "png_count": len(pngs), "pdf_count": len(pdfs), "all_pngs_decode": True})
    print(json.dumps({"png_count": len(pngs), "pdf_count": len(pdfs), "synthetic_only": True}))


if __name__ == "__main__":
    main()
