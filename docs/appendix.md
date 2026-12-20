# Appendix A · What changes after excluding duplicate images?

[Overview](../README.md) · [Original results](evidence.md) · [Reproduce the tables](#reproduce-the-tables) · [Future work](#future-work)

**The ranking stayed the same across all nine segmentation configurations.** Swin-Unet retained first place, with mean Dice falling from 0.86328 to 0.86268. The largest absolute change for any configuration was 0.000704.

This post-thesis analysis follows up on Section 6.2 (p. 235). The [original benchmark](../README.md#benchmark-results) still reports the official test sets. The analysis below covers segmentation only.

## Which images were excluded?

Seven of the 860 test JPGs also appeared byte for byte among the 3,933 official training JPGs. I compared SHA-256 digests before the internal training and validation split. All seven matches were excluded from scoring for every seed, including cases assigned to validation. Each run therefore uses the same 853 retained slices.

I reused the saved predictions' per-image scores. All models, thresholds, checkpoints and training sets stayed fixed. No source files were removed. The comparison measures how much the seven entries contribute to the reported means. It cannot tell us what retraining would have changed.

## Mean Dice before and after exclusion

| Configuration | All 860 | Retained 853 | Change |
|---|---:|---:|---:|
| Swin-Unet | 0.863283 | 0.862681 | -0.000603 |
| TransUNet | 0.859107 | 0.858434 | -0.000673 |
| U-Net | 0.857526 | 0.856851 | -0.000675 |
| Hybrid B | 0.856356 | 0.855706 | -0.000649 |
| ResNet34-U-Net | 0.856204 | 0.855500 | -0.000704 |
| Hybrid A | 0.855182 | 0.854514 | -0.000668 |
| LeViT-UNet-192 | 0.853296 | 0.852621 | -0.000675 |
| U-Mamba_Bot | 0.851496 | 0.850892 | -0.000604 |
| Segmenter | 0.802674 | 0.801996 | -0.000677 |

Each entry averages per-slice Dice within each run and then gives equal weight to seeds 42, 100 and 2026. Change is the retained mean minus the full mean, calculated before rounding. Six decimals make small differences visible. They do not measure statistical certainty.

## Did the hybrid comparison change?

| Seed | B − A on 860 | B − A on 853 |
|---|---:|---:|
| 42 | +0.000412 | +0.000407 |
| 100 | +0.001576 | +0.001587 |
| 2026 | +0.001533 | +0.001582 |

After exclusion, Hybrid B gained about **0.00119 Dice** over A on average. The gain remained positive for each seed. The two objectives also differ in regional loss weights, so this comparison cannot isolate the contribution of the distance term. The original timing measurements show that B took about 24.5% longer to train.

## Where did Swin-Unet still fail?

On the 853 retained slices, Swin-Unet missed the entire reference region in all three runs on **6 of 125 small masks (4.8%)** and **5 of 728 larger masks (0.69%)**. A complete miss means zero intersection, including predictions in the wrong location.

| Reference area | Slices | Mean Dice | Zero overlap, by seed | All three miss |
|---|---:|---:|---:|---:|
| ≤ 0.5% | 125 | 0.7568 | 7 / 6 / 7 | 6 |
| > 0.5% | 728 | 0.8809 | 6 / 7 / 8 | 5 |

The cutoff uses the reference mask on the 224 × 224 evaluation grid. At most 250 foreground pixels fall in the smaller group. Seed counts follow the order 42, 100, 2026. The last column counts distinct slices with zero overlap across all three seeds. The [glioma example](evidence.md#segmentation-examples) illustrates why the location of the prediction matters.

This exploratory comparison measures two-dimensional area on a resized slice. It cannot establish physical tumor volume or separate the effects of tumor type, plane and contrast. Repeated predictions on one slice are correlated. The dataset lacks reliable patient identifiers, and exact file matching cannot detect related slices or re-encoded copies. Generalization to unseen patients remains open.

## Reproduce the tables

From the repository root, with Python 3.12 and no additional packages, run

```bash
python -X utf8 analysis/sensitivity.py
python -m unittest discover -s tests -v
```

The [score matrix](../results/slice_dice.csv) contains one row per test slice. Position is one-based in sorted JPG filename order. The shared flag records a match in the official training partition. Reference area equals true positives plus false negatives. The remaining columns contain the Dice scores from 27 archived runs, rounded to ten decimal places. The export matched each run by image stem and checked reference area across runs.

The [script](../analysis/sensitivity.py) checks all 27 original means against the [baseline](../results/segmentation.json) and [hybrid](../results/hybrid.csv) summaries before filtering. The tests compare the rendered tables to this appendix. To independently check the overlap flags, supply the original [BRISC release](reproduction.md#3-prepare-brisc).

```bash
python -X utf8 analysis/sensitivity.py --data data/brisc2025
```

## Future work

1. **Reduce complete misses on small masks.** Compare Swin-Unet at 224 and 448 pixels with a fixed training budget. Define area groups on a common reference grid. Track repeated misses, overall Dice, false positives and peak GPU memory. Choose settings on validation data and evaluate once on a fresh holdout.
2. **Isolate the loss change.** Add a control with 0.45 BCE and 0.45 soft Dice, without the distance term. Keep initialization and augmentations matched. Report paired Dice, HD95 on jointly defined cases, empty predictions and training time.
3. **Test which components earn their cost.** Remove SS2D, shifted-window blocks and deep cross-attention one at a time. Compare each variant with the same encoder and training schedule.
4. **Evaluate on new patients.** Use a cohort with patient identifiers, group all scans from a patient together and reserve a second site for external evaluation. Define compatible labels and MRI sequences before examining the results. Estimate uncertainty by resampling patients.
