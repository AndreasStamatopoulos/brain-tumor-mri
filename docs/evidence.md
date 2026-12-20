# Evidence and limitations

[Overview](../README.md) · [Training guide](reproduction.md)

## Scores by seed

![Classification accuracy and segmentation Dice for all 13 baselines. Swin-Tiny and Swin-Unet lead their respective tasks on every seed.](benchmark.svg)

Swin-Tiny and Swin-Unet led their tasks in each of the three runs. The order below first place varied. For example, TransUNet ranked fifth for seed 42 and second for both other seeds. Shading encodes rank, so the numbers show how far apart the models were.

[Classification scores](../results/classification.csv) · [Segmentation scores](../results/segmentation.json) · [Rebuild the figure](../analysis/report.py)

## Segmentation examples

![Three Hybrid B test cases with correct tumor pixels, missed tumor and false positives overlaid on MRI](hybrid-cases.png)

These three cases illustrate the range of outcomes for **Hybrid B, seed 42**. The first appeared in thesis Figure 4.19 as a baseline example. The other two appeared in Figure 5.4. All three overlays here use Hybrid B predictions. The colors compare the predicted and reference masks on the 224 × 224 evaluation grid.

| BRISC test ID | Tumor type | Correct tumor pixels | Missed tumor pixels | False positives | Dice |
| --- | --- | ---: | ---: | ---: | ---: |
| 00304 | Meningioma | 5,326 | 84 | 67 | 0.986 |
| 00855 | Pituitary tumor | 287 | 10 | 107 | 0.831 |
| 00001 | Glioma | 0 | 222 | 960 | 0.000 |

The scores use twice the correctly segmented tumor area divided by the sum of the predicted and annotated areas. The three examples are illustrative. The benchmark averages all 860 test pairs. Source images and annotations come from [BRISC, Fateh et al.](https://www.kaggle.com/datasets/briscdataset/brisc2025).

## Study design

The BRISC benchmark contains 2D contrast-enhanced T1-weighted MRI slices. Classification predicts glioma, meningioma, pituitary tumor or no tumor. Segmentation predicts a binary foreground mask on tumor-bearing images. Both tasks use 224 × 224 inputs.

| Setting | Classification | Segmentation |
| --- | --- | --- |
| Train / validation / official test | 4,000 / 1,000 / 1,000 | 3,147 / 786 / 860 |
| Optimizer | AdamW, initial LR 0.0001 | Nesterov SGD, initial LR 0.01 |
| Schedule | Cosine annealing | Polynomial decay, power 0.9 |
| Batch size / maximum epochs | 32 / 100 | 24 / 200 |
| Early stopping | Patience 15 | Patience 30, minimum 50 epochs |
| Checkpoint selection | Validation macro F1 | Validation mean Dice |

Each model used seeds 42, 100 and 2026. Means give equal weight to seeds. Error estimates use the sample standard deviation over three runs. A change of seed affects initialization, training and the internal split. The estimates are descriptive and do not establish statistical significance. The official test images repeat across seeds.

## Audit of the official split

[Appendix A](appendix.md) recomputes segmentation Dice after excluding the seven shared test images, examines repeated misses on small masks and outlines follow-up experiments.

SHA-256 comparisons found seven distinct JPG hashes shared across the official training and test partitions of each task. Seven test files match nine training files per task. The two tasks draw on the same underlying collection. These counts must not be added as independent cases. Run [audit_data.py](../analysis/audit_data.py) against the original release to check the counts.

Segmentation kept identical image hashes together during the internal training–validation split. For seeds 42, 100 and 2026 the internal training set shared seven, four and three hashes with the official test set, respectively. The remaining shared hashes belonged to validation. Classification used a stratified image-level split.

The original benchmark retained the released test sets. Duplicate exposure can inflate estimates. Checksums cannot establish patient identity or detect all near-duplicates. Patient-grouped splits and external validation would be needed to assess generalization. These experiments do not establish clinical utility.

## Reading the results

- [Classification](../results/classification.csv) contains 18 runs. Accuracy is a fraction. The Swin-Tiny runs made 8, 5 and 3 errors on the same 1,000 images. The Vim-Small seed 42 and VMamba-Tiny seed 100 entries use recovered summaries. Classification values were checked against thesis Table 3.8.
- [Segmentation](../results/segmentation.json) contains 21 runs. Mean Dice, IoU, precision, recall and HD95 were checked against the archived per-image test CSVs. The three tumor-specific fields are mean Dice by type. HD95 is measured in pixels at the evaluation resolution and averaged over defined cases. Check `hd95_valid` and `empty_prediction` alongside it.
- GPU-only forward throughput excludes loading and preprocessing. For U-Net and ResNet34-U-Net the recovered seed 42 summaries contained a different timing measure. The corresponding `images_s` values are null and excluded. Model size, pretraining and optimization differ across architectures.
- [Hybrid A/B](../results/hybrid.csv) gives a matched pair for each seed and metric. Positive B minus A favors B for Dice, while negative favors B for HD95. The loss change also reduces the regional weights. The paired experiment cannot isolate the effect of the boundary term alone.

## What changed for this release

The four local classifiers are adapted from the archived scripts. The two Kaggle notebooks are cleaned training templates with saved cell outputs removed. Seven baseline runners consolidate per-seed scripts using the seed 100 snapshots as the common starting point. The original seed 42 scripts differed for several models. The launcher exposes paths and seeds while preserving the original metric tables separately.

Hybrid B now verifies a freshly reproduced A run against its saved local preflight records and this release's source hashes. The original workflow expected the historical VM run. The split builder reconstructs the original ordered manifests from local data. The result tables describe the thesis runs. The portable training launchers have not been independently retrained end to end.

## Sources

- A. Fateh, Y. Rezvani, S. Moayedi, S. Rezvani, F. Fateh, M. Fateh and V. Abolghasemi. [BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification](https://doi.org/10.1038/s41597-026-06753-y). *Scientific Data* 13, 361 (2026). The figures use resized [BRISC 2025 images and annotations](https://www.kaggle.com/datasets/briscdataset/brisc2025) with labels and prediction overlays added for this study.
- Model references and implementations include [torchvision](https://github.com/pytorch/vision), [timm](https://github.com/huggingface/pytorch-image-models), [Vim](https://github.com/hustvl/Vim), [VMamba](https://github.com/MzeroMiko/VMamba), [LeViT](https://github.com/facebookresearch/LeViT), [Segmenter](https://github.com/rstrudel/segmenter), [Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet), [TransUNet](https://github.com/Beckschen/TransUNet) and [U-Mamba](https://github.com/bowang-lab/U-Mamba). The thesis uses adaptations described in the training scripts.
- The signed-distance convention follows [Kervadec et al., Boundary loss](https://github.com/LIVIAETS/boundary-loss). The [hybrid design notes](architecture.md) document the implementation choices.

The [NLM dataset catalogue](https://datasetcatalog.nlm.nih.gov/dataset?q=0002383468) lists BRISC 2025 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). External code and weights retain their respective terms.
