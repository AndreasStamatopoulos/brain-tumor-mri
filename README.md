# Brain tumor classification and segmentation in MRI

**Andreas Stamatopoulos** · Diploma thesis, National Technical University of Athens · 2026

School of Mechanical Engineering · Supervisor: Ioannis Kalogeris

I compared six classifiers and seven segmentation models on BRISC, then built a hybrid network to test whether a boundary-aware loss improves tumor delineation. The study covers 45 training runs across three seeds.

![Hybrid B segmentation on three BRISC test slices. Dice was 0.986 for a meningioma, 0.831 for a pituitary tumor and zero for a glioma.](docs/hybrid-cases.png)

*Hybrid B, seed 42. On the right, the prediction in pink misses the entire annotated glioma in amber. These are [three selected examples](docs/evidence.md#segmentation-examples) from the BRISC test set.*

[All 13 baselines](docs/evidence.md#scores-by-seed) · [Architecture diagram](docs/architecture.md) · [Training guide](docs/reproduction.md) · [Appendix A](docs/appendix.md)

## Benchmark results

| Task | Highest mean score | Supporting metric | Official test set |
| --- | --- | --- | --- |
| Four-class classification | Swin-Tiny · **99.47%** accuracy ± 0.25 pp | 0.9950 macro F1 | 1,000 images |
| Binary segmentation | Swin-Unet · **0.8633** Dice ± 0.0020 | 6.03 px HD95 | 860 image–mask pairs |

**Evaluation limits.** The same official test sets were reused for all three seeds. In each task, seven test images had byte-identical copies in the official training partition. Reliable patient identifiers were unavailable. The scores describe this image-level benchmark and may overestimate performance on new patients. [Read the audit](docs/evidence.md).

**Post-thesis analysis.** Excluding the seven matches from segmentation scoring left the ranking of all nine configurations unchanged. Swin-Unet scored **0.86268 Dice on 853 slices**. It missed the entire annotated region in all three runs on 6 of 125 small masks and 5 of 728 larger masks. [Appendix A covers duplicate exclusion, mask size and future work](docs/appendix.md).

ResNet34-U-Net processed **544 images/s** on the NVIDIA L4 versus **266 images/s** for Swin-Unet, with a decrease of **0.0071 Dice**. These GPU-only forward rates average two comparable timings for ResNet34-U-Net and three for Swin-Unet.

## Hybrid architecture and paired loss experiment

The [PyTorch model](hybrid/a/hybrid_model.py) combines a pretrained ResNet-34 encoder, shifted-window attention at two scales, a four-direction selective scan at 14 × 14 and cross-attention on the deepest skip connection. It has **27,532,121 trainable parameters**. The [architecture notes](docs/architecture.md) trace tensor dimensions and the scan recurrence.

I kept the architecture, data split and initial weights matched within each seed. Experiment B used a fresh optimizer and introduced a signed-distance term while changing the other loss weights.

| Objective | Mean Dice ↑ | Mean HD95 ↓ | Mean precision ↑ | Mean recall ↑ |
| --- | ---: | ---: | ---: | ---: |
| [A](hybrid/a) · 50% BCE + 50% soft Dice | 0.85518 | 7.18 px | 0.86267 | 0.87811 |
| [B](hybrid/b) · 45% BCE + 45% soft Dice + 10% boundary loss | 0.85636 | 7.09 px | 0.86767 | 0.87643 |

B improved Dice for every seed, by **0.00117 on average**. Boundary error fell for two seeds and rose for one. Recall decreased slightly on average. Swin-Unet retained the highest mean Dice. The [paired results](results/hybrid.csv) show why the choice of metric matters.

## Explore the results in under a minute

With Python 3.12, run the following from the repository root. These commands use the standard library and the included measurements.

```bash
git clone https://github.com/AndreasStamatopoulos/brain-tumor-mri.git
cd brain-tumor-mri
python analysis/report.py
python -X utf8 analysis/sensitivity.py
python -m unittest discover -s tests -v
```

To regenerate the [per-seed comparison](docs/evidence.md#scores-by-seed), run `python analysis/report.py --figure`. To inspect a training command without loading weights, run `python run.py swin_unet --seed 100 --dry-run`.

| Directory | Contents |
| --- | --- |
| [classification](classification) | Four PyTorch training scripts and two single-GPU Kaggle notebooks |
| [segmentation](segmentation) | Seven binary segmentation baselines |
| [hybrid](hybrid) | Paired experiments, numerical tests, checkpoint checks and figure generation |
| [data](data) | Split indices and a manifest builder for a local copy of BRISC |
| [results](results) · [analysis](analysis) | Per-seed metrics, the report generator and a duplicate-image audit |
| [docs](docs) | Experimental protocol, architecture, provenance and limitations |

**Research use only.** The figures show selected examples from BRISC. The dataset, individual masks, trained weights and machine-specific logs are excluded. The [training guide](docs/reproduction.md) explains how to use your own copy of [BRISC 2025](https://www.kaggle.com/datasets/briscdataset/brisc2025).

## Thesis

Andreas Stamatopoulos (2026). *Classification and Segmentation of Brain Tumors in MRI Using Modern Deep Learning Architectures*. Diploma thesis, National Technical University of Athens. [Sources and implementation notes](docs/evidence.md#sources).
