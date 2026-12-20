# Brain tumor classification and segmentation in MRI

**Andreas Stamatopoulos** · Diploma thesis, School of Mechanical Engineering, National Technical University of Athens · 2026

Supervised by Ioannis Kalogeris

[Results](#what-the-benchmark-shows) · [Hybrid architecture](docs/architecture.md) · [Reproduce the experiments](docs/reproduction.md) · [Data and limitations](docs/evidence.md)

How much segmentation accuracy do you give up for a faster model? On BRISC, ResNet34-U-Net processed **544 images/s** against **266 images/s** for Swin-Unet, with a difference of **0.0071 Dice**. These are GPU-only forward passes on the same NVIDIA L4. Two comparable timing runs were available for ResNet34-U-Net and three for Swin-Unet.

I compared six classifiers and seven segmentation baselines across three seeds, then designed a hybrid segmentation model and tested two loss functions in six paired runs. The 45 training runs cover CNNs, Transformers and visual state-space models.

![Per-seed test accuracy for six classifiers and Dice for seven segmentation models](docs/benchmark.svg)

## What the benchmark shows

| Task | Highest mean score | Supporting metric | Official test set |
| --- | --- | --- | --- |
| Four-class classification | Swin-Tiny · **99.47%** accuracy ± 0.25 pp | 0.9950 macro F1 | 1,000 images |
| Binary segmentation | Swin-Unet · **0.8633** Dice ± 0.0020 | 6.03 px HD95 | 860 image–mask pairs |

**Scope.** The same official test sets were reused for all three seeds. In each task, seven test images had byte-identical copies in the official training partition. Reliable patient identifiers were unavailable. The scores describe this image-level benchmark and may overestimate performance on new patients. [Read the audit](docs/evidence.md).

Swin-Unet achieved a mean Dice of 0.9411 for meningiomas and 0.7554 for gliomas. In one small glioma example, all seven baselines missed the annotated region entirely. The overall mean hides that failure.

## My contribution — a hybrid model and a paired loss experiment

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
python -m unittest discover -s tests -v
```

To regenerate the figure, run `python analysis/report.py --figure`. To inspect a training command without loading weights, run `python run.py swin_unet --seed 100 --dry-run`.

| Directory | Contents |
| --- | --- |
| [classification](classification) | Four PyTorch training scripts and two single-GPU Kaggle notebooks |
| [segmentation](segmentation) | Seven binary segmentation baselines |
| [hybrid](hybrid) | Paired experiments, numerical tests, checkpoint checks and figure generation |
| [data](data) | Split indices and a manifest builder for a local copy of BRISC |
| [results](results) · [analysis](analysis) | Per-seed metrics, the report generator and a duplicate-image audit |
| [docs](docs) | Experimental protocol, architecture, provenance and limitations |

**Research use only.** This repository excludes MRI files, masks, trained weights and machine-specific logs. The [training guide](docs/reproduction.md) explains how to use your own copy of [BRISC 2025](https://www.kaggle.com/datasets/briscdataset/brisc2025).

## Thesis

Andreas Stamatopoulos (2026). *Classification and Segmentation of Brain Tumors in MRI Using Modern Deep Learning Architectures*. Diploma thesis, National Technical University of Athens. [Sources and implementation notes](docs/evidence.md#sources).
