# Reproducing the experiments

[Overview](../README.md) · [Evidence and limitations](evidence.md) · [Architecture](architecture.md)

## 1. Inspect the saved results

Run `python analysis/report.py` from the repository root. It recomputes means, sample standard deviations and paired differences without training. `python -m unittest discover -s tests -v` checks the saved metrics, split indices, launcher, notebooks, model pairing and chart.

## 2. Prepare a training environment

The training code uses Python, PyTorch and torchvision. The local CPU checks used Python 3.12.10, torch 2.5.1+cu121 and torchvision 0.20.1+cu121. The [requirements](../requirements.txt) describe the training dependencies. They are not a lockfile from the original VM. Choose a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with your GPU.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# In Windows PowerShell use .venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements.txt
python run.py --help
```

The original segmentation runs and four CNN/Transformer classifiers used an NVIDIA L4. The two state-space classifiers used a T4 on Kaggle. GPU runtimes across the two platforms cannot be compared directly. Several models download pretrained weights on first use. Full training needs a compatible GPU and substantial local storage.

## 3. Prepare BRISC

Download the [BRISC 2025 release](https://www.kaggle.com/datasets/briscdataset/brisc2025) separately. Pass the folder containing both task directories as `--data`, or place it at `data/brisc2025`. Keep the original filenames and bytes.

| Expected path below the data root | Contents |
| --- | --- |
| `classification_task/{train,test}/{glioma,meningioma,no_tumor,pituitary}/` | JPG files, 5,000 train and 1,000 test |
| `segmentation_task/{train,test}/images/` | JPG files, 3,933 train and 860 test |
| `segmentation_task/{train,test}/masks/` | Corresponding PNG files with matching stems |

```bash
python analysis/audit_data.py --data data/brisc2025
python data/prepare.py --data data/brisc2025
```

The builder uses zero-based validation indices in sorted filename order. It reconstructs the nine ordered reference manifests, checks their SHA-256 digests and creates the three machine-specific split CSVs under `runs/`. The manifests preserve the original training image hashes and the test filenames. The hybrid loader additionally fingerprints the local images and masks. If the dataset location changes, preserve existing outputs and work from a fresh checkout.

## 4. Train one model and seed at a time

```bash
python run.py swin_tiny --seed 42
python run.py swin_unet --seed 42
python run.py hybrid_a --seed 42 --stage preflight
python run.py hybrid_a --seed 42
python run.py hybrid_b --seed 42
```

Use the same commands with `--seed 100` and `--seed 2026`. For an external dataset add `--data "path/to/brisc2025"` to each command. Segmentation runs prepare and verify their own splits. Training writes to the ignored `runs/` directory. Classification refuses to overwrite an existing run. Preserve existing runs before repeating a baseline.

| Task | Launcher names |
| --- | --- |
| Classification | `resnet50`, `densenet201`, `vit_small`, `swin_tiny` |
| Segmentation | `u_net`, `resnet34_u_net`, `levit_unet_192`, `segmenter`, `swin_unet`, `u_mamba_bot`, `transunet` |
| Paired segmentation | `hybrid_a`, `hybrid_b` |

For each seed, finish A before starting B. B checks the A run identity, source hashes, protocol, environment, split fingerprint and initial checkpoint. B restores the initial model and RNG state, then starts a new optimizer. It does not fine-tune A's best checkpoint. Keep the A outputs. Re-run a hybrid command to resume an interrupted run. After all three seeds, use `python run.py hybrid_b --stage aggregate` for the local comparison.

The A and B directories preserve independent launchers and source snapshots. Shared model code must remain byte-identical. The source manifest in B records the version of A in this release. Changes to A require reviewing the pairing assumptions before updating that manifest.

### Kaggle classifiers

Open [Vim-Small](../classification/vim_small.ipynb) or [VMamba-Tiny](../classification/vmamba_tiny.ipynb) in a fresh Kaggle session with BRISC attached, Internet access and one visible T4. Set `SEED` in the first code cell, then run the notebook in order. Save the output archive and use a fresh session for the next seed. The setup installs extra packages and checks the selective-scan CUDA extension. CUDA, Triton and mamba-ssm compatibility depends on the Kaggle image. Upstream Python source URLs are pinned in this release. Pretrained weights are downloaded separately.

## 5. Exercise the hybrid implementations on CPU

Run the suites in separate Python processes because each experiment imports its own local modules.

```bash
python -m unittest discover -s hybrid/a/tests -v
python -m unittest discover -s hybrid/b/tests -v
```

Tests cover four scan directions, numerical gradients, encoder initialization, model output shape, synthetic training, checkpoint recovery and signed distances. Each suite skips one manifest check until the local data preparation step has run. Synthetic scores only verify code behavior.
