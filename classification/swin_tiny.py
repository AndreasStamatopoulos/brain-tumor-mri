# -*- coding: utf-8 -*-
"""
BRISC Brain Tumor MRI Classification - Swin-Tiny

Model:
    Swin Transformer Tiny with ImageNet-1K pretrained weights
    torchvision model: swin_t

Input:
    224 x 224 grayscale MRI images repeated to 3 channels

Training:
    Loss: CrossEntropyLoss
    Optimizer: AdamW
    Learning rate: 1e-4
    Weight decay: 1e-4
    Scheduler: CosineAnnealingLR
    Maximum epochs: 100
    Early stopping patience: 15
    Batch size: 32
    Precision: full precision training, no AMP

Outputs:
    best checkpoint
    training history CSV
    loss curve
    accuracy curve
    confusion matrix
    classification report
    final summary
    parameter count
    GMACs per image
    inference time per image
    total training time
"""

# ============================================================
# 0) IMPORTS
# ============================================================

import os
import time
import random
import json
import csv

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torchvision.models import swin_t, Swin_T_Weights
from torch.utils.data import DataLoader, Subset

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support
)

from thop import profile


# ============================================================
# 1) CONFIGURATION
# ============================================================

SEED = int(os.environ.get("BRISC_SEED", "42"))

BRISC_ROOT = os.environ.get("BRISC_ROOT", "data/brisc2025")
CLASSIFICATION_ROOT = os.path.join(BRISC_ROOT, "classification_task")

TRAIN_DIR = os.path.join(CLASSIFICATION_ROOT, "train")
TEST_DIR = os.path.join(CLASSIFICATION_ROOT, "test")

OUTPUT_DIR = os.path.join("runs", "classification", "swin_tiny", f"seed_{SEED}")
os.makedirs(OUTPUT_DIR, exist_ok=False)

MODEL_NAME = "Swin-Tiny"
TORCHVISION_WEIGHTS = "Swin_T_Weights.IMAGENET1K_V1"

IMG_SIZE = 224
BATCH_SIZE = 32

NUM_EPOCHS = 100
PATIENCE = 15

LR = 1e-4
WEIGHT_DECAY = 1e-4
VAL_RATIO = 0.20

USE_HORIZONTAL_FLIP = False
USE_INTENSITY_AUG = True

NUM_WORKERS = 0

BEST_CKPT_PATH = os.path.join(OUTPUT_DIR, "best_checkpoint.pth")


# ============================================================
# 2) REPRODUCIBILITY AND DEVICE
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("DEVICE INFORMATION")
print("=" * 70)
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
    torch.backends.cudnn.benchmark = True
else:
    print("CUDA is not available. Training will run on CPU.")


# ============================================================
# 3) CHECK DATASET PATHS
# ============================================================

print("\n" + "=" * 70)
print("DATASET PATHS")
print("=" * 70)
print("BRISC root:", BRISC_ROOT)
print("Train directory:", TRAIN_DIR)
print("Test directory:", TEST_DIR)
print("Output directory:", OUTPUT_DIR)

if not os.path.isdir(TRAIN_DIR):
    raise FileNotFoundError("Train directory not found: " + TRAIN_DIR)

if not os.path.isdir(TEST_DIR):
    raise FileNotFoundError("Test directory not found: " + TEST_DIR)


# ============================================================
# 4) IMAGE TRANSFORMS
# ============================================================

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

train_transform_list = [
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),

    # Light medical augmentation
    transforms.RandomRotation(degrees=5),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.03, 0.03),
        scale=(0.98, 1.02)
    ),
]

if USE_HORIZONTAL_FLIP:
    train_transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

if USE_INTENSITY_AUG:
    train_transform_list.append(
        transforms.ColorJitter(brightness=0.05, contrast=0.05)
    )

train_transform_list.extend([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

train_transform = transforms.Compose(train_transform_list)

eval_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])


# ============================================================
# 5) LOAD DATASETS
# ============================================================

full_train_with_aug = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
full_train_no_aug = datasets.ImageFolder(TRAIN_DIR, transform=eval_transform)
test_dataset = datasets.ImageFolder(TEST_DIR, transform=eval_transform)

classes = full_train_with_aug.classes
class_to_idx = full_train_with_aug.class_to_idx
num_classes = len(classes)

print("\n" + "=" * 70)
print("DATASET INFORMATION")
print("=" * 70)
print("Classes:", classes)
print("Class to index:", class_to_idx)
print("Full training images:", len(full_train_with_aug))
print("Official test images:", len(test_dataset))

if num_classes != 4:
    print("Warning: expected 4 classes, but found:", num_classes)


# ============================================================
# 6) TRAIN / VALIDATION SPLIT
# ============================================================

targets = np.array(full_train_with_aug.targets)
all_indices = np.arange(len(targets))

train_idx, val_idx = train_test_split(
    all_indices,
    test_size=VAL_RATIO,
    random_state=SEED,
    stratify=targets
)

train_dataset = Subset(full_train_with_aug, train_idx)
val_dataset = Subset(full_train_no_aug, val_idx)

print("\nSplit sizes:")
print("Training subset:", len(train_dataset))
print("Validation subset:", len(val_dataset))
print("Official test set:", len(test_dataset))


# ============================================================
# 7) DATA LOADERS
# ============================================================

pin_memory = True if device.type == "cuda" else False

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory
)


# ============================================================
# 8) MODEL
# ============================================================

print("\n" + "=" * 70)
print("MODEL")
print("=" * 70)

weights = Swin_T_Weights.IMAGENET1K_V1
model = swin_t(weights=weights)

in_features = model.head.in_features
model.head = nn.Linear(in_features, num_classes)

for parameter in model.parameters():
    parameter.requires_grad = True

model = model.to(device)

print("Model:", MODEL_NAME)
print("TorchVision weights:", TORCHVISION_WEIGHTS)
print("Weights: ImageNet-1K pretrained")
print("Classifier input features:", in_features)
print("Number of output classes:", num_classes)
print("Model device:", next(model.parameters()).device)


# ============================================================
# 9) PARAMETER COUNT
# ============================================================

def count_parameters(model):
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total_params, trainable_params


total_params, trainable_params = count_parameters(model)

print("\nParameter Count")
print("Total parameters:", f"{total_params:,}")
print("Trainable parameters:", f"{trainable_params:,}")


# ============================================================
# 10) GMAC ESTIMATION WITH THOP
# ============================================================

def estimate_gmacs_with_thop(model, input_size=(1, 3, 224, 224)):
    """
    Estimates the number of multiply-accumulate operations (MACs)
    using THOP. The result is reported as GMACs per image.
    For attention-based models, this should be interpreted as an
    approximate implementation-dependent estimate.
    """

    model.eval()
    dummy_input = torch.randn(input_size).to(device)

    try:
        macs, thop_params = profile(
            model,
            inputs=(dummy_input,),
            verbose=False
        )

        gmacs = macs / 1e9
        return gmacs, int(thop_params)

    except Exception as error:
        print("\nWarning: THOP profiling failed.")
        print("Reason:", str(error))
        print("GMACs will be saved as None.")
        return None, total_params


gmacs_per_image, thop_params = estimate_gmacs_with_thop(
    model,
    input_size=(1, 3, IMG_SIZE, IMG_SIZE)
)

print("\nComputational Cost")
if gmacs_per_image is not None:
    print(f"Approximate GMACs per image: {gmacs_per_image:.3f}")
else:
    print("Approximate GMACs per image: None")
print("THOP parameter count:", f"{thop_params:,}")


# ============================================================
# 11) LOSS, OPTIMIZER, SCHEDULER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=NUM_EPOCHS,
    eta_min=1e-6
)

print("\nTraining Setup")
print("Loss: CrossEntropyLoss")
print("Optimizer: AdamW")
print("Learning rate:", LR)
print("Weight decay:", WEIGHT_DECAY)
print("Scheduler: CosineAnnealingLR")
print("Maximum epochs:", NUM_EPOCHS)
print("Early stopping patience:", PATIENCE)
print("Batch size:", BATCH_SIZE)
print("Training precision: full precision")


# ============================================================
# 12) TRAINING AND EVALUATION FUNCTIONS
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size

        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    total = 0

    all_labels = []
    all_predictions = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total += batch_size

        all_labels.append(labels.cpu().numpy())
        all_predictions.append(predictions.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_predictions)

    epoch_loss = running_loss / total
    accuracy = accuracy_score(y_true, y_pred)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    metrics = {
        "loss": epoch_loss,
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted
    }

    return metrics, y_true, y_pred


# ============================================================
# 13) TRAINING LOOP
# ============================================================

history = {
    "epoch": [],
    "lr": [],
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": [],
    "val_precision_macro": [],
    "val_recall_macro": [],
    "val_f1_macro": [],
    "val_f1_weighted": []
}

best_val_f1 = -1.0
best_epoch = 0
patience_counter = 0

training_start_time = time.time()

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

for epoch in range(1, NUM_EPOCHS + 1):

    epoch_start_time = time.time()

    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    val_metrics, _, _ = evaluate(
        model,
        val_loader,
        criterion,
        device
    )

    current_lr = optimizer.param_groups[0]["lr"]
    scheduler.step()

    history["epoch"].append(epoch)
    history["lr"].append(current_lr)
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_metrics["loss"])
    history["val_acc"].append(val_metrics["accuracy"])
    history["val_precision_macro"].append(val_metrics["precision_macro"])
    history["val_recall_macro"].append(val_metrics["recall_macro"])
    history["val_f1_macro"].append(val_metrics["f1_macro"])
    history["val_f1_weighted"].append(val_metrics["f1_weighted"])

    epoch_time = time.time() - epoch_start_time

    print(
        f"Epoch {epoch:03d}/{NUM_EPOCHS} | "
        f"LR {current_lr:.2e} | "
        f"Train Loss {train_loss:.4f} | "
        f"Train Acc {train_acc * 100:.2f}% | "
        f"Val Loss {val_metrics['loss']:.4f} | "
        f"Val Acc {val_metrics['accuracy'] * 100:.2f}% | "
        f"Val Macro F1 {val_metrics['f1_macro']:.6f} | "
        f"Time {epoch_time:.1f}s"
    )

    if val_metrics["f1_macro"] > best_val_f1:
        best_val_f1 = val_metrics["f1_macro"]
        best_epoch = epoch
        patience_counter = 0

        checkpoint = {
            "epoch": best_epoch,
            "model_name": MODEL_NAME,
            "torchvision_weights": TORCHVISION_WEIGHTS,
            "model_state_dict": model.state_dict(),
            "best_val_f1_macro": best_val_f1,
            "classes": classes,
            "class_to_idx": class_to_idx,
            "config": {
                "img_size": IMG_SIZE,
                "batch_size": BATCH_SIZE,
                "max_epochs": NUM_EPOCHS,
                "patience": PATIENCE,
                "learning_rate": LR,
                "weight_decay": WEIGHT_DECAY,
                "optimizer": "AdamW",
                "scheduler": "CosineAnnealingLR",
                "loss": "CrossEntropyLoss",
                "seed": SEED,
                "precision": "full precision",
                "pretrained_checkpoint": TORCHVISION_WEIGHTS,
                "augmentation": {
                    "rotation_degrees": 5,
                    "translation": "3%",
                    "scale": "0.98-1.02",
                    "horizontal_flip": USE_HORIZONTAL_FLIP,
                    "intensity_aug": USE_INTENSITY_AUG
                }
            }
        }

        torch.save(checkpoint, BEST_CKPT_PATH)
        print(f"  -> Best checkpoint saved. Best Val Macro F1: {best_val_f1:.6f}")

    else:
        patience_counter += 1
        print(f"  -> No improvement. Patience: {patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

total_training_time = time.time() - training_start_time

print("\n" + "=" * 70)
print("TRAINING FINISHED")
print("=" * 70)
print("Best epoch:", best_epoch)
print(f"Best validation Macro F1: {best_val_f1:.6f}")
print(f"Total training time: {total_training_time / 60:.2f} minutes")


# ============================================================
# 14) SAVE TRAINING HISTORY
# ============================================================

history_csv_path = os.path.join(OUTPUT_DIR, "training_history.csv")

with open(history_csv_path, mode="w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(history.keys())
    writer.writerows(zip(*history.values()))

print("\nTraining history saved to:", history_csv_path)


# ============================================================
# 15) PLOT TRAINING CURVES
# ============================================================

def rounded_axis_limit(actual_epochs, max_epochs):
    axis_limit = int(np.ceil(actual_epochs / 10.0) * 10)
    axis_limit = max(axis_limit, 20)
    axis_limit = min(axis_limit, max_epochs)
    return axis_limit


epochs_ran = history["epoch"]
actual_epochs = len(epochs_ran)
x_axis_max = rounded_axis_limit(actual_epochs, NUM_EPOCHS)

loss_curve_path = os.path.join(OUTPUT_DIR, "loss_curve.png")
accuracy_curve_path = os.path.join(OUTPUT_DIR, "accuracy_curve.png")

plt.figure(figsize=(8, 5))
plt.plot(epochs_ran, history["train_loss"], marker="o", label="Train Loss")
plt.plot(epochs_ran, history["val_loss"], marker="o", label="Validation Loss")
plt.axvline(best_epoch, linestyle="--", label=f"Best Epoch = {best_epoch}")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"{MODEL_NAME} Training and Validation Loss")
plt.xlim(1, x_axis_max)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(loss_curve_path, dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(
    epochs_ran,
    [value * 100 for value in history["train_acc"]],
    marker="o",
    label="Train Accuracy"
)
plt.plot(
    epochs_ran,
    [value * 100 for value in history["val_acc"]],
    marker="o",
    label="Validation Accuracy"
)
plt.axvline(best_epoch, linestyle="--", label=f"Best Epoch = {best_epoch}")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title(f"{MODEL_NAME} Training and Validation Accuracy")
plt.xlim(1, x_axis_max)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(accuracy_curve_path, dpi=300)
plt.close()

print("Loss curve saved to:", loss_curve_path)
print("Accuracy curve saved to:", accuracy_curve_path)


# ============================================================
# 16) LOAD BEST CHECKPOINT
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST CHECKPOINT")
print("=" * 70)

checkpoint = torch.load(BEST_CKPT_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)

print("Loaded checkpoint from epoch:", checkpoint["epoch"])


# ============================================================
# 17) FINAL TEST EVALUATION
# ============================================================

test_metrics, y_true, y_pred = evaluate(
    model,
    test_loader,
    criterion,
    device
)

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)
print("Model:", MODEL_NAME)
print(f"Test Loss: {test_metrics['loss']:.4f}")
print(f"Test Accuracy: {test_metrics['accuracy'] * 100:.2f}%")
print(f"Test Macro Precision: {test_metrics['precision_macro']:.6f}")
print(f"Test Macro Recall: {test_metrics['recall_macro']:.6f}")
print(f"Test Macro F1: {test_metrics['f1_macro']:.6f}")
print(f"Test Weighted Precision: {test_metrics['precision_weighted']:.6f}")
print(f"Test Weighted Recall: {test_metrics['recall_weighted']:.6f}")
print(f"Test Weighted F1: {test_metrics['f1_weighted']:.6f}")


# ============================================================
# 18) CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)

cm_csv_path = os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
np.savetxt(cm_csv_path, cm, delimiter=",", fmt="%d")

cm_png_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")

max_value = cm.max()
colorbar_max = int(np.ceil(max_value / 50.0) * 50)

plt.figure(figsize=(7, 6))

im = plt.imshow(
    cm,
    cmap="Blues",
    vmin=0,
    vmax=colorbar_max
)

plt.title(f"{MODEL_NAME} Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks(np.arange(num_classes), classes, rotation=45, ha="right")
plt.yticks(np.arange(num_classes), classes)

cbar = plt.colorbar(im)
cbar.set_ticks(np.arange(0, colorbar_max + 1, 50))

for i in range(num_classes):
    for j in range(num_classes):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="black"
        )

plt.tight_layout()
plt.savefig(cm_png_path, dpi=300)
plt.close()

print("Confusion matrix CSV saved to:", cm_csv_path)
print("Confusion matrix image saved to:", cm_png_path)


# ============================================================
# 19) CLASSIFICATION REPORT
# ============================================================

report_text = classification_report(
    y_true,
    y_pred,
    target_names=classes,
    digits=4,
    zero_division=0
)

print("\nClassification Report:")
print(report_text)

report_txt_path = os.path.join(OUTPUT_DIR, "classification_report.txt")

with open(report_txt_path, "w", encoding="utf-8") as file:
    file.write(report_text)

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=classes,
    output_dict=True,
    zero_division=0
)

report_json_path = os.path.join(OUTPUT_DIR, "classification_report.json")

with open(report_json_path, "w", encoding="utf-8") as file:
    json.dump(report_dict, file, indent=4)

print("Classification report saved to:", report_txt_path)
print("Classification report JSON saved to:", report_json_path)


# ============================================================
# 20) INFERENCE TIME
# ============================================================

@torch.no_grad()
def measure_inference_time(model, loader, device, warmup_batches=5, max_batches=30):
    model.eval()

    for batch_index, (images, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        _ = model(images)

        if batch_index + 1 >= warmup_batches:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()

    total_images = 0
    start_time = time.time()

    for batch_index, (images, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        _ = model(images)

        total_images += images.size(0)

        if batch_index + 1 >= max_batches:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_time = time.time() - start_time
    milliseconds_per_image = (elapsed_time / total_images) * 1000.0

    return milliseconds_per_image, total_images, elapsed_time


inference_ms_per_image, measured_images, measured_inference_time = measure_inference_time(
    model,
    test_loader,
    device
)

print("\n" + "=" * 70)
print("INFERENCE TIME")
print("=" * 70)
print("Measured images:", measured_images)
print(f"Total measured inference time: {measured_inference_time:.4f} seconds")
print(f"Inference time per image: {inference_ms_per_image:.4f} ms/image")


# ============================================================
# 21) SAVE FINAL SUMMARY
# ============================================================

summary = {
    "model": MODEL_NAME,
    "torchvision_weights": TORCHVISION_WEIGHTS,
    "weights": "ImageNet-1K pretrained",
    "classes": classes,
    "class_to_idx": class_to_idx,
    "num_classes": num_classes,

    "train_size": len(train_dataset),
    "val_size": len(val_dataset),
    "test_size": len(test_dataset),

    "best_epoch": best_epoch,
    "best_val_macro_f1": best_val_f1,
    "actual_epochs_ran": actual_epochs,
    "max_epochs": NUM_EPOCHS,
    "early_stopping_patience": PATIENCE,

    "test_loss": test_metrics["loss"],
    "test_accuracy": test_metrics["accuracy"],
    "test_precision_macro": test_metrics["precision_macro"],
    "test_recall_macro": test_metrics["recall_macro"],
    "test_f1_macro": test_metrics["f1_macro"],
    "test_precision_weighted": test_metrics["precision_weighted"],
    "test_recall_weighted": test_metrics["recall_weighted"],
    "test_f1_weighted": test_metrics["f1_weighted"],

    "total_parameters": total_params,
    "trainable_parameters": trainable_params,
    "thop_parameters": thop_params,
    "gmacs_per_image": gmacs_per_image,
    "inference_time_ms_per_image": inference_ms_per_image,
    "total_training_time_seconds": total_training_time,
    "total_training_time_minutes": total_training_time / 60.0,

    "optimizer": "AdamW",
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "scheduler": "CosineAnnealingLR",
    "loss": "CrossEntropyLoss",
    "batch_size": BATCH_SIZE,
    "precision": "full precision",

    "augmentation": {
        "type": "light medical augmentation",
        "rotation_degrees": 5,
        "translation": "3%",
        "scale": "0.98-1.02",
        "horizontal_flip": USE_HORIZONTAL_FLIP,
        "intensity_aug": USE_INTENSITY_AUG,
        "vertical_flip": False,
        "mixup": False,
        "cutmix": False,
        "random_erasing": False
    }
}

summary_json_path = os.path.join(OUTPUT_DIR, "final_summary.json")

with open(summary_json_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

summary_txt_path = os.path.join(OUTPUT_DIR, "final_summary.txt")

with open(summary_txt_path, "w", encoding="utf-8") as file:
    file.write("FINAL SUMMARY\n")
    file.write("=" * 50 + "\n")
    file.write(f"Model: {MODEL_NAME}\n")
    file.write(f"TorchVision weights: {TORCHVISION_WEIGHTS}\n")
    file.write("Weights: ImageNet-1K pretrained\n")
    file.write(f"Best epoch: {best_epoch}\n")
    file.write(f"Best validation Macro F1: {best_val_f1:.6f}\n")
    file.write(f"Actual epochs ran: {actual_epochs}\n")
    file.write(f"Test accuracy: {test_metrics['accuracy'] * 100:.2f}%\n")
    file.write(f"Test Macro F1: {test_metrics['f1_macro']:.6f}\n")
    file.write(f"Test Weighted F1: {test_metrics['f1_weighted']:.6f}\n")
    file.write(f"Total parameters: {total_params:,}\n")
    file.write(f"Trainable parameters: {trainable_params:,}\n")
    file.write(f"THOP parameters: {thop_params:,}\n")

    if gmacs_per_image is not None:
        file.write(f"GMACs per image: {gmacs_per_image:.3f}\n")
    else:
        file.write("GMACs per image: None\n")

    file.write(f"Inference time: {inference_ms_per_image:.4f} ms/image\n")
    file.write(f"Training time: {total_training_time / 60.0:.2f} minutes\n")

print("\n" + "=" * 70)
print("ALL OUTPUTS SAVED")
print("=" * 70)
print("Output directory:", OUTPUT_DIR)
print("Best checkpoint:", BEST_CKPT_PATH)
print("Training history:", history_csv_path)
print("Loss curve:", loss_curve_path)
print("Accuracy curve:", accuracy_curve_path)
print("Confusion matrix CSV:", cm_csv_path)
print("Confusion matrix image:", cm_png_path)
print("Classification report:", report_txt_path)
print("Final summary JSON:", summary_json_path)
print("Final summary TXT:", summary_txt_path)

print("\nDONE.")
