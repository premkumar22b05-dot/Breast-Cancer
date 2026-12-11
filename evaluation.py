"""Phase 9: Performance evaluation.

Computes the full metric suite (accuracy, precision, recall, specificity,
sensitivity, F1, ROC/AUC, confusion matrix, classification report), saves
all plots, and can run the EfficientNet vs +CBAM vs +CBAM+ASPP vs +ViT
ablation comparison requested in the spec.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # headless plotting
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from augmentation import get_eval_transforms
from dataset_loader import load_and_split
from model import BreastCancerClassifier
from torch_dataset import HistopathologyDataset
from utils import get_device, get_logger, set_seed

logger = get_logger(__name__)

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def get_predictions(model, loader, device):
    """Run inference over a DataLoader, returning (y_true, y_pred, y_prob_malignant)."""
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1]  # P(malignant)
        preds = torch.argmax(logits, dim=1)

        y_true.extend(labels.numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs.cpu().numpy().tolist())
    return np.array(y_true), np.array(y_pred), np.array(y_prob)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict:
    """Compute the full requested metric suite for the positive (malignant) class."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # == recall

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["benign", "malignant"], zero_division=0
        ),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }
    return metrics


def plot_confusion_matrix(cm: List[List[int]], out_path: Path) -> None:
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Benign", "Malignant"])
    ax.set_yticklabels(["Benign", "Malignant"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(fpr: List[float], tpr: List[float], roc_auc: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: Dict[str, List[float]], out_dir: Path) -> None:
    """history expects keys: train_loss, val_loss, train_acc, val_acc."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, history["train_loss"], label="Train Loss")
    ax.plot(epochs, history["val_loss"], label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training / Validation Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, history["train_acc"], label="Train Accuracy")
    ax.plot(epochs, history["val_acc"], label="Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training / Validation Accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_curve.png", dpi=150)
    plt.close(fig)


def evaluate_checkpoint(checkpoint_path: str, data_dir: str, variant: str, device) -> Dict:
    """Load a checkpoint of a given ablation variant and evaluate it on the test split."""
    _, _, test_samples = load_and_split(data_dir)
    test_ds = HistopathologyDataset(test_samples, get_eval_transforms())
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2)

    model = BreastCancerClassifier(variant=variant, pretrained=False).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)

    y_true, y_pred, y_prob = get_predictions(model, test_loader, device)
    return compute_metrics(y_true, y_pred, y_prob)


def run_ablation(data_dir: str, checkpoints: Dict[str, str], device) -> None:
    """Prints the EfficientNet vs +CBAM vs +CBAM+ASPP vs +CBAM+ASPP+ViT comparison table.

    ``checkpoints`` maps variant name -> path to a trained checkpoint for that variant
    (train each variant separately with train.py --variant <name> first).
    """
    rows = []
    for variant, ckpt_path in checkpoints.items():
        if not Path(ckpt_path).exists():
            logger.warning("Checkpoint not found for variant '%s': %s (skipping)", variant, ckpt_path)
            continue
        metrics = evaluate_checkpoint(ckpt_path, data_dir, variant, device)
        rows.append((variant, metrics["accuracy"], metrics["f1_score"], metrics["auc"]))

    logger.info("\n%-35s | %8s | %6s | %6s", "Configuration", "Accuracy", "F1", "AUC")
    logger.info("-" * 65)
    for variant, acc, f1, auc_val in rows:
        logger.info("%-35s | %8.4f | %6.4f | %6.4f", variant, acc, f1, auc_val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint / run ablation.")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--checkpoint", default="saved_models/best.pt")
    parser.add_argument("--variant", default="full",
                         choices=["efficientnet", "efficientnet_cbam", "efficientnet_cbam_aspp", "full"])
    parser.add_argument("--ablation", action="store_true",
                         help="Run full ablation comparison (requires one checkpoint per variant).")
    args = parser.parse_args()

    set_seed(42)
    device = get_device()

    if args.ablation:
        checkpoints = {
            "EfficientNet-B3": "saved_models/efficientnet_best.pt",
            "EfficientNet-B3 + CBAM": "saved_models/efficientnet_cbam_best.pt",
            "EfficientNet-B3 + CBAM + ASPP": "saved_models/efficientnet_cbam_aspp_best.pt",
            "EfficientNet-B3 + CBAM + ASPP + ViT": "saved_models/full_best.pt",
        }
        run_ablation(args.data_dir, checkpoints, device)
    else:
        metrics = evaluate_checkpoint(args.checkpoint, args.data_dir, args.variant, device)
        logger.info("Accuracy:    %.4f", metrics["accuracy"])
        logger.info("Precision:   %.4f", metrics["precision"])
        logger.info("Recall:      %.4f", metrics["recall"])
        logger.info("Sensitivity: %.4f", metrics["sensitivity"])
        logger.info("Specificity: %.4f", metrics["specificity"])
        logger.info("F1 Score:    %.4f", metrics["f1_score"])
        logger.info("AUC:         %.4f", metrics["auc"])
        logger.info("\n%s", metrics["classification_report"])

        plot_confusion_matrix(metrics["confusion_matrix"], FIGURES_DIR / "confusion_matrix.png")
        plot_roc_curve(
            metrics["roc_curve"]["fpr"], metrics["roc_curve"]["tpr"], metrics["auc"],
            FIGURES_DIR / "roc_curve.png",
        )
        with open(FIGURES_DIR / "metrics.json", "w") as f:
            json.dump({k: v for k, v in metrics.items() if k != "roc_curve"}, f, indent=2)
        logger.info("Saved confusion matrix, ROC curve, and metrics.json under %s", FIGURES_DIR)
