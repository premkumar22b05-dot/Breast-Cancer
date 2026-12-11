"""Training entry point.

Trains the BreastCancerClassifier (any ablation variant) with:
- Early stopping on validation loss
- ReduceLROnPlateau learning-rate scheduling
- Best + last checkpointing
- Resume-from-checkpoint support
- Mixed precision training (automatically enabled on CUDA)
- Backbone freeze -> scheduled unfreeze fine-tuning
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from augmentation import get_eval_transforms, get_train_transforms
from dataset_loader import load_and_split
from evaluation import compute_metrics, get_predictions, plot_training_curves
from model import BreastCancerClassifier
from torch_dataset import HistopathologyDataset
from utils import get_device, get_logger, set_seed

logger = get_logger(__name__)

SAVED_MODELS_DIR = Path("saved_models")
SAVED_MODELS_DIR.mkdir(exist_ok=True)
FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def run_one_epoch(model, loader, criterion, optimizer, device, scaler, train: bool):
    model.train() if train else model.eval()
    total_loss, total_correct, total_count = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, desc="train" if train else "val", leave=False):
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            if scaler is not None and train:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                if train:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_count += images.size(0)

    return total_loss / total_count, total_correct / total_count


def train(args):
    set_seed(args.seed)
    device = get_device()

    train_samples, val_samples, _ = load_and_split(args.data_dir, seed=args.seed)
    train_ds = HistopathologyDataset(train_samples, get_train_transforms())
    val_ds = HistopathologyDataset(val_samples, get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = BreastCancerClassifier(
        variant=args.variant, pretrained=True, freeze_backbone=args.freeze_backbone
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    ckpt_prefix = args.variant
    last_ckpt_path = SAVED_MODELS_DIR / f"{ckpt_prefix}_last.pt"
    best_ckpt_path = SAVED_MODELS_DIR / f"{ckpt_prefix}_best.pt"

    resume_path = None
    if args.resume == "auto" and last_ckpt_path.exists():
        resume_path = last_ckpt_path
    elif args.resume not in (None, "auto"):
        resume_path = Path(args.resume)

    if resume_path and resume_path.exists():
        logger.info("Resuming from checkpoint: %s", resume_path)
        state = torch.load(resume_path, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        try:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        except (ValueError, KeyError) as e:
            logger.warning(
                "Could not restore optimizer state (%s) — continuing with a "
                "freshly initialized optimizer. Model weights were restored "
                "successfully; only optimizer momentum/Adam state is reset.", e
            )
        start_epoch = state["epoch"] + 1
        best_val_loss = state.get("best_val_loss", best_val_loss)
        history = state.get("history", history)

    for epoch in range(start_epoch, args.epochs):
        if args.unfreeze_at is not None and epoch == args.unfreeze_at:
            logger.info("Unfreezing last backbone blocks for fine-tuning at epoch %d", epoch)
            model.backbone.unfreeze_last_n_blocks(n=2)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr * 0.1, weight_decay=1e-4
            )

        train_loss, train_acc = run_one_epoch(model, train_loader, criterion, optimizer, device, scaler, train=True)
        val_loss, val_acc = run_one_epoch(model, val_loader, criterion, optimizer, device, scaler, train=False)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        logger.info(
            "Epoch %d/%d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
            epoch + 1, args.epochs, train_loss, train_acc, val_loss, val_acc,
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "history": history,
            "variant": args.variant,
        }
        torch.save(checkpoint, last_ckpt_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint["best_val_loss"] = best_val_loss
            torch.save(checkpoint, best_ckpt_path)
            patience_counter = 0
            logger.info("New best model saved (val_loss=%.4f) -> %s", val_loss, best_ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= args.early_stopping_patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", patience_counter)
                break

    with open(SAVED_MODELS_DIR / f"{ckpt_prefix}_history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_training_curves(history, FIGURES_DIR)
    logger.info("Training complete. Best checkpoint: %s", best_ckpt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the BreastCancerClassifier.")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variant", default="full",
        choices=["efficientnet", "efficientnet_cbam", "efficientnet_cbam_aspp", "full"],
    )
    parser.add_argument("--freeze-backbone", action="store_true", default=True)
    parser.add_argument("--unfreeze-at", type=int, default=None, help="Epoch at which to unfreeze backbone.")
    parser.add_argument("--early-stopping-patience", type=int, default=7)
    parser.add_argument("--resume", default=None, help="'auto' or path to a checkpoint.")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision (CUDA only).")
    args = parser.parse_args()

    train(args)
