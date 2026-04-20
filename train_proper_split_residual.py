"""
=============================================
 Training Script — PROPER TRAIN/VAL/TEST SPLIT
=============================================

Key change from previous version:
    - Uses THREE datasets: train, validation, test
    - Best model selected based on VALIDATION set
    - Test set evaluated ONCE at the end
    - No data leakage between splits

Usage:
    python train_proper_split.py --config config_regularized.yaml
"""

import os
import time
import logging
import numpy as np
from datetime import datetime as dt

import yaml
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from model_attention_concat_residual import UNetVGG16
from data_loader import create_datasets


logging.basicConfig(
    filename="train_proper_split_residual_concat.log",
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("training")


def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    print(f"Loaded config from: {config_path}")
    return config


# ============================================================
#  LOSS FUNCTIONS
# ============================================================

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, y_pred, y_true):
        y_pred_flat = y_pred.view(y_pred.size(0), -1)
        y_true_flat = y_true.view(y_true.size(0), -1)
        intersection = (y_pred_flat * y_true_flat).sum(dim=1)
        union = y_pred_flat.sum(dim=1) + y_true_flat.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, y_pred, y_true):
        y_pred = torch.clamp(y_pred, 1e-7, 1.0 - 1e-7)
        focal_pos = -self.alpha * (1 - y_pred) ** self.gamma * torch.log(y_pred)
        focal_neg = -(1 - self.alpha) * y_pred ** self.gamma * torch.log(1 - y_pred)
        focal_loss = y_true * focal_pos + (1 - y_true) * focal_neg
        return focal_loss.mean()


class DiceFocalLoss(nn.Module):
    def __init__(self, dice_weight=0.5, focal_weight=0.5,
                 smooth=1.0, alpha=0.75, gamma=2.0):
        super(DiceFocalLoss, self).__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)

    def forward(self, y_pred, y_true):
        dice = self.dice_loss(y_pred, y_true)
        focal = self.focal_loss(y_pred, y_true)
        return self.dice_weight * dice + self.focal_weight * focal


# ============================================================
#  METRICS
# ============================================================

def compute_iou(y_true, y_pred, threshold=0.5):
    y_pred_bin = (y_pred > threshold).float()
    intersection = (y_true * y_pred_bin).sum()
    union = y_true.sum() + y_pred_bin.sum() - intersection
    iou = (intersection + 1e-15) / (union + 1e-15)
    return iou.item()


def compute_dice(y_true, y_pred, threshold=0.5):
    y_pred_bin = (y_pred > threshold).float()
    intersection = (y_true * y_pred_bin).sum()
    total = y_true.sum() + y_pred_bin.sum()
    dice = (2.0 * intersection + 1e-15) / (total + 1e-15)
    return dice.item()


def evaluate_on_test(model, test_loader, device):
    """
    Full evaluation on the held-out test set.
    Called ONCE after training is complete.
    """
    model.eval()
    all_iou, all_dice, all_prec, all_rec = [], [], [], []
    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0

    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(device), masks.to(device)
            preds = model(images)
            pred_bin = (preds > 0.5).float()

            for i in range(images.size(0)):
                p, m = pred_bin[i], masks[i]
                inter = (p * m).sum()
                prec = (inter + 1e-15) / (p.sum() + 1e-15)
                rec = (inter + 1e-15) / (m.sum() + 1e-15)
                union = p.sum() + m.sum() - inter
                iou = (inter + 1e-15) / (union + 1e-15)
                dice = (2 * inter + 1e-15) / (p.sum() + m.sum() + 1e-15)

                all_iou.append(iou.item())
                all_dice.append(dice.item())
                all_prec.append(prec.item())
                all_rec.append(rec.item())

                total_tp += (p * m).sum().item()
                total_fp += (p * (1 - m)).sum().item()
                total_fn += ((1 - p) * m).sum().item()
                total_tn += ((1 - p) * (1 - m)).sum().item()

    return {
        "iou": np.mean(all_iou),
        "dice": np.mean(all_dice),
        "precision": np.mean(all_prec),
        "recall": np.mean(all_rec),
        "specificity": total_tn / (total_tn + total_fp + 1e-15),
        "tp": int(total_tp), "fp": int(total_fp),
        "fn": int(total_fn), "tn": int(total_tn),
        "samples": len(all_iou),
    }


# ============================================================
#  TRAINING
# ============================================================

def train_model(config):
    seed = config["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    print(f"Using device: {device}")

    # Output folders
    model_time = dt.now().strftime("%Y%m%d_%H%M%S")
    results_dir = config["train"]["results_dir"]
    model_folder = os.path.join(results_dir, f"split_{model_time}")
    tensorboard_folder = os.path.join(model_folder, "tensorlogs")
    checkpoint_folder = os.path.join(model_folder, "checkpoints")
    saved_model_folder = os.path.join(model_folder, "saved_model")
    for folder in [tensorboard_folder, checkpoint_folder, saved_model_folder]:
        os.makedirs(folder, exist_ok=True)

    # Data — THREE datasets
    train_dataset, val_dataset, test_dataset = create_datasets(config)

    train_loader = DataLoader(
        dataset=train_dataset, batch_size=config["train"]["batch_size"],
        shuffle=True, num_workers=config["train"]["num_workers"], pin_memory=True,
    )
    val_loader = DataLoader(
        dataset=val_dataset, batch_size=config["train"]["batch_size"],
        shuffle=False, num_workers=config["train"]["num_workers"], pin_memory=True,
    )
    test_loader = DataLoader(
        dataset=test_dataset, batch_size=config["train"]["batch_size"],
        shuffle=False, num_workers=config["train"]["num_workers"], pin_memory=True,
    )

    print(f"Training set size:   {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")
    print(f"Test set size:       {len(test_dataset)}")

    # Model
    encoder_dropout = config["train"].get("encoder_dropout", 0.1)
    model = UNetVGG16(
        dropout_rate=config["train"]["dropout"],
        encoder_dropout=encoder_dropout,
        pretrained=True,
        freeze_encoder=False,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Loss
    criterion = DiceFocalLoss(dice_weight=0.5, focal_weight=0.5, alpha=0.75)

    # Optimizer
    encoder_lr = config["train"].get("encoder_lr", 1e-5)
    decoder_lr = config["train"]["learning_rate"]
    weight_decay = config["train"].get("weight_decay", 1e-4)

    optimizer = optim.AdamW([
        {"params": model.get_encoder_params(), "lr": encoder_lr, "weight_decay": weight_decay},
        {"params": model.get_decoder_params(), "lr": decoder_lr, "weight_decay": weight_decay},
    ])

    # LR Scheduler — monitors VALIDATION IoU
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max",
        factor=config["train"].get("scheduler_factor", 0.8),
        patience=config["train"].get("scheduler_patience", 5),
        min_lr=config["train"].get("scheduler_min_lr", 1e-7),
    )

    print(f"Loss: Dice + Focal (0.5 / 0.5)")
    print(f"Encoder LR: {encoder_lr}, Decoder LR: {decoder_lr}")
    print(f"Weight decay: {weight_decay}")

    writer = SummaryWriter(tensorboard_folder)

    num_epochs = config["train"]["num_epochs"]
    patience = config["train"]["earlystop_patience"]
    best_val_iou = 0.0
    epochs_without_improvement = 0

    print()
    print("=" * 60)
    print("  TRAINING WITH PROPER TRAIN/VAL/TEST SPLIT")
    print("=" * 60)
    print(f"  Batch size: {config['train']['batch_size']}")
    print(f"  Encoder LR: {encoder_lr}")
    print(f"  Decoder LR: {decoder_lr}")
    print(f"  Weight decay: {weight_decay}")
    print(f"  Dropout: {config['train']['dropout']}")
    print(f"  Max epochs: {num_epochs}")
    print(f"  Early stop patience: {patience}")
    print(f"  Loss: Dice + Focal (0.5 / 0.5)")
    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
    print("=" * 60)
    print()

    for epoch in range(num_epochs):
        epoch_start = time.time()

        # ---- TRAINING ----
        model.train()
        train_loss = 0.0
        train_iou = 0.0
        train_dice = 0.0

        for batch_idx, (images, masks) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.to(device)

            predictions = model(images)
            loss = criterion(predictions, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_iou += compute_iou(masks, predictions)
            train_dice += compute_dice(masks, predictions)

            if batch_idx % 10 == 0:
                logger.info(
                    f"Epoch [{epoch+1}/{num_epochs}] "
                    f"Batch [{batch_idx}/{len(train_loader)}] "
                    f"Loss: {loss.item():.6f}"
                )

        avg_train_loss = train_loss / len(train_loader)
        avg_train_iou = train_iou / len(train_loader)
        avg_train_dice = train_dice / len(train_loader)

        # ---- VALIDATION (used for model selection) ----
        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        val_dice = 0.0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                predictions = model(images)
                loss = criterion(predictions, masks)
                val_loss += loss.item()
                val_iou += compute_iou(masks, predictions)
                val_dice += compute_dice(masks, predictions)

        avg_val_loss = val_loss / len(val_loader)
        avg_val_iou = val_iou / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)

        # Step scheduler based on VALIDATION IoU
        scheduler.step(avg_val_iou)

        current_enc_lr = optimizer.param_groups[0]["lr"]
        current_dec_lr = optimizer.param_groups[1]["lr"]

        epoch_time = time.time() - epoch_start

        # Logging
        writer.add_scalar("Loss/train_epoch", avg_train_loss, epoch)
        writer.add_scalar("Loss/val_epoch", avg_val_loss, epoch)
        writer.add_scalar("Metrics/train_IoU", avg_train_iou, epoch)
        writer.add_scalar("Metrics/val_IoU", avg_val_iou, epoch)
        writer.add_scalar("Metrics/train_Dice", avg_train_dice, epoch)
        writer.add_scalar("Metrics/val_Dice", avg_val_dice, epoch)
        writer.add_scalar("LR/encoder", current_enc_lr, epoch)
        writer.add_scalar("LR/decoder", current_dec_lr, epoch)

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {avg_train_loss:.6f} | "
            f"Train IoU: {avg_train_iou:.4f} | "
            f"Train Dice: {avg_train_dice:.4f} | "
            f"Val Loss: {avg_val_loss:.6f} | "
            f"Val IoU: {avg_val_iou:.4f} | "
            f"Val Dice: {avg_val_dice:.4f} | "
            f"Enc LR: {current_enc_lr:.2e} | "
            f"Dec LR: {current_dec_lr:.2e} | "
            f"Time: {epoch_time:.1f}s"
        )

        logger.info(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {avg_train_loss:.6f} "
            f"Val IoU: {avg_val_iou:.4f} "
            f"Val Dice: {avg_val_dice:.4f} "
            f"Enc LR: {current_enc_lr:.2e} "
            f"Dec LR: {current_dec_lr:.2e} "
            f"Time: {epoch_time:.1f}s"
        )

        # Checkpointing based on VALIDATION IoU
        if avg_val_iou > best_val_iou:
            best_val_iou = avg_val_iou
            epochs_without_improvement = 0
            ckpt_path = os.path.join(
                checkpoint_folder,
                f"split_{model_time}_Epoch-{epoch+1:03d}_IoU-{avg_val_iou:.8f}.pt",
            )
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_iou": avg_val_iou,
                "val_loss": avg_val_loss,
                "val_dice": avg_val_dice,
            }, ckpt_path)
            print(f"  -> Saved best model (Val IoU: {avg_val_iou:.8f})")
            logger.info(f"Saved checkpoint: {ckpt_path}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}. No improvement for {patience} epochs.")
            logger.info(f"Early stopping at epoch {epoch+1}. Best Val IoU: {best_val_iou:.8f}")
            break

    # ============================================================
    #  FINAL TEST SET EVALUATION
    #  Load best checkpoint and evaluate on held-out test set
    # ============================================================
    print()
    print("=" * 60)
    print("  EVALUATING BEST MODEL ON HELD-OUT TEST SET")
    print("=" * 60)

    # Find best checkpoint
    best_ckpt = sorted(
        [f for f in os.listdir(checkpoint_folder) if f.endswith('.pt')],
        key=lambda x: float(x.split('IoU-')[1].replace('.pt', '')),
        reverse=True
    )[0]
    best_ckpt_path = os.path.join(checkpoint_folder, best_ckpt)

    # Load best model
    best_state = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(best_state["model_state_dict"])
    print(f"  Loaded: {best_ckpt}")
    print(f"  Best Val IoU: {best_state['val_iou']:.4f}")
    print(f"  Best Val Dice: {best_state['val_dice']:.4f}")
    print(f"  Best Epoch: {best_state['epoch']}")

    # Evaluate on test
    test_results = evaluate_on_test(model, test_loader, device)

    print()
    print(f"  TEST SET RESULTS (unseen during training)")
    print(f"  {'='*50}")
    print(f"  Test IoU:       {test_results['iou']:.4f}")
    print(f"  Test Dice:      {test_results['dice']:.4f}")
    print(f"  Precision:      {test_results['precision']:.4f}")
    print(f"  Recall:         {test_results['recall']:.4f}")
    print(f"  Specificity:    {test_results['specificity']:.4f}")
    print(f"  Samples:        {test_results['samples']}")
    print(f"  TP: {test_results['tp']:,}  FP: {test_results['fp']:,}")
    print(f"  FN: {test_results['fn']:,}  TN: {test_results['tn']:,}")
    print(f"  {'='*50}")

    # Save results
    results_path = os.path.join(model_folder, "test_results.yaml")
    with open(results_path, "w") as f:
        yaml.dump({
            "val_iou": float(best_state["val_iou"]),
            "val_dice": float(best_state["val_dice"]),
            "best_epoch": int(best_state["epoch"]),
            "test_iou": float(test_results["iou"]),
            "test_dice": float(test_results["dice"]),
            "test_precision": float(test_results["precision"]),
            "test_recall": float(test_results["recall"]),
            "test_specificity": float(test_results["specificity"]),
        }, f, default_flow_style=False)

    # Save final model
    final_model_path = os.path.join(saved_model_folder, f"split_{model_time}_final.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")

    config_save_path = os.path.join(model_folder, "config_used.yaml")
    with open(config_save_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    writer.close()
    print(f"\nTraining complete. Best Val IoU: {best_val_iou:.8f}")
    print(f"Results saved to: {model_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train with proper train/val/test split")
    parser.add_argument("--config", type=str, default="config_regularized.yaml")
    args = parser.parse_args()
    config = load_config(config_path=args.config)
    train_model(config=config)
