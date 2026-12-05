"""Project 4.2 - fine-tune a CNN to classify object proposals (background / pothole).

Run from the project4 folder (next to Task 1's datasets/, utils/ and results/):

    python train_classifier.py --backbone resnet18 --epochs 10

Outputs (results/classifier/<run-name>/):
    best.pt         checkpoint with the best validation PR-AUC (used by Task 3)
    last.pt         checkpoint after the final epoch
    history.json    per-epoch train / validation metrics
    curves.png      loss and accuracy curves
    config.json     the settings of the run
"""
import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.potholes import DATASET_ROOT
from detector.data import ProposalCropDataset, BalancedProposalSampler
from detector.metrics import classification_metrics
from detector.model import ProposalClassifier, save_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="resnet18",
                   choices=["resnet18", "resnet34", "resnet50", "efficientnet_b0", "simple"])
    p.add_argument("--no-pretrained", action="store_true", help="train the backbone from scratch")
    p.add_argument("--no-bbox-reg", action="store_true", help="classification head only")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4, help="backbone learning rate (heads use 10x)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--neg-ratio", type=float, default=3.0,
                   help="negatives per positive drawn each epoch (3 -> 25%% positives)")
    p.add_argument("--class-weight", type=float, default=1.0,
                   help="extra loss weight on the pothole class (1 = off)")
    p.add_argument("--bbox-weight", type=float, default=1.0)
    p.add_argument("--crop-size", type=int, default=224)
    p.add_argument("--context", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default=None)
    p.add_argument("--data-root", default=str(DATASET_ROOT))
    p.add_argument("--max-images", type=int, default=None, help="debug: use only the first N images")
    return p.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    """Returns (labels, P(pothole), mean loss) over a loader."""
    model.eval()
    all_labels, all_probs, total_loss, n = [], [], 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits, _ = model(x)
        logits = logits.float()
        total_loss += F.cross_entropy(logits, y, reduction="sum").item()
        n += len(y)
        all_probs.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
        all_labels.append(y.cpu().numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs), total_loss / max(n, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = args.run_name or f"{args.backbone}{'_scratch' if args.no_pretrained else ''}"
    out_dir = Path("results/classifier") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "backbone": args.backbone, "pretrained": not args.no_pretrained and args.backbone != "simple",
        "bbox_reg": not args.no_bbox_reg, "crop_size": args.crop_size,
        "context": args.context, "dropout": args.dropout, "neg_ratio": args.neg_ratio,
        "class_weight": args.class_weight, "epochs": args.epochs,
        "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "bbox_weight": args.bbox_weight, "seed": args.seed,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    print("Device:", device)
    print(json.dumps(config, indent=2))

    # ---------------- data ----------------
    train_set = ProposalCropDataset("train", args.crop_size, args.context, train=True,
                                    data_root=args.data_root, max_images=args.max_images)
    val_set = ProposalCropDataset("val", args.crop_size, args.context, train=False,
                                  data_root=args.data_root, max_images=args.max_images)
    print("Train proposals (incl. GT boxes):", train_set.class_counts())
    print("Val proposals:", val_set.class_counts())

    sampler = BalancedProposalSampler(train_set.labels, args.neg_ratio, seed=args.seed)
    print(f"Samples per epoch: {len(sampler)} "
          f"({len(sampler.pos)} pos + {sampler.num_neg} neg of {len(sampler.neg)})")

    loader_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, batch_size=args.batch_size * 2, shuffle=False, **loader_kw)

    # ---------------- model ----------------
    model = ProposalClassifier(args.backbone, pretrained=not args.no_pretrained,
                               bbox_reg=not args.no_bbox_reg, dropout=args.dropout).to(device)

    head_params = list(model.cls_head.parameters())
    if model.bbox_head is not None:
        head_params += list(model.bbox_head.parameters())
    backbone_lr = args.lr if not args.no_pretrained and args.backbone != "simple" else args.lr * 10
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": backbone_lr},
        {"params": head_params, "lr": args.lr * 10},
    ], weight_decay=args.weight_decay)

    steps_per_epoch = max(len(train_loader), 1)
    total_steps = args.epochs * steps_per_epoch
    warmup = steps_per_epoch // 2

    def lr_lambda(step):  # linear warm-up then cosine decay
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total_steps - warmup, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    class_w = torch.tensor([1.0, args.class_weight], device=device)

    # ---------------- training ----------------
    history, best_score = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        sums = {"loss": 0.0, "cls": 0.0, "box": 0.0, "correct": 0, "n": 0}

        for x, y, t in train_loader:
            x, y, t = x.to(device, non_blocking=True), y.to(device, non_blocking=True), t.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits, deltas = model(x)
            logits = logits.float()
            cls_loss = F.cross_entropy(logits, y, weight=class_w)

            box_loss = torch.zeros((), device=device)
            pos = y == 1
            if deltas is not None and pos.any():
                box_loss = F.smooth_l1_loss(deltas.float()[pos], t[pos], beta=1.0)

            loss = cls_loss + args.bbox_weight * box_loss

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            sums["loss"] += loss.item() * len(y)
            sums["cls"] += cls_loss.item() * len(y)
            sums["box"] += box_loss.item() * len(y)
            sums["correct"] += (logits.argmax(1) == y).sum().item()
            sums["n"] += len(y)

        n = max(sums["n"], 1)
        val_labels, val_probs, val_loss = predict(model, val_loader, device)
        m = classification_metrics(val_labels, val_probs)

        row = {
            "epoch": epoch,
            "train_loss": sums["loss"] / n, "train_cls_loss": sums["cls"] / n,
            "train_box_loss": sums["box"] / n, "train_acc_balanced_batches": sums["correct"] / n,
            "val_loss": val_loss, **{f"val_{k}": v for k, v in m.items() if k != "confusion_matrix"},
            "time_s": time.time() - t0,
        }
        history.append(row)
        print(f"[{epoch:02d}/{args.epochs}] loss {row['train_loss']:.4f} "
              f"(cls {row['train_cls_loss']:.4f}, box {row['train_box_loss']:.4f}) "
              f"train-acc {row['train_acc_balanced_batches']:.3f} | val loss {val_loss:.4f} "
              f"acc {m['accuracy']:.4f} bal-acc {m['balanced_accuracy']:.4f} "
              f"pothole-acc {m['pothole_accuracy']:.3f} prec {m['precision']:.3f} "
              f"PR-AUC {m['pr_auc']:.4f} | {row['time_s']:.0f}s", flush=True)

        score = m["pr_auc"] if not math.isnan(m["pr_auc"]) else m["balanced_accuracy"]
        if score > best_score:
            best_score = score
            save_checkpoint(out_dir / "best.pt", model, config, {"epoch": epoch, "val_metrics": m})
        save_checkpoint(out_dir / "last.pt", model, config, {"epoch": epoch, "val_metrics": m})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    # ---------------- curves ----------------
    ep = [r["epoch"] for r in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [r["train_cls_loss"] for r in history], "o-", label="train (balanced batches)")
    ax[0].plot(ep, [r["val_loss"] for r in history], "s-", label="val (all proposals)")
    ax[0].set_title("Classification loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [r["val_accuracy"] for r in history], "o-", label="val accuracy")
    ax[1].plot(ep, [r["val_balanced_accuracy"] for r in history], "s-", label="val balanced accuracy")
    ax[1].plot(ep, [r["val_pr_auc"] for r in history], "^-", label="val PR-AUC")
    ax[1].axhline(history[-1]["val_majority_baseline_accuracy"], color="gray", ls="--",
                  label="always 'background'")
    ax[1].set_ylim(0, 1.02); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].set_title("Validation")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=150)
    print(f"Best val PR-AUC {best_score:.4f}. Saved to {out_dir}")


if __name__ == "__main__":
    main()
