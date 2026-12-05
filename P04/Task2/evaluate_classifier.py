"""Project 4.2, task 4 - classification accuracy of the trained network on the validation set.

    python evaluate_classifier.py --runs resnet18 simple

For each run in results/classifier/<run>/ this writes to <run>/eval/:
    metrics.json             metrics at threshold 0.5 and at the F1-optimal threshold
    confusion_matrix.png
    pr_curve.png             precision-recall curve of P(pothole)
    score_hist.png           P(pothole) for true background vs. true pothole proposals
    examples.png             highest-scoring false positives, missed potholes, true positives
and a table of all runs to results/classifier/comparison.csv.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve
from torch.utils.data import DataLoader

from datasets.potholes import DATASET_ROOT
from detector.data import ProposalCropDataset, crop_and_warp
from detector.metrics import classification_metrics
from detector.model import load_checkpoint
from train_classifier import predict

ROOT = Path("results/classifier")


def plot_examples(dataset, labels, probs, path, k=8):
    groups = {
        "False positives (background, high score)": np.flatnonzero(labels == 0),
        "Missed potholes (pothole, low score)": np.flatnonzero(labels == 1),
        "True positives (pothole, high score)": np.flatnonzero(labels == 1),
    }
    order = {
        "False positives (background, high score)": lambda i: -probs[i],
        "Missed potholes (pothole, low score)": lambda i: probs[i],
        "True positives (pothole, high score)": lambda i: -probs[i],
    }
    fig, axes = plt.subplots(3, k, figsize=(1.5 * k, 6.0))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.9, wspace=0.05, hspace=0.55)
    for row, (title, idx) in enumerate(groups.items()):
        y = axes[row, 0].get_position().y1 + 0.045
        fig.text(0.01, y, title, fontsize=11, weight="bold")
        idx = sorted(idx, key=order[title])[:k]
        for col in range(k):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(idx):
                i = idx[col]
                img = dataset.images[dataset.image_ids[i]]
                ax.imshow(crop_and_warp(img, dataset.boxes[i], 112, dataset.context))
                ax.set_title(f"p={probs[i]:.2f}", fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=None, help="run names in results/classifier (default: all)")
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data-root", default=str(DATASET_ROOT))
    p.add_argument("--max-images", type=int, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = args.runs or sorted(d.name for d in ROOT.iterdir() if (d / args.checkpoint).exists())

    datasets = {}  # cache per (crop_size, context)
    table = []

    for run in runs:
        model, cfg = load_checkpoint(ROOT / run / args.checkpoint, device)
        key = (cfg["crop_size"], cfg["context"])
        if key not in datasets:
            datasets[key] = ProposalCropDataset("val", cfg["crop_size"], cfg["context"], train=False,
                                                data_root=args.data_root, max_images=args.max_images)
        val_set = datasets[key]
        loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        labels, probs, val_loss = predict(model, loader, device)

        m05 = classification_metrics(labels, probs, 0.5)
        prec, rec, thr = precision_recall_curve(labels, probs)
        f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        best_thr = float(thr[np.argmax(f1)]) if len(thr) else 0.5
        mbest = classification_metrics(labels, probs, best_thr)

        out = ROOT / run / "eval"
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(
            {"run": run, "val_loss": val_loss, "at_0.5": m05, "at_best_f1": mbest}, indent=2))

        # confusion matrix (row-normalised, with counts)
        cm = np.array(m05["confusion_matrix"])
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cmn[i, j]:.3f}\n({cm[i, j]})", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], ["background", "pothole"]); ax.set_yticks([0, 1], ["background", "pothole"])
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{run} (threshold 0.5)")
        fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)

        # PR curve
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot(rec, prec)
        ax.scatter([m05["pothole_accuracy"]], [m05["precision"]], c="r", zorder=3, label="threshold 0.5")
        ax.axhline(labels.mean(), color="gray", ls="--", label="random")
        ax.set_xlabel("recall (pothole)"); ax.set_ylabel("precision")
        ax.set_title(f"{run}: PR-AUC {m05['pr_auc']:.3f}"); ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(out / "pr_curve.png", dpi=150); plt.close(fig)

        # score histogram
        fig, ax = plt.subplots(figsize=(5, 3.5))
        bins = np.linspace(0, 1, 41)
        ax.hist(probs[labels == 0], bins=bins, alpha=0.6, density=True, label="background")
        ax.hist(probs[labels == 1], bins=bins, alpha=0.6, density=True, label="pothole")
        ax.set_yscale("log"); ax.set_xlabel("P(pothole)"); ax.legend(); ax.set_title(run)
        fig.tight_layout(); fig.savefig(out / "score_hist.png", dpi=150); plt.close(fig)

        plot_examples(val_set, labels, probs, out / "examples.png")

        row = {"run": run, "backbone": cfg["backbone"], "pretrained": cfg["pretrained"],
               "accuracy": m05["accuracy"], "balanced_accuracy": m05["balanced_accuracy"],
               "pothole_accuracy": m05["pothole_accuracy"], "background_accuracy": m05["background_accuracy"],
               "precision": m05["precision"], "f1": m05["f1"], "pr_auc": m05["pr_auc"],
               "roc_auc": m05["roc_auc"], "best_f1_threshold": best_thr, "best_f1": mbest["f1"],
               "majority_baseline": m05["majority_baseline_accuracy"]}
        table.append(row)
        print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    if table:
        with open(ROOT / "comparison.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader(); w.writerows(table)
        print("Saved", ROOT / "comparison.csv")


if __name__ == "__main__":
    main()
