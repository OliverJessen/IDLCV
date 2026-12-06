"""Project 4.3 - test the object detector: CNN on test proposals -> NMS -> AP.

Run from the project4 folder (Task 1 + Task 2 code next to it):
    python task3.py
Prints all numbers used in the report and saves results/task3/nms_example.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets.potholes import PotholesDataset
from detector.inference import score_proposals
from detector.model import load_checkpoint

CHECKPOINT = "results/classifier/resnet18/best.pt"
PROPOSALS = Path("results/proposals")
OUT = Path("results/task3")
MAX_PROPOSALS, MAX_DETECTIONS = 1000, 100


# ----------------------------------------------------------------- 1) apply the CNN
def score_split(split, model, cfg, device):
    """Scores up to 1000 proposals of every image -> list of dicts."""
    data = PotholesDataset(split=split)
    images = []
    for i in range(len(data)):
        image, name = data.load_image(i)
        image = np.asarray(image)
        proposals = np.load(PROPOSALS / f"{Path(name).stem}.npz")["boxes"][:MAX_PROPOSALS]
        scores, refined = score_proposals(model, image, proposals, cfg, device)
        images.append({"name": name, "gt": data.load_annotations(i)[0],
                       "proposals": proposals, "refined": refined, "scores": scores})
        print(f"\r{split}: {i + 1}/{len(data)}", end="")
    print()
    return images


# ----------------------------------------------------------------- 2) NMS
def iou(box, boxes):
    w = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = w * h
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area(box) + area(boxes) - inter, 1e-9)


def nms(boxes, scores, threshold):
    """Greedy NMS: keep the best box, drop boxes overlapping it by IoU >= threshold, repeat."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        best, order = order[0], order[1:]
        keep.append(best)
        order = order[iou(boxes[best], boxes[order]) < threshold]
    return np.array(keep, dtype=int)


def detect(img, nms_threshold=0.3, box_regression=True, num_proposals=MAX_PROPOSALS):
    """Final detections of one image: (boxes, scores), sorted by score."""
    boxes = (img["refined"] if box_regression else img["proposals"])[:num_proposals]
    scores = img["scores"][:num_proposals]
    valid = (boxes[:, 2] > boxes[:, 0] + 1) & (boxes[:, 3] > boxes[:, 1] + 1)
    boxes, scores = boxes[valid], scores[valid]
    keep = np.argsort(-scores, kind="stable") if nms_threshold is None else nms(boxes, scores, nms_threshold)
    keep = keep[:MAX_DETECTIONS]
    return boxes[keep], scores[keep]


# ----------------------------------------------------------------- 3) Average Precision
def average_precision(detections, gts, iou_threshold=0.5):
    """PASCAL VOC AP. Returns AP, precision and recall after each ranked detection."""
    dets = [(s, i, b) for i, (boxes, scores) in enumerate(detections) for b, s in zip(boxes, scores)]
    dets.sort(key=lambda d: -d[0])
    matched = [np.zeros(len(g), bool) for g in gts]
    tp = np.zeros(len(dets), bool)
    for k, (_, i, box) in enumerate(dets):
        if len(gts[i]) == 0:
            continue
        overlaps = iou(box, gts[i])
        j = overlaps.argmax()
        if overlaps[j] >= iou_threshold and not matched[i][j]:
            tp[k] = matched[i][j] = True
    recall = np.cumsum(tp) / sum(len(g) for g in gts)
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    # area under the interpolated PR curve
    r = np.concatenate([[0], recall, [1]])
    p = np.concatenate([[0], precision, [0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    ap = np.sum((r[1:] - r[:-1]) * p[1:])
    return ap, precision, recall


def evaluate(images, iou_threshold=0.5, **settings):
    return average_precision([detect(img, **settings) for img in images],
                             [img["gt"] for img in images], iou_threshold)


# ----------------------------------------------------------------- figure
def draw(ax, image, gt, boxes, scores, title):
    ax.imshow(image)
    for b in gt:
        ax.add_patch(patches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="lime", lw=2))
    for b, s in zip(boxes, scores):
        if s >= 0.5:
            ax.add_patch(patches.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec="red", lw=1.5))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(CHECKPOINT, device)
    val = score_split("val", model, cfg, device)
    test = score_split("test", model, cfg, device)

    # choose NMS threshold and box regression on the validation set
    print("\nValidation AP50:")
    best = (0, None, None)
    for reg in [True, False]:
        for t in [None, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
            ap = evaluate(val, nms_threshold=t, box_regression=reg)[0]
            print(f"  box regression={reg!s:5}  NMS={t}:  {100 * ap:.2f}")
            best = max(best, (ap, t, reg), key=lambda x: x[0])
    _, t_best, reg_best = best
    print(f"Chosen: NMS={t_best}, box regression={reg_best}")

    # test set: table of the report
    rows = {
        f"Final (NMS {t_best})": dict(nms_threshold=t_best, box_regression=reg_best),
        "Without NMS": dict(nms_threshold=None, box_regression=reg_best),
        "Without box regression": dict(nms_threshold=t_best, box_regression=not reg_best),
        "NMS 0.7": dict(nms_threshold=0.7, box_regression=reg_best),
        "500 proposals": dict(nms_threshold=t_best, box_regression=reg_best, num_proposals=500),
    }
    print(f"\nTest set ({len(test)} images, {sum(len(i['gt']) for i in test)} potholes)")
    print(f"{'Setting':<25}{'AP50':>7}{'AP75':>7}{'Recall':>8}")
    for name, s in rows.items():
        ap50, _, recall = evaluate(test, 0.5, **s)
        ap75 = evaluate(test, 0.75, **s)[0]
        print(f"{name:<25}{100 * ap50:7.1f}{100 * ap75:7.1f}{100 * recall[-1]:8.1f}")

    # extra numbers used in the text
    final = rows[f"Final (NMS {t_best})"]
    dets = [detect(img, **final) for img in test]
    _, precision, _ = average_precision(dets, [img["gt"] for img in test])
    n_confident = sum(int((s >= 0.5).sum()) for _, s in dets)
    covered = [iou(g, img["refined"]).max() >= 0.5 for img in test for g in img["gt"]]
    print(f"\nAP at IoU 0.8:                 {100 * evaluate(test, 0.8, **final)[0]:.1f}")
    print(f"Precision at score >= 0.5:     {100 * precision[n_confident - 1]:.1f}")
    print(f"Potholes covered by proposals: {100 * np.mean(covered):.1f}")

    # figure: before / after NMS on the test image with most confident boxes
    i = int(np.argmax([(img["scores"] >= 0.5).sum() for img in test]))
    img = test[i]
    image = np.asarray(PotholesDataset(split="test").load_image(i)[0])
    before =(img["refined"] if reg_best else img["proposals"]), img["scores"]
    after = dets[i]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    draw(axes[0], image, img["gt"], *before, f"Before NMS: {(before[1] >= 0.5).sum()} boxes")
    draw(axes[1], image, img["gt"], *after, f"After NMS: {(after[1] >= 0.5).sum()} boxes")
    fig.tight_layout()
    fig.savefig(OUT / "nms_example.png", dpi=150)
    print(f"Saved {OUT / 'nms_example.png'}")


if __name__ == "__main__":
    main()
