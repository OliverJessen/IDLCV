"""Scoring proposals of a whole image - the entry point Task 3 builds on.

Example (Task 3):

    from detector.model import load_checkpoint
    from detector.inference import score_proposals

    model, cfg = load_checkpoint("results/classifier/resnet18/best.pt", device)
    scores, refined = score_proposals(model, image_np, proposals, cfg, device)
    # scores[i]  = P(pothole) for proposal i
    # refined[i] = proposal i after box regression (= proposal if no regression head)
    # -> NMS on (refined, scores) -> AP
"""
import numpy as np
import torch

from detector.boxes import decode_boxes
from detector.data import crop_and_warp, to_tensor


@torch.no_grad()
def score_proposals(model, image, boxes, cfg, device="cpu", batch_size=256):
    image = np.asarray(image, dtype=np.uint8)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0, np.float32), boxes

    model.eval()
    scores, deltas = [], []
    for start in range(0, len(boxes), batch_size):
        batch = torch.stack([
            to_tensor(crop_and_warp(image, b, cfg["crop_size"], cfg["context"]))
            for b in boxes[start:start + batch_size]
        ]).to(device)
        logits, d = model(batch)
        scores.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        if d is not None:
            deltas.append(d.float().cpu().numpy())

    scores = np.concatenate(scores)
    if deltas:
        h, w = image.shape[:2]
        refined = decode_boxes(boxes, np.concatenate(deltas), image_size=(w, h))
    else:
        refined = boxes.copy()
    return scores, refined
