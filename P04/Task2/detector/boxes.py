"""Bounding-box helpers shared by Task 2 (training) and Task 3 (testing).

Boxes are always (xmin, ymin, xmax, ymax) in original-image pixel coordinates,
the same convention as Task 1.
"""
import numpy as np

# R-CNN / Fast R-CNN normalisation of the regression targets
BBOX_STDS = np.array([0.1, 0.1, 0.2, 0.2], dtype=np.float32)


def encode_boxes(proposals, gt_boxes):
    """Regression targets (tx, ty, tw, th) that move `proposals` onto `gt_boxes`."""
    proposals = np.asarray(proposals, dtype=np.float32).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)

    pw = np.maximum(proposals[:, 2] - proposals[:, 0], 1.0)
    ph = np.maximum(proposals[:, 3] - proposals[:, 1], 1.0)
    px = proposals[:, 0] + 0.5 * pw
    py = proposals[:, 1] + 0.5 * ph

    gw = np.maximum(gt_boxes[:, 2] - gt_boxes[:, 0], 1.0)
    gh = np.maximum(gt_boxes[:, 3] - gt_boxes[:, 1], 1.0)
    gx = gt_boxes[:, 0] + 0.5 * gw
    gy = gt_boxes[:, 1] + 0.5 * gh

    targets = np.stack([
        (gx - px) / pw,
        (gy - py) / ph,
        np.log(gw / pw),
        np.log(gh / ph),
    ], axis=1)

    return (targets / BBOX_STDS).astype(np.float32)


def decode_boxes(proposals, deltas, image_size=None):
    """Inverse of `encode_boxes`. `image_size` = (width, height) clips the output."""
    proposals = np.asarray(proposals, dtype=np.float32).reshape(-1, 4)
    deltas = np.asarray(deltas, dtype=np.float32).reshape(-1, 4) * BBOX_STDS

    pw = np.maximum(proposals[:, 2] - proposals[:, 0], 1.0)
    ph = np.maximum(proposals[:, 3] - proposals[:, 1], 1.0)
    px = proposals[:, 0] + 0.5 * pw
    py = proposals[:, 1] + 0.5 * ph

    # Avoid exp overflow for extreme predictions
    dw = np.clip(deltas[:, 2], -4.0, 4.0)
    dh = np.clip(deltas[:, 3], -4.0, 4.0)

    cx = px + deltas[:, 0] * pw
    cy = py + deltas[:, 1] * ph
    w = pw * np.exp(dw)
    h = ph * np.exp(dh)

    boxes = np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=1)

    if image_size is not None:
        width, height = image_size
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)

    return boxes
