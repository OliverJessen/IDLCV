"""Data loading for the proposal classifier (Project 4.2, task 2).

Every training sample is one *proposal crop*: the region of the image inside a
Selective Search box (from Task 1), with a little context, warped to a fixed
size. Its label is 1 (pothole) or 0 (background), as assigned by
label_proposals.py. Proposals labelled -1 (IoU 0.3-0.5) are never used.

Class imbalance: about 1 positive per 30 negatives. It is handled in three ways:
  1. The ground-truth boxes themselves are added as extra positives (train only).
  2. BalancedProposalSampler draws, in every epoch, ALL positives plus
     `neg_ratio` x as many negatives, picked at random. Neg_ratio=3 gives the
     25 % positive batches used in Fast R-CNN. A new set of negatives is drawn
     every epoch, so the model still sees most of the background over training.
  3. Optionally, the loss can also be class-weighted (see train_classifier.py).
Validation uses ALL non-ignored proposals, i.e. the real class distribution.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from datasets.potholes import PotholesDataset, DATASET_ROOT
from detector.boxes import encode_boxes

LABELLED_DIR = Path("results/labelled_proposals")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_and_warp(image, box, size, context=0.0):
    """Crop `box` from an HxWx3 uint8 image and warp it to size x size.

    `context` enlarges the box by that fraction of its width/height on each
    side before cropping (R-CNN used ~16 px of context for 227 px crops).
    """
    height, width = image.shape[:2]
    xmin, ymin, xmax, ymax = [float(v) for v in box]

    bw, bh = xmax - xmin, ymax - ymin
    xmin -= context * bw
    xmax += context * bw
    ymin -= context * bh
    ymax += context * bh

    x0 = int(np.clip(np.floor(xmin), 0, width - 1))
    y0 = int(np.clip(np.floor(ymin), 0, height - 1))
    x1 = int(np.clip(np.ceil(xmax), x0 + 1, width))
    y1 = int(np.clip(np.ceil(ymax), y0 + 1, height))

    crop = image[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)


def to_tensor(crop):
    """uint8 HxWx3 RGB -> normalised float CxHxW tensor."""
    x = crop.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class ProposalCropDataset(Dataset):
    """All labelled proposals (label 0 or 1) of one split, as image crops.

    Images are decoded once and kept in RAM (the dataset is ~600 small
    images, well under 1 GB), so the crops are cheap to make on the fly.
    """

    def __init__(self, split, crop_size=224, context=0.1, train=False,
                 add_gt_boxes=None, data_root=DATASET_ROOT,
                 labelled_dir=LABELLED_DIR, max_images=None):

        self.crop_size = crop_size
        self.context = context
        self.train = train
        if add_gt_boxes is None:
            add_gt_boxes = train

        dataset = PotholesDataset(root=data_root, split=split)
        num_images = len(dataset) if max_images is None else min(max_images, len(dataset))

        self.images = []
        boxes, labels, targets, image_ids = [], [], [], []

        for idx in tqdm(range(num_images), desc=f"Loading {split} proposals"):
            filename = dataset.filenames[idx]
            path = Path(labelled_dir) / split / f"{Path(filename).stem}.npz"

            with np.load(path) as data:
                p_boxes = data["boxes"].astype(np.float32)
                p_labels = data["labels"].astype(np.int64)
                p_matched = data["matched_gt_boxes"].astype(np.float32)

            keep = p_labels >= 0  # drop the ignored IoU band
            p_boxes, p_labels, p_matched = p_boxes[keep], p_labels[keep], p_matched[keep]

            p_targets = np.zeros((len(p_boxes), 4), dtype=np.float32)
            pos = p_labels == 1
            if pos.any():
                p_targets[pos] = encode_boxes(p_boxes[pos], p_matched[pos])

            if add_gt_boxes:
                gt_boxes, _ = dataset.load_annotations(idx)
                if len(gt_boxes):
                    p_boxes = np.concatenate([p_boxes, gt_boxes.astype(np.float32)])
                    p_labels = np.concatenate([p_labels, np.ones(len(gt_boxes), dtype=np.int64)])
                    p_targets = np.concatenate([p_targets, np.zeros((len(gt_boxes), 4), np.float32)])

            image, _ = dataset.load_image(idx)
            self.images.append(np.asarray(image, dtype=np.uint8))

            boxes.append(p_boxes)
            labels.append(p_labels)
            targets.append(p_targets)
            image_ids.append(np.full(len(p_boxes), len(self.images) - 1, dtype=np.int64))

        self.filenames = dataset.filenames[:num_images]
        self.boxes = np.concatenate(boxes)
        self.labels = np.concatenate(labels)
        self.targets = np.concatenate(targets)
        self.image_ids = np.concatenate(image_ids)

    def __len__(self):
        return len(self.labels)

    def class_counts(self):
        return {"background": int((self.labels == 0).sum()), "pothole": int((self.labels == 1).sum())}

    def __getitem__(self, i):
        image = self.images[self.image_ids[i]]
        box = self.boxes[i]
        target = self.targets[i].copy()

        context = self.context
        if self.train:
            # small random change of the context = cheap scale/shift augmentation
            context = max(0.0, context + np.random.uniform(-0.05, 0.05))

        crop = crop_and_warp(image, box, self.crop_size, context)

        if self.train:
            if np.random.rand() < 0.5:
                crop = crop[:, ::-1]
                target[0] = -target[0]  # mirror the x-offset of the regression target
            # brightness / contrast jitter
            alpha = np.random.uniform(0.8, 1.2)
            beta = np.random.uniform(-20, 20)
            crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return to_tensor(crop), int(self.labels[i]), torch.from_numpy(target)


class BalancedProposalSampler(Sampler):
    """Every epoch: all positives + neg_ratio * #positives random negatives, shuffled."""

    def __init__(self, labels, neg_ratio=3.0, seed=0):
        self.pos = np.flatnonzero(labels == 1)
        self.neg = np.flatnonzero(labels == 0)
        self.num_neg = int(min(len(self.neg), round(neg_ratio * len(self.pos))))
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.pos) + self.num_neg

    def __iter__(self):
        neg = self.rng.choice(self.neg, size=self.num_neg, replace=False)
        idx = np.concatenate([self.pos, neg])
        self.rng.shuffle(idx)
        return iter(idx.tolist())
