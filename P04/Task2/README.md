# Project 4.2 – Proposal classifier (object detector)

Builds on Task 1 (`datasets/`, `utils/`, `splits.json`, `results/proposals/`, `results/labelled_proposals/`).
**Copy everything in this folder into `~/project4/`** (next to the Task 1 code) and run from there.

```
project4/
├── detector/
│   ├── data.py        # proposal-crop dataset + balanced sampler (class imbalance)
│   ├── model.py       # CNN: backbone + (N+1)-way classifier + box-regression head
│   ├── boxes.py       # box encoding/decoding for the regression head
│   ├── metrics.py     # accuracy, balanced accuracy, per-class accuracy, PR-AUC ...
│   └── inference.py   # score_proposals(): used by Task 3
├── train_classifier.py
├── evaluate_classifier.py
└── submit_train.sh
```

## Run on the HPC

```bash
cd ~/project4 && source ~/venv_1/bin/activate
pip install torch torchvision scikit-learn      # if not already in the venv
# download the ImageNet weights once (in case the GPU node has no internet):
python -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')"
bsub < submit_train.sh                           # ~2 h limit, normally much less
```

Quick check on a few images first:
`python train_classifier.py --epochs 1 --max-images 20 --workers 2 --run-name debug`

## What each assignment step maps to

| Step | Where | Choice |
|---|---|---|
| 1. CNN for N+1 classes | `detector/model.py` | ImageNet-pretrained ResNet-18; 2-way head (background, pothole) + class-agnostic box regression (R-CNN targets). `--backbone simple` = small CNN trained from scratch, as a baseline. |
| 2. Data loader + class imbalance | `detector/data.py` | Each proposal is cropped with 10 % context and warped to 224×224. Proposals in the 0.3–0.5 IoU band (label −1) are dropped. GT boxes are added as extra positives. Each epoch uses **all positives + 3× as many randomly drawn negatives** (25 % positives, as in Fast R-CNN), with new negatives every epoch. Optional `--class-weight`. Augmentation: horizontal flip, context jitter, brightness and contrast. |
| 3. Fine-tune | `train_classifier.py` | AdamW, lr 1e-4 for the backbone and 1e-3 for the heads, warm-up then cosine decay, mixed precision, 10 epochs. The best epoch is picked by validation PR-AUC. |
| 4. Classification accuracy on val | `evaluate_classifier.py` | Uses **all** 35k validation proposals at their real ratio (~1 : 27). Reports accuracy and the "always background" baseline (~96 %), balanced accuracy, accuracy per class, precision, F1, PR-AUC, the confusion matrix, the PR curve, a score histogram and example crops. |

Training data (Task 1 labels, 1000 proposals/img): train 10,543 pos / 332,701 neg / 12,924 ignored;
val 1,274 pos / 33,953 neg / 1,505 ignored.

## For Task 3

```python
from detector.model import load_checkpoint
from detector.inference import score_proposals
model, cfg = load_checkpoint("results/classifier/resnet18/best.pt", device)
scores, refined_boxes = score_proposals(model, image_np, proposals, cfg, device)
# -> NMS on (refined_boxes, scores) -> AP against test GT
```
