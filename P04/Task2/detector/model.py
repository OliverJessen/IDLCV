"""CNN that classifies a proposal crop into N+1 classes (here: background, pothole)
and, optionally, regresses a box correction (used by Task 3)."""
import torch
import torch.nn as nn
import torchvision

CLASS_NAMES = ["background", "pothole"]  # N = 1 object class + 1 background class


def _backbone(name, pretrained):
    if name == "simple":
        # Small CNN trained from scratch - baseline to compare against fine-tuning
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        return features, 256

    builders = {
        "resnet18": (torchvision.models.resnet18, "IMAGENET1K_V1"),
        "resnet34": (torchvision.models.resnet34, "IMAGENET1K_V1"),
        "resnet50": (torchvision.models.resnet50, "IMAGENET1K_V2"),
        "efficientnet_b0": (torchvision.models.efficientnet_b0, "IMAGENET1K_V1"),
    }
    if name not in builders:
        raise ValueError(f"Unknown backbone {name}")

    fn, weights = builders[name]
    net = fn(weights=weights if pretrained else None)

    if name.startswith("resnet"):
        dim = net.fc.in_features
        net.fc = nn.Identity()
    else:
        dim = net.classifier[-1].in_features
        net.classifier = nn.Identity()
    return net, dim


class ProposalClassifier(nn.Module):

    def __init__(self, backbone="resnet18", num_classes=len(CLASS_NAMES),
                 pretrained=True, bbox_reg=True, dropout=0.3):
        super().__init__()
        self.backbone, dim = _backbone(backbone, pretrained)
        self.dropout = nn.Dropout(dropout)
        self.cls_head = nn.Linear(dim, num_classes)
        # class-agnostic box regression (only one object class anyway)
        self.bbox_head = nn.Linear(dim, 4) if bbox_reg else None
        if self.bbox_head is not None:
            nn.init.normal_(self.bbox_head.weight, std=0.001)
            nn.init.zeros_(self.bbox_head.bias)

    def forward(self, x):
        f = self.dropout(self.backbone(x))
        logits = self.cls_head(f)
        deltas = self.bbox_head(f) if self.bbox_head is not None else None
        return logits, deltas


def save_checkpoint(path, model, config, extra=None):
    torch.save({"state_dict": model.state_dict(), "config": config, **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    """Rebuild the model from a checkpoint saved by train_classifier.py."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = ProposalClassifier(backbone=cfg["backbone"], pretrained=False,
                               bbox_reg=cfg["bbox_reg"], dropout=cfg.get("dropout", 0.3))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, cfg
