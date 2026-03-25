"""
classifier.py — Downstream supervised classifier (TPCDC evaluation).

Trains a ResNet18 from scratch on the B labeled examples selected by
Algorithm 1 (or the random baseline), then evaluates on the CIFAR-10
test set.

Hyperparameters from Appendix F.2.1:
  - ResNet18, re-initialised from scratch between AL iterations
  - SGD + Nesterov momentum, momentum=0.9
  - Initial LR = 0.025, cosine LR decay
  - Augmentations: random crop + horizontal flip  (eval_transform in data.py)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from simclr import ResNet18CIFAR


# ---------------------------------------------------------------------------
# 1. Downstream classifier model
# ---------------------------------------------------------------------------

class DownstreamClassifier(nn.Module):
    """
    ResNet18-CIFAR backbone + linear classification head.

    Always initialised from scratch — SimCLR weights are NOT reused here.
    This follows Appendix F.2.1: "re-initialised weights between iterations."
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.backbone = ResNet18CIFAR()                       # 512-dim output
        self.fc       = nn.Linear(self.backbone.feat_dim, num_classes)

    def forward(self, x):
        h   = self.backbone(x)    # (B, 512)
        out = self.fc(h)          # (B, num_classes) — logits
        return out


# ---------------------------------------------------------------------------
# 2. Training loop
# ---------------------------------------------------------------------------

def train_classifier(labeled_loader, num_classes=10, epochs=200,
                     lr=0.025, momentum=0.9, weight_decay=5e-4,
                     device=None):
    """
    Train a ResNet18 classifier from scratch on a small labeled set.

    Args:
        labeled_loader : get_labeled_loader output (yields img, label)
        num_classes    : 10 for CIFAR-10
        epochs         : training epochs (200 for CIFAR-10)
        lr             : initial learning rate (0.025 per Appendix F.2.1)
        momentum       : SGD momentum (0.9)
        weight_decay   : L2 regularisation (5e-4)
        device         : torch device

    Returns:
        model : trained DownstreamClassifier
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    model = DownstreamClassifier(num_classes=num_classes).to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=True,          # Appendix F.2.1: "Nesterov momentum"
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss, correct, total = 0.0, 0, 0

        for imgs, labels in labeled_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            logits = model(imgs)
            loss   = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct    += (logits.argmax(dim=1) == labels).sum().item()
            total      += labels.size(0)

        scheduler.step()

        train_acc = 100.0 * correct / total
        print(f"  Epoch [{epoch:>4}/{epochs}]  "
              f"loss={total_loss/len(labeled_loader):.4f}  "
              f"train_acc={train_acc:.1f}%  "
                  f"lr={scheduler.get_last_lr()[0]:.5f}")

    return model


# ---------------------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, test_loader, device=None):
    """
    Compute top-1 accuracy on the test set.

    Args:
        model       : trained DownstreamClassifier
        test_loader : DataLoader over 10k CIFAR-10 test images

    Returns:
        accuracy : float — percentage correct (0-100)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    model.eval()
    correct, total = 0, 0

    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits       = model(imgs)
        correct     += (logits.argmax(dim=1) == labels).sum().item()
        total       += labels.size(0)

    accuracy = 100.0 * correct / total
    return accuracy
