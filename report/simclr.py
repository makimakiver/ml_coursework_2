"""
simclr.py — SimCLR self-supervised pretraining (TPCDC Step 1).

Architecture  : ResNet18 backbone (CIFAR-adapted) + MLP projection head
Loss          : NT-Xent (InfoNCE) contrastive loss
Output        : Trained backbone whose L2-normalised 512-dim penultimate
                layer is used as the embedding space for SCAN clustering.

Hyperparameters from Appendix F.1:
  - 500 epochs (set epochs=10 for a debug run)
  - SGD, momentum=0.9, lr=0.4, cosine LR decay, weight_decay=1e-4
  - batch_size=512
  - Temperature τ=0.5 (standard SimCLR value)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ---------------------------------------------------------------------------
# 1. CIFAR-adapted ResNet18
# ---------------------------------------------------------------------------

class ResNet18CIFAR(nn.Module):
    """
    ResNet18 adapted for 32x32 CIFAR images.

    Standard ResNet18 starts with Conv(7x7, stride=2) + MaxPool(stride=2),
    reducing a 32x32 input to 8x8 before the residual blocks — too aggressive.
    Following the SCAN / SimCLR CIFAR convention, we replace the stem with
    Conv(3x3, stride=1) and remove the max-pool, so spatial resolution is
    preserved through the early layers.

    The penultimate layer (before the final FC) outputs 512-dim features.
    """

    def __init__(self):
        super().__init__()
        base = models.resnet18(weights=None)

        # Replace 7x7 stem with 3x3, stride=1 for small images
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        # Remove max-pool
        base.maxpool = nn.Identity()

        # Keep everything up to (but not including) the final classifier
        self.encoder = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,   # Identity — kept for structural clarity
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
            base.avgpool,   # Global average pool → (B, 512, 1, 1)
        )
        # 512-dim penultimate output
        self.feat_dim = 512

    def forward(self, x):
        h = self.encoder(x)
        h = torch.flatten(h, 1)   # (B, 512)
        return h


# ---------------------------------------------------------------------------
# 2. SimCLR model = backbone + projection head
# ---------------------------------------------------------------------------

class SimCLR(nn.Module):
    """
    Full SimCLR model.

    During pretraining the projection head maps 512 → 128 and is used
    for the NT-Xent loss.  After pretraining it is discarded; only the
    backbone's 512-dim output is used as the embedding.
    """

    def __init__(self):
        super().__init__()
        self.backbone = ResNet18CIFAR()
        # Two-layer MLP projection head (from SimCLR paper)
        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128),
        )

    def forward(self, x):
        h = self.backbone(x)            # (B, 512)
        z = self.projector(h)           # (B, 128)
        z = F.normalize(z, dim=1)       # L2-normalise projection
        return z

    def get_embedding(self, x):
        """Return L2-normalised 512-dim backbone features (used after pretraining)."""
        h = self.backbone(x)
        return F.normalize(h, dim=1)


# ---------------------------------------------------------------------------
# 3. NT-Xent loss
# ---------------------------------------------------------------------------

def nt_xent_loss(z1, z2, temperature=0.5):
    """
    NT-Xent (Normalised Temperature-scaled Cross Entropy) loss.

    Args:
        z1, z2 : L2-normalised projections, each of shape (N, D)
        temperature : scalar τ (default 0.5)

    For a batch of N images we have 2N augmented samples.
    The positive pair for sample i is its other augmented view.
    All other 2N-2 samples in the batch are treated as negatives.
    """
    N = z1.size(0)
    z = torch.cat([z1, z2], dim=0)                    # (2N, D)

    # Cosine similarity matrix (already normalised, so this is dot product)
    sim = torch.mm(z, z.t()) / temperature             # (2N, 2N)

    # Mask out self-similarity on the diagonal
    mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim.masked_fill_(mask, float('-inf'))

    # Positive indices: for i in [0,N) the positive is i+N, and vice versa
    labels = torch.cat([
        torch.arange(N, 2 * N),
        torch.arange(0, N),
    ]).to(z.device)                                    # (2N,)

    loss = F.cross_entropy(sim, labels)
    return loss


# ---------------------------------------------------------------------------
# 4. Training loop
# ---------------------------------------------------------------------------

def train_simclr(train_loader, epochs=500, lr=0.4, momentum=0.9,
                 weight_decay=1e-4, temperature=0.5, device=None,
                 save_path="simclr.pth"):
    """
    Train SimCLR on the two-view DataLoader and save the backbone weights.

    Args:
        train_loader : get_simclr_loader output (yields view1, view2, label)
        epochs       : 500 for full run; set lower for debug
        save_path    : path to save the trained backbone state dict

    Returns:
        model : trained SimCLR (backbone + projector)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[SimCLR] Training on {device} for {epochs} epochs")

    model = SimCLR().to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=False,          # SimCLR uses plain SGD momentum
    )
    # Cosine annealing LR scheduler (Appendix F.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for view1, view2, _ in train_loader:
            view1, view2 = view1.to(device), view2.to(device)

            z1 = model(view1)
            z2 = model(view2)
            loss = nt_xent_loss(z1, z2, temperature=temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()

        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch [{epoch:>4}/{epochs}]  loss={avg_loss:.4f}"
                  f"  lr={scheduler.get_last_lr()[0]:.5f}")

    # Save backbone only (projection head is discarded after pretraining)
    torch.save(model.backbone.state_dict(), save_path)
    print(f"[SimCLR] Backbone saved to {save_path}")
    return model


# ---------------------------------------------------------------------------
# 5. Embedding extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_embeddings(model, loader, device=None):
    """
    Extract L2-normalised 512-dim backbone embeddings for the full dataset.

    Args:
        model  : SimCLR instance (after training) or ResNet18CIFAR loaded from ckpt
        loader : get_embedding_loader output (yields img, label) with shuffle=False

    Returns:
        embeddings : torch.Tensor of shape (N, 512), L2-normalised
        labels     : torch.Tensor of shape (N,) — ground-truth labels
                     (not used by TPCDC but useful for sanity checks)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    model.eval()
    all_emb, all_lbl = [], []

    for imgs, lbls in loader:
        imgs = imgs.to(device)
        emb = model.get_embedding(imgs)   # (B, 512), L2-normalised
        all_emb.append(emb.cpu())
        all_lbl.append(lbls)

    embeddings = torch.cat(all_emb, dim=0)   # (N, 512)
    labels     = torch.cat(all_lbl, dim=0)   # (N,)
    print(f"[SimCLR] Extracted embeddings: {embeddings.shape}")
    return embeddings, labels
