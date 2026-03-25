"""
scan.py — SCAN clustering head (TPCDC Step 1b).

Pipeline:
  1. Build K-nearest-neighbour graph on L2-normalised SimCLR embeddings
  2. Train a linear clustering head using the SCAN loss
  3. Extract cluster assignments for the full dataset

Key points from Appendix F.1:
  - Only Step 1 of SCAN is trained (no pseudo-label / self-label refinement)
  - Number of clusters K = min(|L_prev| + B, max_clusters)
  - max_clusters = 500 for CIFAR-10
  - KNN graph uses K=20 neighbours (same K used for typicality later)

SCAN loss (Van Gansbeke et al. 2020):
  L = -1/|D| * sum_x [ 1/K * sum_{x' in N(x)} p(x) . log p(x') ]
      - lambda * H( mean_x p(x) )

  where p(x) = softmax( head( embedding[x] ) )
        N(x) = K nearest neighbours of x in embedding space
        H    = entropy (encourages uniform cluster usage)
        lambda = 2.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# 1. KNN graph construction
# ---------------------------------------------------------------------------

def build_knn_graph(embeddings, k=20, batch_size=1024):
    """
    Compute the K nearest neighbours for every sample in the dataset.

    Uses cosine similarity (embeddings are already L2-normalised, so
    cosine similarity = dot product).

    Args:
        embeddings : torch.Tensor (N, D), L2-normalised
        k          : number of neighbours per sample
        batch_size : number of queries processed at once (controls memory)

    Returns:
        neighbours : torch.LongTensor (N, k) — indices of K nearest neighbours
                     for each sample (self is excluded)
    """
    N = embeddings.size(0)
    neighbours = torch.zeros(N, k, dtype=torch.long)

    # Process in batches to avoid OOM on large N
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        # Dot product = cosine similarity (embeddings are L2-normalised)
        sim = torch.mm(embeddings[start:end], embeddings.t())  # (batch, N)
        # Set self-similarity to -inf so self is never a neighbour
        for i in range(end - start):
            sim[i, start + i] = -float('inf')
        # Top-k highest similarity = nearest neighbours
        _, idx = sim.topk(k, dim=1)                            # (batch, k)
        neighbours[start:end] = idx

    print(f"[SCAN] KNN graph built: {N} samples, K={k} neighbours each")
    return neighbours


# ---------------------------------------------------------------------------
# 2. Clustering head
# ---------------------------------------------------------------------------

class ClusteringHead(nn.Module):
    """
    Linear clustering head: embedding -> soft cluster assignment.

    Input  : L2-normalised embedding of shape (B, feat_dim)
    Output : softmax probabilities over num_clusters, shape (B, num_clusters)
    """

    def __init__(self, feat_dim=512, num_clusters=10):
        super().__init__()
        self.fc = nn.Linear(feat_dim, num_clusters)

    def forward(self, x):
        return F.softmax(self.fc(x), dim=1)


# ---------------------------------------------------------------------------
# 3. SCAN loss
# ---------------------------------------------------------------------------

def scan_loss(probs, neighbour_probs, lam=2.0):
    """
    SCAN loss from Van Gansbeke et al. (2020).

    L = -mean_x [ mean_{x' in N(x)} sum_c p_c(x) * log p_c(x') ]
        - lambda * H( mean_x p(x) )

    Args:
        probs           : (B, C) softmax predictions for anchor samples
        neighbour_probs : (B, K, C) softmax predictions for their K neighbours
        lam             : entropy regularisation weight (default 2.0)

    Returns:
        scalar loss
    """
    # Consistency term: p(x) . log p(neighbour) averaged over K neighbours
    # probs:           (B, C)   -> unsqueeze -> (B, 1, C)
    # neighbour_probs: (B, K, C)
    # dot product per neighbour: sum over C -> (B, K)
    consistency = (probs.unsqueeze(1) * torch.log(neighbour_probs + 1e-8)).sum(dim=2)
    consistency_loss = -consistency.mean()  # average over B and K

    # Entropy term: entropy of the mean prediction across the batch
    # Maximising H(mean p) prevents all samples collapsing to one cluster
    mean_p = probs.mean(dim=0)                        # (C,)
    entropy = -(mean_p * torch.log(mean_p + 1e-8)).sum()
    entropy_loss = -lam * entropy                      # we maximise entropy -> subtract

    return consistency_loss + entropy_loss


# ---------------------------------------------------------------------------
# 4. Training loop
# ---------------------------------------------------------------------------

def train_scan(embeddings, neighbours, num_clusters, epochs=100,
               lr=1e-3, lam=2.0, batch_size=512, device=None,
               save_path="scan_head.pth"):
    """
    Train the SCAN clustering head.

    Args:
        embeddings   : torch.Tensor (N, 512), L2-normalised SimCLR features
        neighbours   : torch.LongTensor (N, K) from build_knn_graph
        num_clusters : K clusters (= min(|L_prev| + B, max_clusters))
        epochs       : training epochs (100 is sufficient for SCAN head)
        lr           : learning rate for Adam optimiser
        lam          : entropy regularisation weight
        batch_size   : samples per mini-batch
        save_path    : where to save the trained head state dict

    Returns:
        head : trained ClusteringHead
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[SCAN] Training clustering head on {device} "
          f"| clusters={num_clusters} | epochs={epochs}")

    N, D = embeddings.shape
    K = neighbours.size(1)

    embeddings = embeddings.to(device)
    neighbours = neighbours.to(device)

    head = ClusteringHead(feat_dim=D, num_clusters=num_clusters).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)

    head.train()
    indices = torch.arange(N)
    loss_history = []

    for epoch in range(1, epochs + 1):
        # Shuffle sample order each epoch
        perm = torch.randperm(N)
        total_loss = 0.0
        num_batches = 0

        for start in range(0, N, batch_size):
            batch_idx = perm[start: start + batch_size].to(device)

            # Anchor embeddings and their predictions
            anchor_emb  = embeddings[batch_idx]               # (B, D)
            anchor_prob = head(anchor_emb)                    # (B, C)

            # Neighbour embeddings and their predictions
            nb_idx  = neighbours[batch_idx]                   # (B, K)
            nb_emb  = embeddings[nb_idx.view(-1)].view(
                          nb_idx.size(0), K, D)               # (B, K, D)
            nb_prob = head(nb_emb.view(-1, D)).view(
                          nb_idx.size(0), K, num_clusters)    # (B, K, C)

            loss = scan_loss(anchor_prob, nb_prob, lam=lam)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        loss_history.append(avg_loss)
        print(f"  Epoch [{epoch:>4}/{epochs}]  loss={avg_loss:.4f}")

    torch.save(head.state_dict(), save_path)
    print(f"[SCAN] Clustering head saved to {save_path}")
    return head, loss_history


# ---------------------------------------------------------------------------
# 5. Extract cluster assignments
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_cluster_assignments(head, embeddings, batch_size=1024, device=None):
    """
    Run the trained clustering head over all embeddings and return hard
    cluster assignments (argmax of softmax output).

    Args:
        head       : trained ClusteringHead
        embeddings : torch.Tensor (N, D)

    Returns:
        assignments : torch.LongTensor (N,) — cluster index per sample
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    head.eval()
    embeddings = embeddings.to(device)
    all_assignments = []

    for start in range(0, embeddings.size(0), batch_size):
        batch = embeddings[start: start + batch_size]
        probs = head(batch)                          # (B, C)
        assignments = probs.argmax(dim=1).cpu()      # (B,)
        all_assignments.append(assignments)

    assignments = torch.cat(all_assignments, dim=0)  # (N,)
    print(f"[SCAN] Cluster assignments: {assignments.shape} "
          f"| unique clusters used: {assignments.unique().numel()}")
    return assignments


# ---------------------------------------------------------------------------
# 6. Convenience: compute num_clusters from budget
# ---------------------------------------------------------------------------

def compute_num_clusters(budget, labeled_so_far=0, max_clusters=500):
    """
    K = min(|L_prev| + B, max_clusters)   (Appendix F.1)

    Args:
        budget         : B — number of new labels to query
        labeled_so_far : |L_prev| — already labeled examples (0 for initial pool)
        max_clusters   : cap to prevent over-clustering (500 for CIFAR-10)

    Returns:
        int
    """
    return min(labeled_so_far + budget, max_clusters)
