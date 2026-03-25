"""
typiclust.py — Typicality computation and Algorithm 1 sample selection (TPCDC Steps 2-3).

Typicality (Equation 4):
    Typicality(x) = ( (1/K) * sum_{x_i in KNN(x)} ||x - x_i||_2 )^{-1}
    where K = min(20, cluster_size)

    Higher typicality = smaller average distance to neighbours = denser region = more representative.

Algorithm 1 selection loop (Appendix F.1 exact):
    repeat until |Queries| == B:
        1. candidates  = clusters with size > 5
        2. min_labeled = minimum labeled count among candidates
        3. eligible    = candidates where labeled_count == min_labeled
        4. selected    = largest cluster in eligible (by cluster size)
        5. pick point with highest Typicality in selected cluster
        6. add to Queries, increment labeled_count for that cluster
"""

import torch
import numpy as np


# ---------------------------------------------------------------------------
# 1. Typicality computation
# ---------------------------------------------------------------------------

def compute_typicality(embeddings, cluster_assignments, cluster_id,
                       global_k=20, batch_size=512, device=None):
    """
    Compute Typicality for every point in a given cluster.

    Typicality(x) = ( (1/K) * sum_{x_i in KNN(x)} ||x - x_i||_2 )^{-1}
    K = min(global_k, cluster_size)   — Appendix F.1

    KNN is computed over the FULL embedding space (not just within the cluster),
    as typicality measures density in the global representation space.

    Args:
        embeddings         : torch.Tensor (N, D), L2-normalised, full dataset
        cluster_assignments: torch.LongTensor (N,), cluster index per sample
        cluster_id         : int, which cluster to evaluate
        global_k           : max neighbours to use (default 20)
        batch_size         : number of queries processed at once

    Returns:
        typicality : torch.Tensor (cluster_size,) — typicality score per point
        cluster_indices : torch.LongTensor (cluster_size,) — dataset indices of
                          points in this cluster (same order as typicality)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    # Indices of points belonging to this cluster
    cluster_mask    = (cluster_assignments == cluster_id)
    cluster_indices = cluster_mask.nonzero(as_tuple=True)[0]  # (cluster_size,)
    cluster_size    = cluster_indices.numel()

    # K = min(20, cluster_size) per Appendix F.1
    K = min(global_k, cluster_size)

    cluster_emb = embeddings[cluster_indices].to(device)  # (cluster_size, D)
    all_emb     = embeddings.to(device)                   # (N, D)

    avg_distances = torch.zeros(cluster_size, device=device)

    # Compute pairwise L2 distances from each cluster point to all N points
    # and take the K nearest (excluding self)
    for start in range(0, cluster_size, batch_size):
        end       = min(start + batch_size, cluster_size)
        batch_emb = cluster_emb[start:end]                # (B, D)

        # L2 distance: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y
        # Since embeddings are L2-normalised: ||x||^2 = ||y||^2 = 1
        # so ||x - y||^2 = 2 - 2 * x.y  ->  ||x - y|| = sqrt(2 - 2*x.y)
        dot = torch.mm(batch_emb, all_emb.t())            # (B, N)
        sq  = (2.0 - 2.0 * dot).clamp(min=0.0)           # numerical safety
        dist = sq.sqrt()                                   # (B, N)

        # Mask out self-distances: global index of each batch point
        global_idx = cluster_indices[start:end].to(device)
        for i in range(end - start):
            dist[i, global_idx[i]] = float('inf')

        # K smallest distances
        knn_dist, _ = dist.topk(K, dim=1, largest=False)  # (B, K)
        avg_distances[start:end] = knn_dist.mean(dim=1)   # (B,)

    # Typicality = inverse of average distance (higher = denser = more typical)
    # Add small epsilon to prevent division by zero for identical points
    typicality = 1.0 / (avg_distances + 1e-8)             # (cluster_size,)

    return typicality.cpu(), cluster_indices.cpu()


# ---------------------------------------------------------------------------
# 2. Algorithm 1 — sample selection
# ---------------------------------------------------------------------------

def select_samples(embeddings, cluster_assignments, budget,
                   min_cluster_size=5, global_k=20, device=None):
    """
    Algorithm 1: select B typical and diverse samples (Appendix F.1 exact loop).

    Args:
        embeddings         : torch.Tensor (N, D), L2-normalised
        cluster_assignments: torch.LongTensor (N,) from SCAN
        budget             : B — number of samples to select
        min_cluster_size   : drop clusters smaller than this (default 5)
        global_k           : max neighbours for typicality (default 20)
        device             : torch device

    Returns:
        queries : list of int — dataset indices of the B selected samples
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    N           = embeddings.size(0)
    unique_ids  = cluster_assignments.unique().tolist()

    # --- Pre-compute cluster sizes -------------------------------------------
    cluster_size   = {}   # cluster_id -> number of points
    for cid in unique_ids:
        cluster_size[cid] = int((cluster_assignments == cid).sum().item())

    # --- Track labeled count per cluster (starts at 0 for initial selection) --
    labeled_count = {cid: 0 for cid in unique_ids}

    queries = []

    print(f"[TypiClust] Selecting {budget} samples from "
          f"{len(unique_ids)} clusters (min_size={min_cluster_size})")

    while len(queries) < budget:
        # Step 1: candidates = clusters with size > min_cluster_size
        candidates = [cid for cid in unique_ids
                      if cluster_size[cid] > min_cluster_size]

        if not candidates:
            print("[TypiClust] Warning: no valid candidates remaining. "
                  "Budget not fully met.")
            break

        # Step 2: minimum labeled count among candidates
        min_labeled = min(labeled_count[cid] for cid in candidates)

        # Step 3: eligible = candidates with fewest labeled points
        eligible = [cid for cid in candidates
                    if labeled_count[cid] == min_labeled]

        # Step 4: select the largest cluster among eligible
        selected_cid = max(eligible, key=lambda cid: cluster_size[cid])

        # Step 5: compute typicality for every point in selected cluster
        typicality, cluster_indices = compute_typicality(
            embeddings, cluster_assignments, selected_cid,
            global_k=global_k, device=device
        )

        # Step 6: pick the point with highest typicality
        # Exclude already-queried points
        best_local_idx = None
        sorted_by_typ  = typicality.argsort(descending=True)

        for local_idx in sorted_by_typ:
            global_idx = int(cluster_indices[local_idx].item())
            if global_idx not in queries:
                best_local_idx = local_idx
                best_global_idx = global_idx
                break

        if best_local_idx is None:
            # All points in this cluster already queried — treat as exhausted
            cluster_size[selected_cid] = 0
            continue

        queries.append(best_global_idx)
        labeled_count[selected_cid] += 1

        if len(queries) % max(1, budget // 5) == 0 or len(queries) == budget:
            print(f"  Selected {len(queries)}/{budget} "
                  f"| last cluster={selected_cid} "
                  f"(size={cluster_size[selected_cid]})")

    print(f"[TypiClust] Done. {len(queries)} samples selected.")
    return queries


# ---------------------------------------------------------------------------
# 3. Random baseline selection
# ---------------------------------------------------------------------------

def select_random(total_samples, budget, seed=42):
    """
    Uniformly random selection of B samples (baseline comparison).

    Args:
        total_samples : N — total pool size
        budget        : B — number of samples to select
        seed          : random seed for reproducibility

    Returns:
        list of int — B randomly chosen dataset indices
    """
    rng = np.random.default_rng(seed)
    indices = rng.choice(total_samples, size=budget, replace=False).tolist()
    print(f"[Random] Selected {len(indices)} samples (seed={seed})")
    return indices
