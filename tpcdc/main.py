"""
main.py — TPCRP baseline pipeline (Task 1).

Implements TPC_RP from "Active Learning on a Budget" (Hacohen et al., 2022):
  Step 1: SimCLR self-supervised representation learning
  Step 2: K-means clustering (K = B clusters)
  Step 3: Typicality-based sample selection (Algorithm 1)

Compares TPCRP against a random selection baseline at budgets B=10 and B=50.
Results are saved to logs/ as a timestamped JSON file.

See main_modification.py for the Task 3 SCAN-based modification.

Usage:
    python main.py                        # full run (500 SimCLR epochs)
    python main.py --debug                # fast debug run (10/20 epochs)
    python main.py --epochs-simclr 100   # custom SimCLR epochs (recommended on MPS)
    python main.py --skip-simclr         # load existing simclr.pth, skip pretraining
"""

import argparse
import datetime
import json
import os

import numpy as np
import torch
from classifier import evaluate, train_classifier
from data import (
    get_cifar10,
    get_embedding_loader,
    get_labeled_loader,
    get_simclr_loader,
)
from simclr import ResNet18CIFAR, SimCLR, extract_embeddings, train_simclr
from typiclust import select_random, select_samples

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_log(log, log_dir="logs"):
    """Save experiment log as a JSON file with a timestamp."""
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(log_dir, f"run_{ts}.json")
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"\n[Log] Saved to {path}")
    return path


def print_banner(text):
    line = "=" * 60
    print(f"\n{line}\n  {text}\n{line}")


def run_experiment(
    label, train_raw, test_loader, selected_indices, budget, epochs_cls, device
):
    """Train classifier on selected_indices and return test accuracy."""
    print(
        f"\n[Classifier] {label} | B={budget} | "
        f"training on {len(selected_indices)} samples"
    )
    labeled_loader = get_labeled_loader(
        train_raw,
        selected_indices,
        batch_size=min(64, len(selected_indices)),
        device=device,
    )
    model = train_classifier(
        labeled_loader, num_classes=10, epochs=epochs_cls, device=device
    )
    acc = evaluate(model, test_loader, device=device)
    print(f"[Result] {label} | B={budget} | Test accuracy: {acc:.2f}%")
    return acc


# ---------------------------------------------------------------------------
# K-means (pure PyTorch — avoids sklearn/OpenBLAS segfaults on macOS)
# ---------------------------------------------------------------------------


def kmeans_torch(embeddings, n_clusters, seed=42, max_iter=300, tol=1e-4):
    """
    K-means clustering implemented in PyTorch (CPU).
    Avoids sklearn/OpenBLAS segfaults on Apple Silicon.

    Args:
        embeddings : torch.Tensor (N, D), L2-normalised
        n_clusters : number of clusters K
        seed       : random seed
        max_iter   : maximum iterations
        tol        : convergence threshold on centroid shift

    Returns:
        assignments : torch.LongTensor (N,) — cluster index per sample
    """
    torch.manual_seed(seed)
    N, D = embeddings.shape
    emb = embeddings.cpu().float()

    # K-means++ initialisation: pick first centroid randomly, then
    # each subsequent centroid with probability proportional to squared
    # distance from the nearest already-chosen centroid.
    idx = torch.randint(N, (1,)).item()
    centroids = emb[idx].unsqueeze(0)  # (1, D)

    for _ in range(1, n_clusters):
        # Squared distance from each point to its nearest centroid
        dists = torch.cdist(emb, centroids)  # (N, k)
        min_d2 = dists.min(dim=1).values ** 2  # (N,)
        probs = min_d2 / min_d2.sum()
        next_idx = torch.multinomial(probs, 1).item()
        centroids = torch.cat([centroids, emb[next_idx].unsqueeze(0)], dim=0)

    # Lloyd iterations
    assignments = torch.zeros(N, dtype=torch.long)
    for it in range(max_iter):
        # Assign each point to nearest centroid
        dists = torch.cdist(emb, centroids)  # (N, K)
        new_assign = dists.argmin(dim=1)  # (N,)

        # Update centroids
        new_centroids = torch.zeros_like(centroids)
        for k in range(n_clusters):
            mask = new_assign == k
            if mask.sum() > 0:
                new_centroids[k] = emb[mask].mean(dim=0)
            else:
                new_centroids[k] = centroids[k]  # keep old if empty

        shift = (new_centroids - centroids).norm(dim=1).max().item()
        centroids = new_centroids
        assignments = new_assign

        if shift < tol:
            print(f"[K-means] Converged at iteration {it + 1}")
            break
    else:
        print(f"[K-means] Reached max_iter={max_iter}")

    return assignments


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="TPCDC on CIFAR-10")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Short debug run: fewer epochs, quick validation",
    )
    parser.add_argument(
        "--skip-simclr",
        action="store_true",
        help="Skip SimCLR training and load simclr.pth",
    )
    parser.add_argument(
        "--data-root", default="./data", help="Directory to download CIFAR-10 into"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--epochs-simclr",
        type=int,
        default=None,
        help="Override SimCLR epochs (paper=500, MPS sweet spot=100)",
    )
    parser.add_argument(
        "--epochs-cls",
        type=int,
        default=None,
        help="Override classifier epochs (default=200)",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Debug config — fast end-to-end validation
    if args.debug:
        simclr_epochs = 10
        cls_epochs = 20
        budgets = [10, 50]
        print("[DEBUG MODE] epochs: simclr=10, classifier=20")
    else:
        simclr_epochs = 500
        cls_epochs = 200
        budgets = [10, 50]

    # CLI overrides take priority over defaults and debug values
    if args.epochs_simclr is not None:
        simclr_epochs = args.epochs_simclr
    if args.epochs_cls is not None:
        cls_epochs = args.epochs_cls

    print(f"Epochs — SimCLR: {simclr_epochs} | Classifier: {cls_epochs}")

    log = {
        "timestamp": datetime.datetime.now().isoformat(),
        "seed": args.seed,
        "epochs_simclr": simclr_epochs,
        "epochs_cls": cls_epochs,
        "budgets": budgets,
        "runs": {},
    }

    # ------------------------------------------------------------------
    # Phase 1: Data
    # ------------------------------------------------------------------
    print_banner("Phase 1: Loading CIFAR-10")
    train_raw, test_loader = get_cifar10(data_root=args.data_root)
    print(f"Train pool: {len(train_raw)} images | Test: 10,000 images")

    # ------------------------------------------------------------------
    # Phase 2: SimCLR pretraining
    # ------------------------------------------------------------------
    print_banner("Phase 2: SimCLR Pretraining (Step 1a)")
    simclr_path = "simclr.pth"

    if args.skip_simclr and os.path.exists(simclr_path):
        print(f"[SimCLR] Loading backbone from {simclr_path}")
        simclr_model = SimCLR()
        simclr_model.backbone.load_state_dict(
            torch.load(simclr_path, map_location=device)
        )
        simclr_model = simclr_model.to(device)
    else:
        simclr_loader = get_simclr_loader(train_raw, batch_size=512, device=device)
        simclr_model = train_simclr(
            simclr_loader,
            epochs=simclr_epochs,
            device=device,
            save_path=simclr_path,
        )

    # ------------------------------------------------------------------
    # Phase 3: Extract embeddings
    # ------------------------------------------------------------------
    print_banner("Phase 3: Extracting Embeddings")
    embed_loader = get_embedding_loader(train_raw, batch_size=512, device=device)
    embeddings, labels = extract_embeddings(simclr_model, embed_loader, device=device)
    # embeddings: (50000, 512), L2-normalised, on CPU

    # ------------------------------------------------------------------
    # Phases 4-7: K-means clustering + selection + evaluation per budget
    # ------------------------------------------------------------------
    # TPCRP (TPC_RP) uses K-means with K=B clusters for initial pool
    # selection (L0=∅).  We run clustering separately per budget so
    # each experiment uses the correct number of clusters.
    # ------------------------------------------------------------------
    results = {}  # (method, B) -> accuracy

    for B in budgets:
        print_banner(f"Phase 4: K-means Clustering | B={B} clusters")

        cluster_assignments = kmeans_torch(embeddings, n_clusters=B, seed=args.seed)
        print(
            f"[K-means] {cluster_assignments.unique().numel()} clusters populated "
            f"(requested {B})"
        )

        print_banner(f"Phase 5: Sample Selection | B={B}")

        # --- TPCRP selection ---
        tpcrp_indices = select_samples(
            embeddings,
            cluster_assignments,
            budget=B,
            min_cluster_size=5,
            global_k=20,
            device=device,
        )
        print(f"[TPCRP] Selected indices (B={B}): {tpcrp_indices}")

        # --- Random baseline selection ---
        random_indices = select_random(
            total_samples=len(train_raw), budget=B, seed=args.seed
        )
        print(f"[Random] Selected indices (B={B}): {random_indices}")

        print_banner(f"Phase 6: Classifier Training & Evaluation | B={B}")

        tpcrp_acc = run_experiment(
            "TPCRP", train_raw, test_loader, tpcrp_indices, B, cls_epochs, device
        )
        random_acc = run_experiment(
            "Random", train_raw, test_loader, random_indices, B, cls_epochs, device
        )

        results[("TPCRP", B)] = tpcrp_acc
        results[("Random", B)] = random_acc

        log["runs"][f"B={B}"] = {
            "n_clusters": int(cluster_assignments.unique().numel()),
            "tpcrp_indices": tpcrp_indices,
            "random_indices": random_indices,
            "tpcrp_acc": round(tpcrp_acc, 4),
            "random_acc": round(random_acc, 4),
            "gain_pp": round(tpcrp_acc - random_acc, 4),
        }

    # ------------------------------------------------------------------
    # Final results printout
    # ------------------------------------------------------------------
    print_banner("FINAL RESULTS — TPCRP vs Random Baseline")
    print(f"{'Budget':>8}  {'Method':>10}  {'Test Accuracy':>14}")
    print("-" * 38)
    for B in budgets:
        for method in ["TPCRP", "Random"]:
            acc = results[(method, B)]
            print(f"{B:>8}  {method:>10}  {acc:>13.2f}%")
        print()

    print("Expected: TPCRP >> Random in the low-budget regime (Section 4.2.1)")

    save_log(log)


if __name__ == "__main__":
    main()
