"""
main_modification.py — TPCRP + SCAN modification (Task 3).

Modification: replaces K-means clustering with SCAN
(Self-Supervised Clustering by Adopting Neighbours, Van Gansbeke et al. 2020).

SCAN trains a linear head on frozen SimCLR embeddings using a KNN-consistency
loss, producing semantically coherent clusters rather than geometric ones.
The rest of the pipeline (typicality selection, Algorithm 1, classifier) is
identical to main.py.

Usage:
    python main_modification.py --skip-simclr           # recommended (reuse simclr.pth)
    python main_modification.py --skip-simclr --debug   # fast validation run
    python main_modification.py --scan-epochs 50        # fewer SCAN epochs
"""

import argparse
import datetime
import json
import os
import torch
import numpy as np

from data       import get_cifar10, get_simclr_loader, get_embedding_loader, get_labeled_loader
from simclr     import SimCLR, train_simclr, extract_embeddings
from typiclust  import select_samples, select_random
from classifier import train_classifier, evaluate
from scan       import build_knn_graph, train_scan, get_cluster_assignments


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
    path = os.path.join(log_dir, f"run_scan_{ts}.json")
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"\n[Log] Saved to {path}")
    return path


def print_banner(text):
    line = "=" * 60
    print(f"\n{line}\n  {text}\n{line}")


def run_experiment(label, train_raw, test_loader, selected_indices,
                   budget, epochs_cls, device):
    """Train classifier on selected_indices and return test accuracy."""
    print(f"\n[Classifier] {label} | B={budget} | "
          f"training on {len(selected_indices)} samples")
    labeled_loader = get_labeled_loader(train_raw, selected_indices,
                                        batch_size=min(64, len(selected_indices)),
                                        device=device)
    model = train_classifier(labeled_loader, num_classes=10,
                             epochs=epochs_cls, device=device)
    acc = evaluate(model, test_loader, device=device)
    print(f"[Result] {label} | B={budget} | Test accuracy: {acc:.2f}%")
    return acc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="TPCRP + SCAN modification on CIFAR-10")
    parser.add_argument("--debug",        action="store_true",
                        help="Short debug run: fewer epochs, quick validation")
    parser.add_argument("--skip-simclr",  action="store_true",
                        help="Skip SimCLR training and load simclr.pth")
    parser.add_argument("--data-root",    default="./data")
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--epochs-simclr", type=int, default=None,
                        help="Override SimCLR epochs (paper=500)")
    parser.add_argument("--epochs-cls",   type=int, default=None,
                        help="Override classifier epochs (default=200)")
    parser.add_argument("--scan-epochs",  type=int, default=100,
                        help="SCAN head training epochs (default=100)")
    parser.add_argument("--scan-k",       type=int, default=20,
                        help="KNN neighbours for SCAN graph (default=20)")
    args = parser.parse_args()

    set_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    if args.debug:
        simclr_epochs = 10
        cls_epochs    = 20
        scan_epochs   = 5
        budgets       = [10, 50]
        print("[DEBUG MODE] epochs: simclr=10, classifier=20, scan=5")
    else:
        simclr_epochs = 500
        cls_epochs    = 200
        scan_epochs   = args.scan_epochs
        budgets       = [10, 50]

    if args.epochs_simclr is not None:
        simclr_epochs = args.epochs_simclr
    if args.epochs_cls is not None:
        cls_epochs = args.epochs_cls

    print(f"Epochs — SimCLR: {simclr_epochs} | Classifier: {cls_epochs} | SCAN: {scan_epochs}")
    print(f"Clustering method: SCAN (modification)")

    log = {
        "timestamp": datetime.datetime.now().isoformat(),
        "seed": args.seed,
        "epochs_simclr": simclr_epochs,
        "epochs_cls": cls_epochs,
        "scan_epochs": scan_epochs,
        "scan_k": args.scan_k,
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
    # Phase 2: SimCLR pretraining (identical to baseline)
    # ------------------------------------------------------------------
    print_banner("Phase 2: SimCLR Pretraining (Step 1a)")
    simclr_path = "simclr.pth"

    if args.skip_simclr and os.path.exists(simclr_path):
        print(f"[SimCLR] Loading backbone from {simclr_path}")
        simclr_model = SimCLR()
        simclr_model.backbone.load_state_dict(torch.load(simclr_path, map_location=device))
        simclr_model = simclr_model.to(device)
    else:
        simclr_loader = get_simclr_loader(train_raw, batch_size=512, device=device)
        simclr_model  = train_simclr(
            simclr_loader,
            epochs=simclr_epochs,
            device=device,
            save_path=simclr_path,
        )

    # ------------------------------------------------------------------
    # Phase 3: Extract embeddings (identical to baseline)
    # ------------------------------------------------------------------
    print_banner("Phase 3: Extracting Embeddings")
    embed_loader       = get_embedding_loader(train_raw, batch_size=512, device=device)
    embeddings, labels = extract_embeddings(simclr_model, embed_loader, device=device)

    # ------------------------------------------------------------------
    # Phase 4a: Build KNN graph for SCAN (done once, reused per budget)
    # ------------------------------------------------------------------
    print_banner("Phase 4a: Building KNN Graph for SCAN")
    neighbours = build_knn_graph(embeddings.cpu(), k=args.scan_k)
    print(f"[SCAN] KNN graph built: {neighbours.shape}")

    # ------------------------------------------------------------------
    # Phases 4-7: SCAN clustering + selection + evaluation per budget
    # ------------------------------------------------------------------
    # MODIFICATION: K-means (main.py) is replaced by SCAN here.
    # A separate SCAN head is trained for each budget B so the number
    # of clusters matches B, exactly as in the K-means baseline.
    # ------------------------------------------------------------------
    results = {}

    for B in budgets:
        print_banner(f"Phase 4: SCAN Clustering | B={B} clusters")

        scan_head, scan_loss_history = train_scan(
            embeddings.cpu(), neighbours,
            num_clusters=B,
            epochs=scan_epochs,
            device=device,
            save_path=f"scan_head_B{B}.pth",
        )
        cluster_assignments = get_cluster_assignments(
            scan_head, embeddings.cpu(), device=device
        )
        n_populated = cluster_assignments.unique().numel()
        print(f"[SCAN] {n_populated} clusters populated (requested {B})")

        print_banner(f"Phase 5: Sample Selection | B={B}")

        # --- TPCRP+SCAN selection (Algorithm 1 unchanged) ---
        tpcrp_scan_indices = select_samples(
            embeddings, cluster_assignments,
            budget=B, min_cluster_size=5, global_k=20, device=device
        )
        print(f"[TPCRP+SCAN] Selected indices (B={B}): {tpcrp_scan_indices}")

        # --- Random baseline ---
        random_indices = select_random(
            total_samples=len(train_raw), budget=B, seed=args.seed
        )
        print(f"[Random] Selected indices (B={B}): {random_indices}")

        print_banner(f"Phase 6: Classifier Training & Evaluation | B={B}")

        scan_acc   = run_experiment("TPCRP+SCAN", train_raw, test_loader,
                                    tpcrp_scan_indices, B, cls_epochs, device)
        random_acc = run_experiment("Random",     train_raw, test_loader,
                                    random_indices,     B, cls_epochs, device)

        results[("TPCRP+SCAN", B)] = scan_acc
        results[("Random",     B)] = random_acc

        log["runs"][f"B={B}"] = {
            "n_clusters_requested": B,
            "n_clusters_populated": int(n_populated),
            "scan_loss_history": [round(v, 6) for v in scan_loss_history],
            "scan_final_loss": round(scan_loss_history[-1], 6) if scan_loss_history else None,
            "tpcrp_scan_indices": tpcrp_scan_indices,
            "random_indices": random_indices,
            "tpcrp_scan_acc": round(scan_acc, 4),
            "random_acc": round(random_acc, 4),
            "gain_pp": round(scan_acc - random_acc, 4),
        }

    # ------------------------------------------------------------------
    # Final results printout
    # ------------------------------------------------------------------
    print_banner("FINAL RESULTS — TPCRP+SCAN vs Random Baseline")
    print(f"{'Budget':>8}  {'Method':>12}  {'Test Accuracy':>14}")
    print("-" * 42)
    for B in budgets:
        for method in ["TPCRP+SCAN", "Random"]:
            acc = results[(method, B)]
            print(f"{B:>8}  {method:>12}  {acc:>13.2f}%")
        print()

    print("Compare these results against main.py (K-means baseline) for Task 3.")

    save_log(log)


if __name__ == "__main__":
    main()
