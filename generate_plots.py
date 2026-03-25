"""
generate_plots.py — Generate figures for the coursework report.

Run from repo root:  python generate_plots.py
Outputs in figures/:
  accuracy_comparison.pdf   — TPCDC vs Random (mean ± range, 2 runs)
  gain_plot.pdf             — TPCDC gain over random per budget
  training_dynamics.pdf     — Per-epoch training loss (log scale)
  scan_comparison.pdf       — K-means vs SCAN vs Random (Task 3)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("report/figures", exist_ok=True)
FIGDIR = "report/figures"

# ------------------------------------------------------------------
# Data — Baseline (two runs, same simclr.pth, seed=42)
# ------------------------------------------------------------------
budgets = [10, 50]

# Run 1 (2026-03-21):  B=10: TPCDC 15.71 / Random 13.95
# Run 2 (2026-03-25):  B=10: TPCDC 19.27 / Random 17.18
tpcdc_r1  = [15.71, 27.90]
tpcdc_r2  = [19.27, 23.60]
random_r1 = [13.95, 20.24]
random_r2 = [17.18, 20.33]

tpcdc_mean  = [(a+b)/2 for a,b in zip(tpcdc_r1,  tpcdc_r2)]
random_mean = [(a+b)/2 for a,b in zip(random_r1, random_r2)]
tpcdc_err   = [abs(b-a)/2 for a,b in zip(tpcdc_r1,  tpcdc_r2)]
random_err  = [abs(b-a)/2 for a,b in zip(random_r1, random_r2)]

# Task 3 — single run (2026-03-25)
scan_acc   = [18.68, 24.94]
kmeans_acc = [19.27, 23.60]   # same as tpcdc_r2
random_scan_acc = [12.88, 21.39]  # random from SCAN run

# ------------------------------------------------------------------
# Figure 1: Accuracy bar chart — mean ± range over 2 runs
# ------------------------------------------------------------------
x     = np.arange(len(budgets))
width = 0.32

fig, ax = plt.subplots(figsize=(5.5, 3.8))
bars1 = ax.bar(x - width/2, tpcdc_mean, width, yerr=tpcdc_err,
               capsize=4, label="TPCDC (K-means + TypiClust)",
               color="#2c7bb6", zorder=3)
bars2 = ax.bar(x + width/2, random_mean, width, yerr=random_err,
               capsize=4, label="Random Baseline",
               color="#d7191c", zorder=3)

ax.set_xticks(x)
ax.set_xticklabels([f"B = {b}" for b in budgets], fontsize=11)
ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11)
ax.set_title("TPCDC vs Random — CIFAR-10 (mean ± range, n=2)", fontsize=11, fontweight="bold")
ax.set_ylim(0, 35)
ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
ax.set_axisbelow(True)
ax.legend(fontsize=9, loc="upper left")
for bar, m in zip(bars1, tpcdc_mean):
    ax.annotate(f"{m:.1f}%",
                xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=9, color="#2c7bb6")
for bar, m in zip(bars2, random_mean):
    ax.annotate(f"{m:.1f}%",
                xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=9, color="#d7191c")
plt.tight_layout()
plt.savefig(FIGDIR + "/accuracy_comparison.pdf", bbox_inches="tight")
plt.savefig(FIGDIR + "/accuracy_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/accuracy_comparison.pdf")

# ------------------------------------------------------------------
# Figure 2: Gain over random (mean ± range)
# ------------------------------------------------------------------
gains_mean = [t - r for t, r in zip(tpcdc_mean, random_mean)]
gains_r1   = [t - r for t, r in zip(tpcdc_r1,  random_r1)]
gains_r2   = [t - r for t, r in zip(tpcdc_r2,  random_r2)]
gains_err  = [abs(b-a)/2 for a,b in zip(gains_r1, gains_r2)]

fig, ax = plt.subplots(figsize=(4.5, 3.2))
ax.bar([0, 1], gains_mean, yerr=gains_err, capsize=5,
       color=["#abd9e9", "#2c7bb6"], width=0.4, zorder=3)
ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
ax.set_axisbelow(True)
ax.set_xticks([0, 1])
ax.set_xticklabels([f"B = {b}" for b in budgets], fontsize=11)
ax.set_ylabel("Accuracy Gain over Random (pp)", fontsize=10)
ax.set_title("TPCDC Advantage vs Budget", fontsize=11, fontweight="bold")
for i, g in enumerate(gains_mean):
    ax.annotate(f"+{g:.2f} pp", xy=(i, g), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig(FIGDIR + "/gain_plot.pdf", bbox_inches="tight")
plt.savefig(FIGDIR + "/gain_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/gain_plot.pdf")

# ------------------------------------------------------------------
# Figure 3: Training dynamics — per-epoch loss (log scale), Run 2
# Data hardcoded from logs/run_20260325.log
# ------------------------------------------------------------------

# TPCRP B=10 — loss values epochs 1-200
tpcrp_b10 = [
    2.4541,2.0375,2.1546,1.6719,1.4746,1.2646,0.9125,0.9433,0.9938,0.5395,
    0.3383,0.2114,0.0577,0.0572,0.0424,0.0188,0.0297,0.0095,0.0058,0.0234,
    0.0040,0.0051,0.0032,0.0029,0.0027,0.0037,0.0041,0.0028,0.0009,0.0075,
    0.0008,0.0005,0.0008,0.0010,0.0007,0.0006,0.0011,0.0005,0.0004,0.0002,
    0.0012,0.0010,0.0003,0.0001,0.0003,0.0004,0.0005,0.0003,0.0001,0.0003,
    0.0006,0.0005,0.0002,0.0001,0.0001,0.0003,0.0001,0.0004,0.0002,0.0002,
    0.0002,0.0002,0.0002,0.0002,0.0002,0.0001,0.0001,0.0001,0.0001,0.0003,
    0.0002,0.0002,0.0002,0.0003,0.0002,0.0002,0.0001,0.0001,0.0002,0.0001,
    0.0002,0.0001,0.0001,0.0001,0.0001,0.0003,0.0002,0.0002,0.0010,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0002,0.0004,0.0001,0.0002,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0002,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0003,0.0001,0.0001,
    0.0001,0.0002,0.0002,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0007,0.0001,0.0002,0.0001,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0002,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0002,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0004,0.0001,0.0002,0.0001,0.0001,
]

# Random B=10
random_b10 = [
    2.6301,2.3260,3.1144,2.4068,1.6544,1.3975,0.7886,0.6027,0.3952,0.2551,
    0.1441,0.0967,0.0386,0.1684,0.0415,0.2449,0.0101,0.0623,0.0145,0.0063,
    0.0146,0.0025,0.0221,0.1929,0.4441,0.4584,0.1512,0.1968,0.0110,0.0095,
    0.2278,0.0068,0.0285,0.0306,0.0040,0.0094,0.0028,0.0057,0.0833,0.0047,
    0.0036,0.0088,0.0048,0.0050,0.0014,0.0088,0.0009,0.0029,0.0008,0.0005,
    0.0004,0.0011,0.0023,0.0059,0.0094,0.0005,0.0003,0.0034,0.0016,0.0003,
    0.0002,0.0005,0.0005,0.0024,0.0004,0.0006,0.0008,0.0004,0.0002,0.0002,
    0.0004,0.0005,0.0002,0.0002,0.0002,0.0003,0.0004,0.0002,0.0002,0.0001,
    0.0001,0.0002,0.0001,0.0002,0.0002,0.0002,0.0002,0.0001,0.0003,0.0008,
    0.0004,0.0001,0.0002,0.0003,0.0003,0.0004,0.0001,0.0004,0.0001,0.0003,
    0.0004,0.0012,0.0001,0.0002,0.0002,0.0003,0.0002,0.0001,0.0002,0.0001,
    0.0002,0.0001,0.0002,0.0001,0.0001,0.0001,0.0001,0.0001,0.0000,0.0001,
    0.0001,0.0001,0.0002,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,0.0000,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0002,0.0001,0.0001,0.0001,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0000,0.0001,0.0001,0.0001,0.0002,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0000,0.0001,0.0001,0.0001,0.0000,
    0.0001,0.0001,0.0001,0.0000,0.0001,0.0001,0.0002,0.0001,0.0001,0.0001,
    0.0001,0.0001,0.0001,0.0001,0.0001,0.0006,0.0006,0.0001,0.0001,0.0002,
]

# TPCRP B=50
tpcrp_b50 = [
    2.4388,2.2462,2.1827,2.1258,2.0241,1.8802,1.8779,1.7215,1.6400,1.5378,
    1.3975,1.2516,1.1415,0.9039,0.7790,0.7670,0.5398,0.4205,0.4429,0.3825,
    0.2185,0.1626,0.1272,0.0971,0.0595,0.0556,0.0380,0.0303,0.0203,0.0203,
    0.0102,0.0108,0.0085,0.0053,0.0065,0.0041,0.0043,0.0043,0.0033,0.0032,
    0.0026,0.0040,0.0026,0.0028,0.0020,0.0017,0.0021,0.0026,0.0020,0.0013,
    0.0013,0.0013,0.0018,0.0018,0.0014,0.0016,0.0023,0.0024,0.0016,0.0010,
    0.0018,0.0015,0.0008,0.0017,0.0018,0.0008,0.0008,0.0012,0.0008,0.0014,
    0.0009,0.0014,0.0011,0.0009,0.0009,0.0008,0.0008,0.0017,0.0011,0.0008,
    0.0009,0.0010,0.0007,0.0005,0.0008,0.0010,0.0006,0.0009,0.0006,0.0007,
    0.0009,0.0010,0.0008,0.0008,0.0006,0.0008,0.0008,0.0005,0.0007,0.0007,
    0.0006,0.0005,0.0008,0.0009,0.0008,0.0008,0.0005,0.0008,0.0009,0.0009,
    0.0010,0.0006,0.0006,0.0007,0.0007,0.0008,0.0007,0.0006,0.0007,0.0006,
    0.0008,0.0007,0.0007,0.0008,0.0007,0.0006,0.0007,0.0007,0.0007,0.0007,
    0.0007,0.0007,0.0007,0.0007,0.0006,0.0007,0.0006,0.0005,0.0006,0.0007,
    0.0008,0.0005,0.0004,0.0004,0.0005,0.0005,0.0006,0.0006,0.0003,0.0005,
    0.0006,0.0008,0.0005,0.0005,0.0005,0.0004,0.0006,0.0011,0.0005,0.0008,
    0.0005,0.0006,0.0007,0.0006,0.0005,0.0006,0.0005,0.0006,0.0008,0.0009,
    0.0006,0.0004,0.0008,0.0005,0.0006,0.0007,0.0005,0.0006,0.0006,0.0005,
    0.0010,0.0009,0.0005,0.0006,0.0005,0.0007,0.0007,0.0009,0.0006,0.0006,
    0.0006,0.0006,0.0006,0.0006,0.0006,0.0009,0.0006,0.0005,0.0006,0.0008,
]

# Random B=50
random_b50 = [
    2.4459,2.2801,2.1908,2.1115,1.9901,2.0325,1.8540,1.7720,1.5981,1.5361,
    1.4097,1.3199,1.1153,1.0675,0.9975,0.8462,0.6693,0.5954,0.4913,0.3512,
    0.3444,0.3157,0.2405,0.1483,0.1152,0.0935,0.0656,0.0454,0.0383,0.0278,
    0.0241,0.0143,0.0192,0.0123,0.0111,0.0080,0.0073,0.0149,0.0071,0.0050,
    0.0067,0.0051,0.0050,0.0049,0.0048,0.0046,0.0024,0.0026,0.0021,0.0028,
    0.0031,0.0025,0.0031,0.0015,0.0022,0.0018,0.0017,0.0024,0.0016,0.0023,
    0.0014,0.0017,0.0009,0.0022,0.0009,0.0012,0.0011,0.0010,0.0012,0.0007,
    0.0012,0.0009,0.0008,0.0010,0.0012,0.0006,0.0007,0.0008,0.0010,0.0008,
    0.0010,0.0012,0.0007,0.0007,0.0010,0.0007,0.0014,0.0006,0.0006,0.0009,
    0.0009,0.0007,0.0009,0.0009,0.0007,0.0010,0.0006,0.0013,0.0010,0.0007,
    0.0006,0.0008,0.0007,0.0008,0.0009,0.0007,0.0011,0.0007,0.0006,0.0006,
    0.0005,0.0008,0.0009,0.0009,0.0012,0.0007,0.0007,0.0012,0.0009,0.0008,
    0.0007,0.0007,0.0008,0.0007,0.0007,0.0007,0.0005,0.0005,0.0005,0.0007,
    0.0007,0.0008,0.0006,0.0005,0.0007,0.0006,0.0006,0.0008,0.0005,0.0007,
    0.0008,0.0009,0.0006,0.0008,0.0007,0.0008,0.0008,0.0008,0.0009,0.0007,
    0.0007,0.0009,0.0005,0.0006,0.0007,0.0007,0.0008,0.0008,0.0005,0.0007,
    0.0006,0.0008,0.0007,0.0007,0.0006,0.0007,0.0009,0.0007,0.0008,0.0006,
    0.0007,0.0006,0.0010,0.0008,0.0013,0.0010,0.0008,0.0006,0.0007,0.0007,
    0.0007,0.0005,0.0008,0.0007,0.0009,0.0010,0.0009,0.0010,0.0009,0.0006,
    0.0006,0.0007,0.0007,0.0009,0.0008,0.0009,0.0006,0.0009,0.0009,0.0016,
]

epochs = list(range(1, 201))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)

for ax, (tpcdc, rand, title) in zip(axes, [
    (tpcrp_b10, random_b10, "Budget B=10"),
    (tpcrp_b50, random_b50, "Budget B=50"),
]):
    ax.semilogy(epochs, tpcdc, color="#2c7bb6", linewidth=1.3, label="TPCDC")
    ax.semilogy(epochs, rand,  color="#d7191c", linewidth=1.3, linestyle="--", label="Random")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Training Loss (log scale)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)

plt.suptitle("Downstream Classifier Training Dynamics", fontsize=11, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(FIGDIR + "/training_dynamics.pdf", bbox_inches="tight")
plt.savefig(FIGDIR + "/training_dynamics.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/training_dynamics.pdf")

# ------------------------------------------------------------------
# Figure 4: Task 3 — K-means vs SCAN vs Random (grouped bar chart)
# ------------------------------------------------------------------
x     = np.arange(len(budgets))
width = 0.25

fig, ax = plt.subplots(figsize=(6, 3.8))
bars1 = ax.bar(x - width, kmeans_acc, width, label="TPCDC + K-means",
               color="#2c7bb6", zorder=3)
bars2 = ax.bar(x,          scan_acc,  width, label="TPCDC + SCAN (mod.)",
               color="#1a9641", zorder=3)
bars3 = ax.bar(x + width, random_scan_acc, width, label="Random",
               color="#d7191c", zorder=3)

ax.set_xticks(x)
ax.set_xticklabels([f"B = {b}" for b in budgets], fontsize=11)
ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11)
ax.set_title("K-means vs SCAN Modification — CIFAR-10", fontsize=11, fontweight="bold")
ax.set_ylim(0, 32)
ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
ax.set_axisbelow(True)
ax.legend(fontsize=9, loc="upper left")

for bar in list(bars1) + list(bars2) + list(bars3):
    h = bar.get_height()
    ax.annotate(f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width()/2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8)

plt.tight_layout()
plt.savefig(FIGDIR + "/scan_comparison.pdf", bbox_inches="tight")
plt.savefig(FIGDIR + "/scan_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/scan_comparison.pdf")

print("\nAll figures generated in ./figures/")
