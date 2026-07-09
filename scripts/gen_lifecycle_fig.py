"""
gen_lifecycle_fig.py
--------------------
Generates a clean 3-panel lifecycle diagram for the paper, illustrating:
  Panel 1 — T1 trained on D1, CFs issued and cached
  Panel 2 — Concept drift occurs (D2 arrives)
  Panel 3 — T2 retrained on D1 ∪ D2 with WRR; CFs preserved

Output: paper/fig0_lifecycle.png and paper/fig0_lifecycle.pdf
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
})

BLUE   = "#2D6BB7"
ORANGE = "#E07B39"
GREEN  = "#3A9A5C"
RED    = "#C0392B"
GREY   = "#7F8C8D"
LGREY  = "#ECF0F1"
LYELLOW= "#FFF9C4"
LGREEN = "#D5F5E3"
LRED   = "#FADBD8"

def rounded_box(ax, x, y, w, h, color, text, fontsize=12, zorder=3):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.04",
        linewidth=1.5,
        edgecolor=GREY,
        facecolor=color,
        zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fontsize, zorder=zorder + 1,
            wrap=True, multialignment="center")

def arrow(ax, x1, y1, x2, y2, color=GREY, lw=1.5, style="-|>"):
    ax.annotate(
        "",
        xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
        ),
    )

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.patch.set_facecolor("white")

# ── Panel 1: Initial model T1 and CF generation ──────────────────────────────
ax = axes[0]
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("① Model Deployment", fontsize=14, fontweight="bold", pad=10, color=BLUE)

rounded_box(ax, 5, 8.2, 6, 1.2, LGREY, "Training data $D_1$", fontsize=12)
arrow(ax, 5, 7.6, 5, 6.6)
rounded_box(ax, 5, 6.1, 6, 1.2, BLUE + "33", "Decision tree $T_1$\n(trained on $D_1$)", fontsize=11)
arrow(ax, 5, 5.5, 5, 4.5)
rounded_box(ax, 5, 4.0, 6, 1.2, LYELLOW, "Users receive adverse\ndecisions $M_1(x)=0$", fontsize=11)
arrow(ax, 5, 3.4, 5, 2.4)
rounded_box(ax, 5, 1.9, 6, 1.2, LGREEN, "CF cache $C$: issued\ncounterfactuals $x'$", fontsize=11)

# ── Panel 2: Concept drift ────────────────────────────────────────────────────
ax = axes[1]
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("② Concept Drift", fontsize=14, fontweight="bold", pad=10, color=RED)

rounded_box(ax, 5, 8.2, 6, 1.2, LRED, "Drifted data $D_2$\narrives over time", fontsize=12)
ax.annotate(
    "Boundary\nshift",
    xy=(5, 5.5), xytext=(5, 5.5),
    ha="center", va="center",
    fontsize=11, color=RED, fontweight="bold",
)

# Decision boundary visualization
import numpy as np
rng = np.random.RandomState(42)
xs = rng.uniform(1, 9, 30)
ys = rng.uniform(2.5, 8.5, 30)
colors_old = ["#AED6F1" if y > 5.5 else "#FADBD8" for y in ys]
ax.scatter(xs, ys, c=colors_old, s=40, zorder=3, edgecolors="none")
# Old boundary
ax.plot([1, 9], [5.5, 5.5], "--", color=BLUE, lw=2, label="Old boundary $T_1$")
# New boundary (shifted)
ax.plot([1, 9], [6.2, 6.2], "-", color=RED, lw=2, label="New boundary")
# Cache points
cx = [2.5, 4.0, 6.5]
cy = [6.0, 5.8, 6.0]
ax.scatter(cx, cy, marker="*", c=ORANGE, s=120, zorder=5, label="CF cache $C$")
# Legend
ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
ax.text(5, 1.5, "Some cached CFs become\ninvalid under new boundary",
        ha="center", va="center", fontsize=10,
        color=RED, style="italic")

# ── Panel 3: WRR retraining ───────────────────────────────────────────────────
ax = axes[2]
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("③ WRR Retraining", fontsize=14, fontweight="bold", pad=10, color=GREEN)

rounded_box(ax, 5, 8.6, 7.5, 1.0,
            LGREY, "$D_1 \\cup D_2 \\cup C$ (CFs weighted $W{>}1$)", fontsize=11)
arrow(ax, 5, 8.1, 5, 7.1)
rounded_box(ax, 5, 6.7, 6.5, 1.0, GREEN + "33",
            "Weighted CART split criterion", fontsize=11)
arrow(ax, 5, 6.2, 5, 5.2)
rounded_box(ax, 5, 4.8, 6, 1.0, BLUE + "22",
            "Updated tree $T_2$ with\nhigh retention of $C$", fontsize=11)

# mini scatter showing CFs preserved
xs2 = rng.uniform(1.5, 8.5, 20)
ys2 = rng.uniform(1.2, 3.8, 20)
c2 = ["#AED6F1" if y > 2.5 else "#FADBD8" for y in ys2]
ax.scatter(xs2, ys2, c=c2, s=35, zorder=3, edgecolors="none")
ax.plot([1.5, 8.5], [2.5, 2.5], "-", color=BLUE, lw=2)
ax.scatter([2.3, 4.1, 6.8], [2.9, 2.7, 2.9],
           marker="*", c=ORANGE, s=120, zorder=5)
ax.text(5, 1.0, "All cached CFs remain valid\n($T_2(x') = 1$ for $x' \\in C$)",
        ha="center", va="center", fontsize=10,
        color=GREEN, fontweight="bold")

# Save
out_dir = Path("paper")
out_dir.mkdir(exist_ok=True)
for ext in ["png", "pdf"]:
    fpath = out_dir / f"fig0_lifecycle.{ext}"
    fig.savefig(fpath, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved: {fpath}")

plt.close(fig)
print("Done.")
