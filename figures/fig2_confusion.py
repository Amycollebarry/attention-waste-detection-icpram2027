"""Figure 2 of the paper: confusion matrices on the ZeroWaste-f test split
for YOLOv8s, YOLOv8s + CoT in the backbone (A) and YOLO11s, drawn for one SciTePress column.

Input : matrices_confusion.csv (from evaluation/confusion_zerowaste.py: IoU >= 0.5, confidence >= 0.25,
        mean over seeds 0-2),
        by default in the same folder as this script.
Output: fig2_confusion.pdf, 213.4 x 249.8 pt; include it with \\includegraphics[width=\\columnwidth]
        so that the text keeps its size (7 to 9 pt).
Usage : python fig2_confusion.py [path/to/matrices_confusion.csv] [path/to/fig2_confusion.pdf]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "matrices_confusion.csv"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "fig2_confusion.pdf"

# Times-like font, as in the paper: TeX Gyre Termes if installed, else Times New Roman, else serif
for f in font_manager.findSystemFonts():
    if "texgyretermes" in Path(f).name.lower():
        font_manager.fontManager.addfont(f)
available = {f.name for f in font_manager.fontManager.ttflist}
family = next((n for n in ("TeX Gyre Termes", "Times New Roman", "Nimbus Roman") if n in available), "serif")
plt.rcParams.update({
    "font.family": family, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "standard",
})

conf = pd.read_csv(src)
CLS = ["cardboard", "soft_plastic", "rigid_plastic", "metal"]
COLS = [f"pred_{c}_%" for c in CLS] + ["pred_background_%"]
MODELS = [("v8s_vanilla", "YOLOv8s"), ("v8s_cot_bb", "YOLOv8s + CoT in the backbone (A)"), ("yolo11s", "YOLO11s")]
ROW = ["Cardboard", "Soft plastic", "Rigid plastic", "Metal"]
COL = ["Cardboard", "Soft\nplastic", "Rigid\nplastic", "Metal", "Missed"]

cmap = plt.get_cmap("Blues")
VMAX = 70.0                         # same colour scale for the three models


def luminance(rgb):
    c = np.array(rgb[:3])
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


DARK, WHITE = (0.10, 0.10, 0.10), (1.0, 1.0, 1.0)

W = 213.41443 / 72                  # SciTePress column width (in)
row_h, title_h, gap, top, bottom, left, right = 0.19, 0.19, 0.05, 0.02, 0.50, 0.74, 0.03
panel_h = 4 * row_h
H = top + 3 * (title_h + panel_h) + 2 * gap + bottom
fig = plt.figure(figsize=(W, H))
axes = []
for k, (m, title) in enumerate(MODELS):
    y_top = top + title_h + k * (title_h + panel_h + gap)
    ax = fig.add_axes([left / W, 1 - (y_top + panel_h) / H, (W - left - right) / W, panel_h / H])
    axes.append(ax)
    M = conf[conf.modele == m].set_index("vraie_classe").loc[CLS, COLS].to_numpy(float)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=VMAX, aspect="auto", interpolation="nearest")
    for i in range(4):
        for j in range(5):
            bg = cmap(min(M[i, j], VMAX) / VMAX)
            fg = WHITE if contrast(bg, WHITE) >= contrast(bg, DARK) else DARK
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8, color=fg,
                    fontweight="bold" if (i == 2 and j in (1, 2)) else "normal")
    for j in (1, 2):                # rigid plastic row: predicted as soft plastic / correctly detected
        ax.add_patch(Rectangle((j - 0.5, 1.5), 1, 1, fill=False, ec="#c0392b", lw=1.3, zorder=5))
    ax.axvline(3.5, color="#555555", lw=0.8)        # predicted classes | missed objects
    ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_yticks(range(4), ROW)
    ax.set_xticks(range(5), COL if k == 2 else [""] * 5)
    ax.set_title(title, loc="left", pad=3)
axes[-1].set_xlabel("Predicted class", labelpad=2)
yc = 1 - (top + title_h + (3 * (title_h + panel_h) + 2 * gap - title_h) / 2) / H
fig.text(0.04 / W, yc, "True class", rotation=90, va="center", ha="left", fontsize=9)
fig.savefig(out)
plt.close(fig)
print("written:", out, "| font:", family)
