"""Charts for the project report. Every number is copied from the audit files in reports/ (see captions in main.tex)."""
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

OUT = Path(__file__).parent / "figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"   # validated categorical slots 1-3
REF = "#a3a29c"                                 # neutral reference bars

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def hbar(ax, labels, values, colors, fmt="{:.3f}"):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=colors, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v + 0.01, yi, fmt.format(v), va="center", color=INK, fontsize=9)
    ax.set_yticks(list(y), labels)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# 1. One model, five ways of counting its accuracy (V1_BASELINE_AUDIT.md sections 2b, 3, 4)
fig, ax = plt.subplots(figsize=(7.6, 3.0))
labels = ["Original split, duplicates counted (540 rows)", "Unique test images (163)",
          "Unique test images with no verified copy in train (73)", "Only the four 56-px background corners",
          "Chance level (3 balanced classes)"]
vals = [0.9815, 0.963, 0.959, 0.736, 0.333]
hbar(ax, labels, vals, [S1, S1, S1, S2, REF])
ax.set_xlim(0, 1.08)
ax.set_xlabel("Test accuracy")
fig.tight_layout()
fig.savefig(OUT / "chart_v1_accuracy_protocols.png", dpi=220)
plt.close(fig)

# 2. Robustness of V1 on the 163 unique test images (V1_BASELINE_AUDIT.md section 7)
fig, ax = plt.subplots(figsize=(7.6, 3.2))
labels = ["Clean", "Blur radius 1", "JPEG quality 30", "Zoom out x0.6", "Downscale to 64 px", "Blur radius 2",
          "Brighter x1.3", "Darker x0.7"]
vals = [0.963, 0.969, 0.957, 0.896, 0.890, 0.871, 0.779, 0.749]
hbar(ax, labels, vals, [REF] + [S1] * 7)
ax.axvline(0.963, color=INK2, linestyle="--", linewidth=1)
ax.set_xlim(0, 1.08)
ax.set_xlabel("Accuracy (clean reference = dashed line)")
fig.tight_layout()
fig.savefig(OUT / "chart_v1_robustness.png", dpi=220)
plt.close(fig)

# 3. How 3,000 files shrink to ~645 independent photos (dataset_summary.txt, V1 audit 2 and 2b)
fig, ax = plt.subplots(figsize=(7.6, 3.2))
genera = ["Aedes", "Anopheles", "Culex"]
series = [("Files in the archive", [1000, 1000, 1000], S1),
          ("Unique files (md5)", [402, 639, 40], S2),
          ("Independent photos (verified)", [203, 422, 20], S3)]
w = 0.26
for k, (name, vals, col) in enumerate(series):
    xs = [i + (k - 1) * w for i in range(3)]
    ax.bar(xs, vals, width=w, color=col, label=name, edgecolor="white", linewidth=2)
    for x, v in zip(xs, vals):
        ax.text(x, v + 15, str(v), ha="center", color=INK, fontsize=8.5)
ax.set_xticks(range(3), genera)
ax.set_ylabel("Images")
ax.set_ylim(0, 1120)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "chart_dataset_a_shrink.png", dpi=220)
plt.close(fig)

# 4. Crop the very tall verified-pairs gallery to its first rows so it fits on a page
g = Image.open(OUT / "verified_gallery.png")
g.crop((0, 0, g.width, min(g.height, 1500))).save(OUT / "verified_gallery_top.png")
n = Image.open(OUT / "near_duplicate_gallery.png")
n.crop((0, 0, n.width, min(n.height, 1000))).save(OUT / "near_duplicate_gallery_top.png")
print("charts written to", OUT)
