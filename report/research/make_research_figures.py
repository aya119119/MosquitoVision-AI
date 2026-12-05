"""Figures for report/research/research_report.tex, computed from the saved result files (nothing typed by hand).

    python report/research/make_research_figures.py

Writes PNG files into report/research/figures/ and prints the numbers quoted in the report.
Experiment E1 (softmax saturation) runs the frozen Baseline V1 on CPU; it does not change any model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "core"))

FOREST, SAGE, TERRA, SAND, INK = "#163B32", "#7FA38A", "#C87958", "#B9B1A0", "#252D29"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------------------------- F1 Dice versus IoU (U-Net)
seg = pd.read_csv(ROOT / "reports/visual_evaluation/segmentation_v1/per_image.csv")
best_seed = json.loads((ROOT / "reports/visual_evaluation/segmentation_v1/run_info.json").read_text())["best_seed_by_validation"]
u = seg[(seg["method"] == "U-Net") & (seg["seed"] == best_seed)]
j = np.linspace(0, 1, 200)
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.plot(j, 2 * j / (1 + j), color=INK, lw=1.2, label=r"$D = 2J/(1+J)$ (Proposition)")
ax.plot(j, j, color=SAND, lw=1, ls="--", label=r"$D = J$")
ax.scatter(u["iou"], u["dice"], s=18, color=TERRA, zorder=3, label=f"U-Net test images (n={len(u)})")
ax.set_xlabel("IoU (Jaccard) J"); ax.set_ylabel("Dice D"); ax.legend(frameon=False, fontsize=8)
save(fig, "fig_dice_iou.png")
dev = np.abs(u["dice"] - 2 * u["iou"] / (1 + u["iou"])).max()
print(f"F1: max |Dice - 2J/(1+J)| over test images = {dev:.2e}; mean IoU {u['iou'].mean():.3f}, mean Dice {u['dice'].mean():.3f}")

# ---------------------------------------------------------------------------------- F2 Classifier V2 confidence
pred = pd.read_csv(ROOT / "reports/visual_evaluation/classifier_v2/predictions.csv")
TAU = 0.737
fig, ax = plt.subplots(figsize=(6.2, 3.4))
bins = np.linspace(0.33, 1, 41)
sets = [("ma_val", "Mosquito Alert validation", SAGE), ("ma_test", "Mosquito Alert test", FOREST),
        ("mv_all_external", "MosqVision-3K (external)", TERRA)]
for key, label, color in sets:
    c = pred[(pred["trained_on"] == "ma") & (pred["tested_on"] == key)]["confidence"]
    ax.hist(c, bins=bins, histtype="step", lw=1.6, color=color, density=True, label=label)
    print(f"F2: {key}: n={len(c)}, share below tau={TAU}: {(c < TAU).mean():.3f}")
for key in ("ma_test", "mv_all_external"):
    d = pred[(pred["trained_on"] == "ma") & (pred["tested_on"] == key)]
    ok, flag = d["true"] == d["pred"], d["confidence"] < TAU
    print(f"F2: {key}: accuracy unflagged {ok[~flag].mean():.3f} (n={int((~flag).sum())}), "
          f"flagged {ok[flag].mean():.3f} (n={int(flag.sum())}); errors caught by the flag {(flag & ~ok).sum()}/{(~ok).sum()}")
ax.axvline(TAU, color=INK, ls="--", lw=1); ax.text(TAU - 0.01, ax.get_ylim()[1] * 0.9, r"$\tau = 0.737$", ha="right", fontsize=8)
ax.set_xlabel("top probability of Classifier V2"); ax.set_ylabel("density"); ax.legend(frameon=False, fontsize=8, loc="upper left")
save(fig, "fig_v2_confidence.png")

# ---------------------------------------------------------------------------------- F3/F4 surveillance evaluation
ev = json.loads((ROOT / "reports/surveillance_evaluation/priority_v1/evaluation.json").read_text())
names = {"engine": "Engine (deployed)", "with_coverage_gap": "Nearby + coverage gap", "coverage_gap_only": "Coverage gap only",
         "engine_with_suitability": "Engine + suitability", "suitability_only": "Suitability only", "random": "Random"}
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=False)
for ax, genus in zip(axes, ("Aedes", "Culex")):
    uni = ev["genera"][genus]["universes"]["all_candidates"]
    keys = [k for k in names if k in uni["metrics"]]
    vals = [uni["metrics"][k]["ap"] for k in keys]
    lo = [uni["ci95"].get(k, {}).get("ap", [v, v])[0] for k, v in zip(keys, vals)]
    hi = [uni["ci95"].get(k, {}).get("ap", [v, v])[1] for k, v in zip(keys, vals)]
    colors = [FOREST if k == "engine" else SAND if k == "random" else SAGE for k in keys]
    y = np.arange(len(keys))[::-1]
    ax.barh(y, vals, color=colors, xerr=[np.subtract(vals, lo), np.subtract(hi, vals)], ecolor=INK, capsize=2)
    ax.set_yticks(y, [names[k] for k in keys], fontsize=8); ax.set_xlabel("PR-AUC (average precision)")
    ax.set_title(f"{genus}: {uni['cells']} cells, {uni['positives']} new", fontsize=9)
    for yy, v, h in zip(y, vals, hi):
        ax.text(h + 0.01, yy, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlim(0, max(hi) * 1.18)
save(fig, "fig_surveillance_prauc.png")

fig, ax = plt.subplots(figsize=(5.2, 3.4))
shares = [5, 10, 20]
for genus, color in (("Aedes", FOREST), ("Culex", TERRA)):
    m = ev["genera"][genus]["universes"]["all_candidates"]["metrics"]["engine"]
    found = [100 * m[f"found_top{s}"] for s in shares]
    ax.plot(shares, found, marker="o", color=color, label=f"{genus} (engine)")
    for s, f in zip(shares, found):
        ax.text(s, f + 2.5, f"{f:.0f}%", ha="center", fontsize=8, color=color)
ax.plot(shares, shares, marker="o", color=SAND, ls="--", label="Random ranking")
ax.set_xticks(shares, [f"top {s}%" for s in shares]); ax.set_ylabel("% of new cells found"); ax.set_ylim(0, 90)
ax.legend(frameon=False, fontsize=8)
save(fig, "fig_surveillance_topk.png")

# ---------------------------------------------------------------------------------- F5 seasons in Morocco
suit = json.loads((ROOT / "reports/environmental_evaluation/suitability_v1/suitability.json").read_text())
cells = suit["cells"]; months = suit["genera"]["Aedes"]["months"]
places = {"Tangier": (35.75, -5.75), "Rabat": (34.25, -6.75), "Fès": (34.25, -4.75), "Marrakech": (31.75, -7.75),
          "Agadir": (30.25, -9.75)}
fig, ax = plt.subplots(figsize=(6.2, 3.3))
for (name, (la, lo)), color in zip(places.items(), [TERRA, FOREST, SAGE, "#8a6d3b", SAND]):
    i = next(k for k, c in enumerate(cells) if abs(c[0] - la) < 1e-6 and abs(c[1] - lo) < 1e-6)
    v = [months[str(m)]["score"][i] for m in range(1, 13)]
    ax.plot(range(1, 13), v, marker="o", ms=3, color=color, label=name, lw=2 if name == "Tangier" else 1.2)
ax.set_xticks(range(1, 13), list("JFMAMJJASOND")); ax.set_ylabel("relative suitability (Aedes)")
ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save(fig, "fig_seasons_morocco.png")

# ---------------------------------------------------------------------------------- E1 softmax saturation (V1)
try:
    import torch
    from mosquitovision.classification.v1_baseline import MosquitoClassifier

    clf = MosquitoClassifier(device="cpu")
    net = clf.model.eval()
    gen = torch.Generator().manual_seed(0)
    alphas = np.logspace(-4, 1, 41)
    directions = {"uniform noise": torch.rand((40, 3, clf.img_size, clf.img_size), generator=gen),
                  "Gaussian noise": torch.randn((40, 3, clf.img_size, clf.img_size), generator=gen)}
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for (name, x), color in zip(directions.items(), (TERRA, FOREST)):
        conf = []
        with torch.no_grad():
            for a in alphas:
                conf.append(torch.softmax(net(float(a) * x), 1).max(1).values.numpy())
        conf = np.array(conf)
        ax.plot(alphas, conf.mean(1), color=color, label=f"{name} (mean of 40)")
        ax.fill_between(alphas, conf.min(1), conf.max(1), color=color, alpha=0.15)
        print(f"E1: {name}: mean max-softmax at alpha=1e-4 {conf[0].mean():.3f}, alpha=1e-2 {conf[16].mean():.3f}, alpha=1 {conf[32].mean():.3f}, "
              f"alpha=10 {conf[-1].mean():.4f}")
    ax.set_xscale("log"); ax.set_xlabel(r"scale $\alpha$ of the input $\alpha x$"); ax.set_ylabel("max softmax probability")
    ax.axhline(1 / 3, color=SAND, ls=":", lw=1); ax.text(1.2e-4, 0.35, "uniform (1/3)", fontsize=7, color=INK)
    ax.set_ylim(0.3, 1.02); ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_softmax_saturation.png")
except Exception as exc:  # the report keeps the figure from a previous run
    print("E1 skipped:", exc)
