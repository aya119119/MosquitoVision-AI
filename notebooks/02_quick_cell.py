# QUICK VERSION of notebook 02 - paste as ONE new cell after the cell that prints the data_sets sizes (cell 7).
# Frozen ImageNet ConvNeXt-Tiny as feature extractor + logistic regression. No fine-tuning, no fusion model.
import json, shutil, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
import joblib
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

t0 = time.time()
# settings from cell 1, with safe defaults if they are missing (for example after a partial re-run)
PRETRAINED = globals().get("PRETRAINED", True)
BATCH = globals().get("BATCH", 64)
DEVICE = globals().get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CLASSES = globals().get("CLASSES", ["Aedes", "Anopheles", "Culex"])
for needed in ("data_sets", "per_class", "eval_tf", "ma", "mv"):
    assert needed in globals(), f"'{needed}' is missing: run cells 1 to 7 first, then this cell."
OUT = Path("/kaggle/working/classifier_quick") if Path("/kaggle/working").is_dir() else Path("classifier_quick")
OUT.mkdir(parents=True, exist_ok=True)
backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if PRETRAINED else None)
backbone.classifier = nn.Sequential(backbone.classifier[0], nn.Flatten(1))       # 768 numbers per image
backbone = backbone.to(DEVICE).eval()


@torch.no_grad()
def embed(data):
    out = []
    for s in range(0, len(data.images), BATCH):
        x = torch.stack([eval_tf(im) for im in data.images[s:s + BATCH]]).to(DEVICE)     # no random augmentation
        out.append(backbone(x).float().cpu().numpy())
    return np.concatenate(out), np.asarray(data.labels)


E = {}
for name, data in data_sets.items():
    E[name] = embed(data)
    print(f"{name}: {len(data)} images done ({time.time() - t0:.0f} s)", flush=True)

results, predictions = [], []
for source, tests in (("ma", ["ma_val", "ma_test", "mv_all_external"]), ("mv", ["mv_val", "mv_test", "ma_all_external"])):
    X, y = E[f"{source}_train"]
    best = None
    for C in (0.001, 0.01, 0.1, 1.0):                                  # chosen on validation only, never on test
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)
        f1 = per_class(clf.predict(E[f"{source}_val"][0]), E[f"{source}_val"][1])["macro_f1"]
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    _, C, clf = best
    joblib.dump(clf, OUT / f"linear_head_{source}.joblib")
    fig, axes = plt.subplots(1, len(tests), figsize=(4.2 * len(tests), 3.8))
    for ax, test in zip(axes, tests):
        Xt, yt = E[test]
        proba = clf.predict_proba(Xt); pred = clf.classes_[proba.argmax(1)]
        m = per_class(pred, yt)
        results.append({"trained_on": source, "C": C, "tested_on": test, "n": len(yt), **m})
        predictions.append(pd.DataFrame({"trained_on": source, "tested_on": test, "true": yt, "pred": pred,
                                         "confidence": proba.max(1)}))
        cm = confusion_matrix(yt, pred, labels=[0, 1, 2]); ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(title=f"train {source} / test {test}", xlabel="predicted", ylabel="true",
               xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES)
    fig.tight_layout(); fig.savefig(OUT / f"confusion_{source}.png", dpi=130); plt.show()

(OUT / "metrics.json").write_text(json.dumps(results, indent=2))
pd.concat(predictions).to_csv(OUT / "predictions.csv", index=False)
table = pd.DataFrame([{k: r[k] for k in ("trained_on", "tested_on", "n", "accuracy", "balanced_accuracy", "macro_f1")}
                      for r in results])
table.to_csv(OUT / "summary.csv", index=False)
recalls = pd.DataFrame([{"trained_on": r["trained_on"], "tested_on": r["tested_on"], "genus": g, **v}
                        for r in results for g, v in r["per_class"].items()])
recalls.to_csv(OUT / "per_genus.csv", index=False)
for frame, name in ((ma, "split_ma.csv"), (mv, "split_mv.csv")):
    frame.drop(columns=["path"]).to_csv(OUT / name, index=False)
(OUT / "README.txt").write_text(
    "Quick baseline: frozen ImageNet ConvNeXt-Tiny features + logistic regression, one run.\n"
    "NOT fine-tuned, no multi-scale fusion, no seed repeats, no calibration, unknown-input tests or Grad-CAM.\n"
    "C was chosen on validation. Splits group verified copies of a photo together.\n"
    "Mosquito Alert 2023 (doi:10.5281/zenodo.15063886) is CC BY-NC-SA 4.0: non-commercial.\n")
archive = shutil.make_archive(str(OUT.parent / "classifier_results"), "zip", OUT)
print(table.to_string(index=False))
print("\nDOWNLOAD THIS:", archive, f"| total {time.time() - t0:.0f} s")
