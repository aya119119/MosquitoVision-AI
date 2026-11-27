"""Builds notebooks/00_v1_baseline_audit.ipynb.

Usage:  python notebooks/_build_00_v1_baseline_audit.py notebooks/00_v1_baseline_audit.ipynb
        python notebooks/_build_00_v1_baseline_audit.py /tmp/as_script.py   (all code cells as one script, for local runs)
Cells are plain strings so the notebook can also run locally with MV_* environment variables (that is how the
V1 audit in reports/dataset_audit/v1_baseline/exp2_local_run was produced).
"""
import json, sys

CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

md(r"""
# MosquitoVision - Visual Baseline V1 audit (evaluation only, NO retraining)

**What this notebook does.** It re-examines the existing trained CNN (`exp2_improved`, now called *Visual Baseline V1*) on the
original MosqVision-3K images on your Google Drive and produces the evidence needed for the project audit:

| Step | Question it answers |
|---|---|
| 1-3 | Are the Drive images and weights identical to the ones used in training (md5 check)? |
| 4 | Does the package preprocessing reproduce the reported 98.15 % test accuracy? (proves the inference contract) |
| 5 | What is the accuracy when every **unique** image is counted once? (the dataset has ~1,919 exact duplicates) |
| 6 | Are there **near-duplicates** (rotated / flipped / re-encoded copies) shared between train and test that md5 cannot see? |
| 7 | Is the model **calibrated**? (ECE, Brier, reliability diagram, post-hoc temperature scaling - weights are NOT changed) |
| 8 | Does the model use the **background** instead of the mosquito? (border-only classifier + corner-patch test + OOD probes) |
| 9 | How robust is it on unique images, and does the `certain` flag catch its mistakes? |
| 10 | Creates `vision_assets/samples/` + `golden_predictions.json` for the local pytest |
| 11 | Writes a measured `model_card.json` (nothing typed by hand) |
| 12 | Zips everything and downloads `mv_visual_v1_audit.zip` |

**Runtime:** CPU is enough (the model has 390k parameters). Expect ~5-10 minutes.
**What to do with the result:** unzip `mv_visual_v1_audit.zip` into `reports/dataset_audit/v1_baseline/<run-name>/`.

**Already run (2026-11-27):** locally on the Zenodo zip with the repository's V1 weights (`exp2_improved`), see
`reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md`. Note: `MyDrive/MosquitoVision/models/` holds DIFFERENT weights
(an exp1 run); step 2 prints whether the weights match the repository's Baseline V1 (md5 89b08090...).

Nothing in this notebook trains or modifies the model weights. Temperature scaling is computed as a *candidate* post-hoc
calibration and is only reported.
""")

code(r"""
# ===== 0. CONFIG - edit these paths only if your Drive layout is different =====
import os
DRIVE_ROOT = os.environ.get("MV_DRIVE_ROOT", "/content/drive/MyDrive/MosquitoVision")
DATA_DIR   = os.environ.get("MV_DATA_DIR",   f"{DRIVE_ROOT}/data/extracted/Mosquito_dataset")  # contains AEDES/ ANOPHELES/ CULEX/
MODELS_DIR = os.environ.get("MV_MODELS_DIR", f"{DRIVE_ROOT}/models")       # best_mosquito_cnn_weights.pth + inference_config.json
MANIFEST   = os.environ.get("MV_MANIFEST",   f"{DRIVE_ROOT}/results/split_manifest.csv")
OUT        = os.environ.get("MV_OUT",        "/content/mv_visual_v1_audit")
SEED = 0
# md5 of the weights file that is in the local project (models/best_mosquito_cnn_weights.pth)
EXPECTED_WEIGHTS_MD5 = "89b08090c0a5bd121b1d2c6302aadd03"
# numbers reported by the training notebook (results/classification_report.txt, history) - used only for comparison
REPORTED = {"test_accuracy": 0.9815, "val_acc_at_best": 0.9902, "n_test_rows": 540}
""")

code(r"""
# ===== 1. SETUP: mount Drive, imports, output folders =====
try:
    from google.colab import drive, files
    IN_COLAB = True
    drive.mount("/content/drive")
except ImportError:
    IN_COLAB = False

import io, json, hashlib, shutil, platform, logging, math
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFilter, ImageEnhance
import PIL, sklearn, scipy
from scipy.fft import dctn
import matplotlib
matplotlib.use("Agg") if not IN_COLAB else None
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("audit")
torch.manual_seed(SEED); np.random.seed(SEED)

OUT = Path(OUT); (OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "vision_assets" / "samples").mkdir(parents=True, exist_ok=True)

def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

for p in [DATA_DIR, MODELS_DIR, MANIFEST]:
    log.info(f"{'OK     ' if Path(p).exists() else 'MISSING'} {p}")
if not Path(MANIFEST).exists() and IN_COLAB:
    print("split_manifest.csv not found on Drive -> please upload it (it is in the project's results/ folder)")
    up = files.upload(); MANIFEST = "/content/" + list(up)[0]
""")

code(r"""
# ===== 2. MODEL: copied VERBATIM from core/mosquitovision/model.py and classifier.py (preprocessing must not change) =====
class MosquitoCNN(nn.Module):
    def __init__(self, num_classes=3, channels=(32, 64, 128), dropout=0.5, use_bn=False):
        super().__init__()
        layers, in_c = [], 3
        for out_c in channels:
            layers.append(nn.Conv2d(in_c, out_c, kernel_size=3, padding=1))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=False))
            layers.append(nn.MaxPool2d(2))
            in_c = out_c
        self.features = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_c, num_classes))
    def forward(self, x):
        return self.classifier(self.gap(self.features(x)))

cfg = json.loads((Path(MODELS_DIR) / "inference_config.json").read_text())
CLASSES = list(cfg["class_names"]); IMG = int(cfg["img_size"]); THRESHOLD = float(cfg["confidence_threshold"])
kw = dict(cfg["model_kwargs"]); kw["channels"] = tuple(kw["channels"])
weights_path = Path(MODELS_DIR) / cfg["weights_file"]
weights_md5 = md5_of(weights_path)
log.info(f"weights md5 {weights_md5}  ->  {'SAME as local project' if weights_md5 == EXPECTED_WEIGHTS_MD5 else 'DIFFERENT from local project file!'}")

model = MosquitoCNN(**kw)
model.load_state_dict(torch.load(weights_path, map_location="cpu"))
model.eval()
N_PARAMS = sum(p.numel() for p in model.parameters())
log.info(f"classes={CLASSES} img={IMG} threshold={THRESHOLD} params={N_PARAMS:,}")

def preprocess(img):
    # IDENTICAL to MosquitoClassifier._preprocess: RGB -> resize IMGxIMG (Lanczos) -> /255, no mean/std
    img = img.convert("RGB").resize((IMG, IMG), Image.LANCZOS)
    arr = np.array(img, dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0)

@torch.no_grad()
def logits_of(pil_images, bs=64):
    out = []
    for i in range(0, len(pil_images), bs):
        out.append(model(torch.stack([preprocess(im) for im in pil_images[i:i + bs]])))
    return torch.cat(out).numpy() if out else np.zeros((0, len(CLASSES)))

def softmax(z, T=1.0):
    z = z / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
""")

code(r"""
# ===== 3. LOAD MANIFEST + CHECK THAT DRIVE IMAGES ARE THE TRAINING IMAGES =====
man = pd.read_csv(MANIFEST)
def to_local(p):
    rel = p.replace("\\", "/").split("Mosquito_dataset/", 1)[1]
    return str(Path(DATA_DIR) / rel)
man["local"] = man["path"].map(to_local)
man["exists"] = man["local"].map(lambda p: Path(p).exists())
log.info(f"manifest rows={len(man)}  files found on Drive={man['exists'].sum()}")
assert man["exists"].all(), "Some manifest files are missing on Drive - check DATA_DIR"
man["md5_now"] = man["local"].map(md5_of)
n_mismatch = int((man["md5_now"] != man["md5"]).sum())
log.info(f"md5 mismatches vs manifest: {n_mismatch}  (0 = Drive images are byte-identical to training)")
y_idx = {c: i for i, c in enumerate(CLASSES)}
man["y"] = man["label"].map(y_idx)

summary = {"rows": len(man), "unique_md5": int(man["md5"].nunique()), "md5_mismatches": n_mismatch,
           "unique_per_split_class": man.drop_duplicates("md5").groupby(["split", "label"]).size().unstack(fill_value=0).to_dict()}
print(json.dumps(summary, indent=1))
""")

code(r"""
# ===== 4. PREDICT EVERY FILE ONCE; REPRODUCE THE REPORTED METRICS (checks the preprocessing contract) =====
imgs = {p: Image.open(p).convert("RGB") for p in man["local"].unique()}
Z = logits_of([imgs[p] for p in man["local"]])
P = softmax(Z)
man["pred"] = P.argmax(1); man["conf"] = P.max(1)
for j, c in enumerate(CLASSES):
    man[f"p_{c}"] = P[:, j]; man[f"z_{c}"] = Z[:, j]
man.drop(columns=["path"]).to_csv(OUT / "predictions_all_rows.csv", index=False)

def acc(df): return float((df["pred"] == df["y"]).mean())
repro = {s: acc(man[man.split == s]) for s in ["train", "val", "test"]}
repro_ok = abs(repro["test"] - REPORTED["test_accuracy"]) < 0.002
log.info(f"Accuracy with duplicates (as originally reported): {repro}")
log.info(f"Reported test accuracy {REPORTED['test_accuracy']} -> reproduced={repro_ok}")
cm_rows = pd.crosstab(man[man.split == "test"]["label"], man[man.split == "test"]["pred"].map(dict(enumerate(CLASSES))))
print(cm_rows)
""")

code(r"""
# ===== 5. EVALUATION ON UNIQUE IMAGES (each byte-identical file counted once) =====
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))

uniq = man.drop_duplicates("md5").copy()
uniq["correct"] = uniq["pred"] == uniq["y"]
rows = []
for s in ["val", "test"]:
    d = uniq[uniq.split == s]
    for c in CLASSES + ["ALL"]:
        dd = d if c == "ALL" else d[d.label == c]
        k, n = int(dd["correct"].sum()), len(dd)
        rows.append({"split": s, "class": c, "n_unique": n, "correct": k,
                     "recall_or_acc": round(k / n, 4) if n else None, "wilson95": wilson(k, n)})
unique_eval = pd.DataFrame(rows)
print(unique_eval.to_string(index=False))
unique_eval.to_csv(OUT / "unique_image_metrics.csv", index=False)

# bootstrap CI of balanced accuracy on unique test images
rng = np.random.default_rng(SEED); t = uniq[uniq.split == "test"]
def bal_acc(df): return np.mean([df[df.y == k]["correct"].mean() for k in range(len(CLASSES)) if (df.y == k).any()])
boots = [bal_acc(t.sample(len(t), replace=True, random_state=int(rng.integers(1e9)))) for _ in range(2000)]
bal = {"balanced_acc_unique_test": round(float(bal_acc(t)), 4), "bootstrap95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}
print(bal)
""")

code(r"""
# ===== 6. NEAR-DUPLICATE LEAKAGE: rotated/flipped/re-encoded copies that md5 cannot see =====
def phash_bits(img):
    # perceptual hash (pHash): 32x32 grey -> 2D DCT -> top-left 8x8 low frequencies -> above median? (64 bits)
    g = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float32)
    d = dctn(g, norm="ortho")[:8, :8].flatten()
    return d > np.median(d[1:])

def dihedral(img):  # the 8 rotations / mirror images
    out = []
    for m in [img, img.transpose(Image.FLIP_LEFT_RIGHT)]:
        for k in range(4):
            out.append(m.rotate(90 * k, expand=True))
    return out

U = uniq.reset_index(drop=True)
H_plain = np.stack([phash_bits(imgs[p]) for p in U["local"]])                       # (N,64)
H_dih = np.stack([np.stack([phash_bits(v) for v in dihedral(imgs[p])]) for p in U["local"]])  # (N,8,64)
is_train = (U.split == "train").values
near = []
for i in np.where(~is_train)[0]:
    dist = (H_dih[is_train] != H_plain[i]).sum(-1).min(1)   # min over the 8 variants of each train image
    j = int(np.argmin(dist))
    near.append({"md5": U.md5[i], "split": U.split[i], "label": U.label[i], "nearest_train_md5": U[is_train].md5.values[j],
                 "nearest_train_label": U[is_train].label.values[j], "phash_hamming": int(dist[j])})
near = pd.DataFrame(near)

# second, independent method: cosine similarity of ImageNet ResNet18 embeddings (needs internet for weights)
try:
    import torchvision
    from torchvision.models import resnet18, ResNet18_Weights
    enc = resnet18(weights=ResNet18_Weights.DEFAULT); enc.fc = nn.Identity(); enc.eval()
    tf = ResNet18_Weights.DEFAULT.transforms()
    with torch.no_grad():
        E = torch.cat([enc(torch.stack([tf(imgs[p]) for p in U["local"][i:i + 64]])) for i in range(0, len(U), 64)])
    E = F.normalize(E, dim=1).numpy()
    S = E[~is_train] @ E[is_train].T
    near["emb_cos_max"] = S.max(1).round(4)
    near["emb_nearest_train_md5"] = U[is_train].md5.values[S.argmax(1)]
except Exception as e:
    log.warning(f"embedding check skipped: {e}")

near.to_csv(OUT / "near_duplicates_val_test_vs_train.csv", index=False)
leak = {f"phash<= {k}": int((near.phash_hamming <= k).sum()) for k in (4, 8, 12)}
if "emb_cos_max" in near:
    leak.update({f"cos>= {k}": int((near.emb_cos_max >= k).sum()) for k in (0.95, 0.90)})
leak["n_val_test_unique"] = len(near)
print("val/test unique images with a near-twin in TRAIN:", leak)

# gallery of the 12 closest cross-split pairs -> YOU must look at it and judge
key = "emb_cos_max" if "emb_cos_max" in near else "phash_hamming"
top = near.sort_values(key, ascending=(key == "phash_hamming")).head(12)
path_of = dict(zip(U.md5, U.local))
fig, ax = plt.subplots(2, 12, figsize=(26, 5))
for c, (_, r) in enumerate(top.iterrows()):
    tm = r["emb_nearest_train_md5"] if key == "emb_cos_max" else r["nearest_train_md5"]
    ax[0, c].imshow(imgs[path_of[r.md5]]); ax[0, c].set_title(f"{r.split}:{r.label}\nham={r.phash_hamming}" + (f" cos={r.emb_cos_max:.3f}" if key == 'emb_cos_max' else ""), fontsize=7)
    ax[1, c].imshow(imgs[path_of[tm]]); ax[1, c].set_title("nearest TRAIN", fontsize=7)
for a in ax.flat: a.axis("off")
plt.suptitle("Closest val/test vs train pairs - are these the same specimen/photo?"); plt.tight_layout()
plt.savefig(OUT / "figures/near_duplicate_pairs.png", dpi=110); plt.show()
""")

code(r"""
# ===== 7. CALIBRATION (unique images). Temperature scaling is fitted on VAL and only REPORTED, weights untouched =====
def ece(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1); accv = (pred == y).astype(float); e = 0.0
    edges = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(accv[m].mean() - conf[m].mean())
    return float(e)
def brier(probs, y): return float(((probs - np.eye(probs.shape[1])[y]) ** 2).sum(1).mean())
def nll(probs, y): return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())
def fit_T(z, y):
    logT = torch.zeros(1, requires_grad=True); Zt, Yt = torch.tensor(z), torch.tensor(y)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    def closure():
        opt.zero_grad(); l = F.cross_entropy(Zt / logT.exp(), Yt); l.backward(); return l
    opt.step(closure); return float(logT.detach().exp().item())

zc = [f"z_{c}" for c in CLASSES]
zv, yv = U[U.split == "val"][zc].values, U[U.split == "val"]["y"].values
zt, yt = U[U.split == "test"][zc].values, U[U.split == "test"]["y"].values
T = fit_T(zv, yv)
calib = {"n_val_unique": int(len(yv)), "n_test_unique": int(len(yt)), "temperature_fitted_on_val": round(T, 4)}
for name, Tv in [("T=1 (as deployed)", 1.0), (f"T={T:.2f} (candidate)", T)]:
    pt = softmax(zt, Tv)
    calib[name] = {"test_ECE": round(ece(pt, yt), 4), "test_Brier": round(brier(pt, yt), 4), "test_NLL": round(nll(pt, yt), 4),
                   "share_below_threshold": round(float((pt.max(1) < THRESHOLD).mean()), 4)}
print(json.dumps(calib, indent=1))
print("NOTE: with this few unique images (especially Culex) calibration numbers have very wide uncertainty.")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (name, Tv) in zip(ax, [("deployed T=1", 1.0), (f"T={T:.2f}", T)]):
    pt = softmax(zt, Tv); conf = pt.max(1); corr = pt.argmax(1) == yt
    edges = np.linspace(1 / 3, 1, 9); mids, accs, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): mids.append(conf[m].mean()); accs.append(corr[m].mean()); ns.append(int(m.sum()))
    a.plot([0, 1], [0, 1], "k--", lw=1); a.plot(mids, accs, "o-")
    for x_, y_, n_ in zip(mids, accs, ns): a.annotate(str(n_), (x_, y_), fontsize=7)
    a.set(xlim=(0.3, 1.02), ylim=(0, 1.02), xlabel="confidence", ylabel="accuracy", title=f"Reliability, unique test ({name})")
plt.tight_layout(); plt.savefig(OUT / "figures/reliability_unique_test.png", dpi=110); plt.show()
""")

code(r"""
# ===== 8. BACKGROUND-SHORTCUT TESTS =====
# 8a. Can the label be predicted from the image BORDER only (where there is mostly background)?
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

def border_features(img, w=20):
    a = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32) / 255
    mask = np.ones((224, 224), bool); mask[w:-w, w:-w] = False
    g = a.mean(2)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]   # texture / sharpness
    lm = mask[1:-1, 1:-1]
    hist = np.histogram(g[mask], bins=8, range=(0, 1))[0] / mask.sum()
    return np.concatenate([a[mask].mean(0), a[mask].std(0), [lap[lm].var(), np.abs(lap[lm]).mean()], hist])

Xb = np.stack([border_features(imgs[p]) for p in U["local"]])
tr, te = (U.split == "train").values, (U.split == "test").values
clf_b = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xb[tr], U.y[tr])
pb = clf_b.predict(Xb[te])
border_res = {"border_only_balanced_acc_unique_test": round(float(balanced_accuracy_score(U.y[te], pb)), 4),
              "chance": round(1 / len(CLASSES), 4),
              "confusion(rows=true " + ",".join(CLASSES) + ")": confusion_matrix(U.y[te], pb, labels=range(len(CLASSES))).tolist()}
# 8b. Does the CNN itself predict the right genus from the four CORNER patches (mostly background)?
def corners(img, s=56):
    im = img.resize((224, 224), Image.LANCZOS)
    return [im.crop(b) for b in [(0, 0, s, s), (224 - s, 0, 224, s), (0, 224 - s, s, 224), (224 - s, 224 - s, 224, 224)]]
Ut = U[te].reset_index(drop=True)
pc = softmax(logits_of([c for p in Ut["local"] for c in corners(imgs[p])])).reshape(len(Ut), 4, -1).mean(1)
corner_pred = pc.argmax(1)
border_res["cnn_on_corner_patches_acc_unique_test"] = round(float((corner_pred == Ut.y.values).mean()), 4)
border_res["cnn_on_corner_patches_per_class"] = {c: round(float((corner_pred[Ut.y == k] == k).mean()), 4) if (Ut.y == k).any() else None
                                                for k, c in enumerate(CLASSES)}
# 8c. Out-of-distribution probes: images with NO mosquito at all
rng = np.random.default_rng(SEED)
probes = {"uniform grey": np.full((224, 224, 3), 180, np.uint8), "uniform white": np.full((224, 224, 3), 240, np.uint8),
          "black": np.zeros((224, 224, 3), np.uint8), "uniform noise": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
          "horizontal gradient": np.repeat(np.repeat(np.linspace(0, 255, 224, dtype=np.uint8)[None, :, None], 224, 0), 3, 2)}
# also: a background-only crop from each class (top-left 56px corner of 3 images per class, upscaled)
for c in CLASSES:
    for k, p in enumerate(U[U.label == c]["local"].head(3)):
        probes[f"corner-only {c} #{k}"] = np.asarray(corners(imgs[p])[0].resize((224, 224)))
pp = softmax(logits_of([Image.fromarray(v) for v in probes.values()]))
ood = pd.DataFrame({"probe": list(probes), "pred": [CLASSES[i] for i in pp.argmax(1)], "conf": pp.max(1).round(3),
                    "certain(flag)": pp.max(1) >= THRESHOLD})
print(json.dumps(border_res, indent=1)); print(ood.to_string(index=False))
ood.to_csv(OUT / "ood_probes.csv", index=False)
fig, ax = plt.subplots(1, len(probes), figsize=(2 * len(probes), 2.6))
for a, (n, v), r in zip(ax, probes.items(), ood.itertuples()):
    a.imshow(v); a.axis("off"); a.set_title(f"{n}\n-> {r.pred} {r.conf:.2f}", fontsize=6)
plt.tight_layout(); plt.savefig(OUT / "figures/ood_probes.png", dpi=110); plt.show()
""")

code(r"""
# ===== 9. ROBUSTNESS ON UNIQUE TEST IMAGES + does the `certain` flag catch the errors? =====
def jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b).convert("RGB")
def zoom_out(im, f=0.6):
    w, h = im.size; bg = tuple(int(x) for x in np.asarray(im).reshape(-1, 3)[:500].mean(0))
    canvas = Image.new("RGB", (w, h), bg); small = im.resize((int(w * f), int(h * f)), Image.LANCZOS)
    canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2)); return canvas
PERTURB = {"clean": lambda im: im,
           "blur r=1": lambda im: im.filter(ImageFilter.GaussianBlur(1)), "blur r=2": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
           "darker x0.7": lambda im: ImageEnhance.Brightness(im).enhance(0.7), "brighter x1.3": lambda im: ImageEnhance.Brightness(im).enhance(1.3),
           "jpeg q=30": lambda im: jpeg(im, 30), "downscale 64px": lambda im: im.resize((64, 64), Image.BILINEAR).resize(im.size, Image.BILINEAR),
           "zoom out 0.6": zoom_out}
rob = []
for name, fn in PERTURB.items():
    pr = softmax(logits_of([fn(imgs[p]) for p in Ut["local"]])); pred = pr.argmax(1); conf = pr.max(1); wrong = pred != Ut.y.values
    row = {"perturbation": name, "acc_unique_test": round(float((~wrong).mean()), 4), "mean_conf": round(float(conf.mean()), 4),
           "n_wrong": int(wrong.sum()), "wrong_flagged_uncertain": int((wrong & (conf < THRESHOLD)).sum())}
    row.update({f"pred_share_{c}": round(float((pred == k).mean()), 3) for k, c in enumerate(CLASSES)})
    rob.append(row)
rob = pd.DataFrame(rob); print(rob.to_string(index=False)); rob.to_csv(OUT / "robustness_unique_test.csv", index=False)
""")

code(r"""
# ===== 10. GOLDEN PREDICTIONS for the local pytest (vision_assets/) =====
# 2 unique TEST images per class (deterministic: sorted by md5). Original JPEG bytes are copied, so preprocessing is identical.
golden = {"note": "Produced by colab/01_visual_v1_audit.ipynb with the package preprocessing (RGB -> Lanczos 128 -> /255).",
          "weights_file": cfg["weights_file"], "weights_md5": weights_md5, "tolerance": 1e-3,
          "environment": {"python": platform.python_version(), "torch": torch.__version__, "pillow": PIL.__version__, "numpy": np.__version__},
          "samples": []}
for c in CLASSES:
    sel = Ut[Ut.label == c].sort_values("md5").head(2)
    for k, r in enumerate(sel.itertuples()):
        name = f"{c.lower()}_{k + 1:02d}.jpg"
        shutil.copyfile(r.local, OUT / "vision_assets" / "samples" / name)
        z = logits_of([Image.open(OUT / "vision_assets" / "samples" / name)]); p = softmax(z)[0]
        golden["samples"].append({"file": f"samples/{name}", "true_label": c, "label": CLASSES[int(p.argmax())],
                                  "confidence": float(p.max()), "probabilities": {cc: float(v) for cc, v in zip(CLASSES, p)},
                                  "source_md5": r.md5})
(OUT / "vision_assets" / "golden_predictions.json").write_text(json.dumps(golden, indent=2))
print(f"{len(golden['samples'])} golden samples written")
""")

code(r"""
# ===== 11. MEASURED MODEL CARD (every number below comes from this notebook or the training logs) =====
dup_counts = man.groupby("md5").size()
card = {
    "model_name": cfg.get("model_name", "exp2_improved"), "role": "Visual AI - Baseline V1 (frozen; not the final visual system)",
    "version": "v1", "classes": CLASSES, "img_size": IMG,
    "input": "RGB, resize 128x128 (Lanczos), divide by 255, no mean/std normalisation",
    "architecture": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}, "parameters": int(N_PARAMS),
    "weights_md5": weights_md5,
    "confidence_threshold": THRESHOLD, "threshold_selected_on": "validation set (training notebook)",
    "threshold_note": "Max softmax over 3 classes is always >= 1/3, so a 0.40 threshold flags almost nothing; it is NOT a calibrated uncertainty measure.",
    "dataset": {"name": "MosqVision-3K", "doi": "10.5281/zenodo.14238701", "files": int(len(man)), "unique_files_md5": int(man.md5.nunique()),
                "max_copies_of_one_file": int(dup_counts.max()),
                "unique_per_split_class": summary["unique_per_split_class"]},
    "metrics_as_originally_reported_with_duplicates": {"test_accuracy": repro["test"], "val_accuracy": repro["val"],
                                                       "reproduced_with_package_preprocessing": bool(repro_ok)},
    "metrics_unique_images": json.loads(unique_eval.to_json(orient="records")), "balanced_accuracy_unique_test": bal,
    "near_duplicate_leakage_check": leak, "calibration_unique_images": calib, "background_shortcut_tests": border_res,
    "ood_probes": json.loads(ood.to_json(orient="records")), "robustness_unique_test": json.loads(rob.to_json(orient="records")),
    "limitations": ["genus-level only", "not pathogen detection", "training data not Moroccan", "no field validation yet",
                    "heavy exact duplication; few unique Culex images", "see background-shortcut tests", "single random split, single source dataset"],
}
(OUT / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
(OUT / "environment.json").write_text(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "pillow": PIL.__version__,
    "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__, "in_colab": IN_COLAB}, indent=1))
print("model_card.json written")
""")

code(r"""
# ===== 12. ZIP + DOWNLOAD =====
zip_path = shutil.make_archive(str(OUT), "zip", root_dir=OUT)
print("Created", zip_path, f"({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
print("Unzip it into reports/dataset_audit/v1_baseline/<run-name>/ in the project.")
if IN_COLAB:
    files.download(zip_path)
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                   "colab": {"provenance": []}},
      "cells": []}
for i, (kind, src) in enumerate(CELLS):
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True), "id": f"c{i:02d}"}
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    nb["cells"].append(cell)

if __name__ == "__main__":
    out = sys.argv[1]
    if out.endswith(".py"):
        open(out, "w", encoding="utf-8").write("\n\n".join(s for k, s in CELLS if k == "code"))
    else:
        open(out, "w", encoding="utf-8").write(json.dumps(nb, indent=1, ensure_ascii=False))
    print("wrote", out)
