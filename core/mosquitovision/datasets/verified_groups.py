"""Verified duplicate groups for Dataset A (MosqVision-3K), and what they mean for Baseline V1.

Replaces the perceptual-hash grouping of existing_3000.py: here two images share a group only if one can be
geometrically aligned onto the other so that the fine detail matches (datasets/verify.py).

Run (about 30 minutes on a laptop CPU):
    python -m mosquitovision.datasets.verified_groups --data-dir <...>/Mosquito_dataset

Writes
    reports/dataset_audit/existing_3000/verified_pairs.csv     every verified candidate pair with its score
    reports/dataset_audit/existing_3000/verified_summary.json  groups, split overlap and V1 accuracy by overlap
    reports/dataset_audit/existing_3000/verified_gallery.png   pairs just above and below the threshold (look!)
    data/splits/existing_3000_verified_groups.csv              one row per file: relpath, label, md5, group, split_v2
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ..utils.config import load_config, repo_path
from .dedup import compute_hashes, min_dihedral_distance
from .existing_3000 import build_manifest
from .splits import assert_no_group_leakage, group_stratified_split
from .verify import COPY_SCORE, candidate_pairs, compare, features_pair

log = logging.getLogger(__name__)


def connected_groups(n: int, links) -> np.ndarray:
    """Group id (smallest member index) for each of n items, given linked pairs (union-find)."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in links:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(n)])


def gallery(pairs: pd.DataFrame, paths, out: Path, per_band: int = 6) -> None:
    """Save example pairs around the threshold so a person can check the decision."""
    bands = [("clear copies", 0.85, 1.01), ("just above", COPY_SCORE, COPY_SCORE + 0.1),
             ("just below", COPY_SCORE - 0.15, COPY_SCORE)]
    rows = []
    for name, lo, hi in bands:
        sel = pairs[(pairs.score >= lo) & (pairs.score < hi)]
        rows += [(name, r) for r in sel.sample(min(per_band, len(sel)), random_state=0).itertuples()]
    if not rows:
        return
    sheet = Image.new("RGB", (2 * 230, len(rows) * 245), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (name, r) in enumerate(rows):
        y = k * 245
        draw.text((4, y + 4), f"{name}  score={r.score:.2f}", fill="black")
        sheet.paste(Image.open(paths[r.i]).convert("RGB").resize((224, 224)), (3, y + 18))
        sheet.paste(Image.open(paths[r.j]).convert("RGB").resize((224, 224)), (233, y + 18))
    sheet.save(out)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=repo_path(cfg["datasets"]["existing_3000"]["raw_dir"]) / "Mosquito_dataset")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=25)
    args = ap.parse_args(argv)
    data_dir, t0 = Path(args.data_dir), time.time()
    report = repo_path(cfg["paths"]["reports"]) / "dataset_audit" / "existing_3000"
    report.mkdir(parents=True, exist_ok=True)

    man = build_manifest(data_dir)
    uniq = man.drop_duplicates("md5").reset_index(drop=True)
    paths = [data_dir / r for r in uniq.relpath]
    cv2.setNumThreads(1)
    feats = [features_pair(Image.open(p)) for p in paths]
    log.info(f"features for {len(uniq)} unique images ({time.time() - t0:.0f} s)")

    cands = candidate_pairs(feats, top_k=args.top_k)
    dist = min_dihedral_distance(compute_hashes(paths))
    cands |= {(int(i), int(j)) for i, j in zip(*np.where(np.triu(dist <= 6, 1)))}
    cands = sorted(cands)
    log.info(f"{len(cands)} candidate pairs to verify ({time.time() - t0:.0f} s)")

    def check(pair):
        i, j = pair
        m = compare(feats[i], feats[j][0])
        if m.score < COPY_SCORE:                       # verification is directional: try the other way round too
            back = compare(feats[j], feats[i][0])
            m = back if back.score > m.score else m
        return i, j, round(m.score, 4), m.inliers, int(m.mirrored), int(dist[i, j])

    results = []
    with ThreadPoolExecutor(args.threads) as ex:
        for k, row in enumerate(ex.map(check, cands)):
            results.append(row)
            if (k + 1) % 2000 == 0:
                log.info(f"  verified {k + 1}/{len(cands)} ({time.time() - t0:.0f} s)")
    pairs = pd.DataFrame(results, columns=["i", "j", "score", "inliers", "mirrored", "phash"])
    pairs["a"], pairs["b"] = uniq.relpath.values[pairs.i], uniq.relpath.values[pairs.j]
    pairs.to_csv(report / "verified_pairs.csv", index=False)

    copies = pairs[pairs.score >= COPY_SCORE]
    same = uniq.label.values[copies.i] == uniq.label.values[copies.j]
    g = connected_groups(len(uniq), copies.loc[same, ["i", "j"]].itertuples(index=False, name=None))
    uniq["group"] = [f"v{x:04d}" for x in g]
    fr = cfg["audit"]["split_fractions"]
    uniq["split_v2"] = group_stratified_split(uniq.group, uniq.label, (fr["train"], fr["val"], fr["test"]),
                                              seed=cfg["project"]["seed"])
    assert_no_group_leakage(uniq.group, uniq.split_v2)
    man.merge(uniq[["md5", "group", "split_v2"]], on="md5").to_csv(
        repo_path(cfg["paths"]["splits"]) / "existing_3000_verified_groups.csv", index=False)

    summary = {
        "method": "SIFT + RANSAC similarity alignment + fine-detail correlation (datasets/verify.py)",
        "copy_score_threshold": COPY_SCORE, "unique_images": len(uniq), "candidate_pairs": len(cands),
        "verified_copy_pairs": int(len(copies)), "verified_copy_pairs_cross_label": int((~same).sum()),
        "score_histogram": dict(zip([f"{x / 10:.1f}" for x in range(10)],
                                    np.histogram(pairs.score.clip(0, 0.999), bins=10, range=(0, 1))[0].tolist())),
        "phash_le4_pairs": int((pairs.phash <= 4).sum()),
        "phash_le4_pairs_confirmed": int(((pairs.phash <= 4) & (pairs.score >= COPY_SCORE)).sum()),
        "verified_pairs_missed_by_phash_le4": int(((pairs.phash > 4) & (pairs.score >= COPY_SCORE)).sum()),
        "independent_groups_per_class": uniq.groupby("label").group.nunique().to_dict(),
        "largest_group": int(uniq.group.value_counts().max()),
        "split_v2_groups": uniq.drop_duplicates("group").groupby(["label", "split_v2"]).size().unstack(
            fill_value=0).to_dict(orient="index"),
    }

    # How does the ORIGINAL V1 split fare? (V1's own split and predictions, recorded by the V1 audit)
    preds_csv = repo_path("reports/dataset_audit/v1_baseline/exp2_local_run/predictions_all_rows.csv")
    if preds_csv.is_file():
        v1 = pd.read_csv(preds_csv).drop_duplicates("md5").set_index("md5")
        split = v1.loc[uniq.md5, "split"].values
        correct = (v1.loc[uniq.md5, "pred"].values == v1.loc[uniq.md5, "y"].values)
        twin = np.zeros(len(uniq), bool)
        for i, j in copies[["i", "j"]].itertuples(index=False, name=None):
            for a, b in ((i, j), (j, i)):
                if split[a] != "train" and split[b] == "train":
                    twin[a] = True
        block = {}
        for s in ("val", "test"):
            for name, mask in (("with_verified_copy_in_train", twin), ("without_copy_in_train", ~twin)):
                m = (split == s) & mask
                block[f"{s}_{name}"] = {
                    "n": int(m.sum()), "accuracy": round(float(correct[m].mean()), 4) if m.any() else None,
                    "per_class_correct": {lab: f"{int(correct[m & (uniq.label.values == lab)].sum())}/"
                                               f"{int((m & (uniq.label.values == lab)).sum())}"
                                          for lab in sorted(uniq.label.unique())}}
        summary["original_v1_split"] = block
    summary["seconds"] = round(time.time() - t0)
    (report / "verified_summary.json").write_text(json.dumps(summary, indent=2))
    gallery(pairs, paths, report / "verified_gallery.png")
    log.info(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
