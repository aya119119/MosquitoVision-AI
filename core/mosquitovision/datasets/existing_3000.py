"""SUPERSEDED by verified_groups.py (pHash can link different photos; see V1_BASELINE_AUDIT.md section 2b).

Dataset A (MosqVision-3K, Zenodo 10.5281/zenodo.14238701): manifest, near-duplicate groups, leakage-safe split.

Run:
    python -m mosquitovision.datasets.existing_3000 --data-dir data/raw/existing_3000/Mosquito_dataset

Writes data/splits/existing_3000_groups.csv with one row per FILE:
    relpath, label, md5, group, split_v2
and reports/dataset_audit/existing_3000/linking_threshold.csv (how many cross-label links each threshold makes,
which is how the threshold in config.yaml was checked). split_v2 keeps every group (exact copies + mirrored /
rotated copies) inside one partition. The ORIGINAL V1 split is not changed (V1 is frozen); split_v2 is for V2.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.config import load_config, repo_path
from .dedup import compute_hashes, file_md5, min_dihedral_distance, near_duplicate_groups
from .splits import assert_no_group_leakage, group_stratified_split

log = logging.getLogger(__name__)
FOLDER_TO_LABEL = {"AEDES": "Aedes", "ANOPHELES": "Anopheles", "CULEX": "Culex"}


def build_manifest(data_dir: Path) -> pd.DataFrame:
    """One row per image file with its genus label (from the folder name) and md5."""
    rows = [{"relpath": p.relative_to(data_dir).as_posix(), "label": FOLDER_TO_LABEL[p.parent.name], "md5": file_md5(p)}
            for p in sorted(data_dir.rglob("*.jpg")) if p.parent.name in FOLDER_TO_LABEL]
    return pd.DataFrame(rows)


def linking_report(labels: np.ndarray, dist: np.ndarray, thresholds=(2, 4, 6, 8)) -> pd.DataFrame:
    """For each pHash threshold: number of linked pairs within the same label and across labels.

    A copy of a photo should never carry two different genus labels, so cross-label links estimate how many
    links at that threshold are false matches (similar backgrounds) rather than real copies.
    """
    iu = np.triu_indices(len(labels), k=1)
    same = labels[iu[0]] == labels[iu[1]]
    d = dist[iu]
    return pd.DataFrame([{"max_hamming": t, "links_same_label": int(((d <= t) & same).sum()),
                          "links_cross_label": int(((d <= t) & ~same).sum())} for t in thresholds])


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=repo_path(cfg["datasets"]["existing_3000"]["raw_dir"]) / "Mosquito_dataset")
    ap.add_argument("--out", default=repo_path(cfg["paths"]["splits"]) / "existing_3000_groups.csv")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir)

    man = build_manifest(data_dir)
    log.info(f"{len(man)} files, {man.md5.nunique()} unique by md5")
    uniq = man.drop_duplicates("md5").reset_index(drop=True)
    hashes = compute_hashes(data_dir / r for r in uniq.relpath)
    dist = min_dihedral_distance(hashes)

    report_dir = repo_path(cfg["paths"]["reports"]) / "dataset_audit" / "existing_3000"
    report_dir.mkdir(parents=True, exist_ok=True)
    rep = linking_report(uniq.label.values, dist)
    rep.to_csv(report_dir / "linking_threshold.csv", index=False)
    log.info("\n" + rep.to_string(index=False))

    t = cfg["audit"]["near_duplicate_max_hamming"]
    # same-label links only: a cross-label "copy" is a false match, never a reason to merge two genera
    g = near_duplicate_groups(uniq.md5.tolist(), hashes, max_hamming=t, labels=uniq.label.tolist(), link_across_labels=False)
    uniq["group"] = [f"g{x:04d}" for x in g]
    fr = cfg["audit"]["split_fractions"]
    uniq["split_v2"] = group_stratified_split(uniq.group, uniq.label, (fr["train"], fr["val"], fr["test"]), seed=cfg["project"]["seed"])
    assert_no_group_leakage(uniq.group, uniq.split_v2)

    out = man.merge(uniq[["md5", "group", "split_v2"]], on="md5")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    summary = out.drop_duplicates("group").groupby(["split_v2", "label"]).size().unstack(fill_value=0)
    log.info(f"\nindependent groups per split/label (max_hamming={t}):\n{summary}")
    summary.to_csv(report_dir / "split_v2_groups_per_class.csv")
    log.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
