"""Dataset C: Comprehensive Mosquito Wing Image Repository (BioImage Archive S-BIAD1478, CC BY 4.0).

Paper: Sauer et al., Scientific Data, doi:10.1038/s41597-025-05043-3. Data: doi:10.6019/S-BIAD1478.

Why this module exists: the archive is far too large to download whole (the v2 per-genus zips are 89 GB for
Aedes, 83 GB for Culex, 17 GB for Anopheles). The v3 release, however, publishes every wing image as a single TIFF,
so we can read the metadata CSV first and then download only the images we actually need.

Facts this code relies on (checked on 2026-11-27, see reports/dataset_audit/wing_repository/):
- Metadata: WingImages_v3/00_metadata/00_metadata_v3.csv, UTF-8, separator ";", first column is an unnamed row index.
- Image file list with sizes: Files/filelist.json (v3) and Files/file_list.json (v2, holds the 741 segmentation masks).
- A v3 image lives at Files/WingImages_v3/<family>/<File Name>. The "fileLink" column of the Darwin Core CSV points to
  WingImages_Database_v3/..., which returns HTTP 404, so URLs are built from the file list instead.
- "Specimen ID" identifies one insect; both wings of one insect (and repeated photos) share it. Images of one
  specimen must therefore stay in one partition, or the test set would contain the training insect.

Run (writes data/splits/wing_repository_selection.csv and tables under reports/dataset_audit/wing_repository/):
    python -m mosquitovision.datasets.wing_repository --cache-dir <folder for downloads> [--inspect-masks 5]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import requests

from ..utils.config import load_config, repo_path
from .splits import assert_no_group_leakage, group_stratified_split

log = logging.getLogger(__name__)

# --- Archive locations (verified by HTTP requests on 2026-11-27) ---------------------------------------------------
ARCHIVE_FILES_URL = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/478/S-BIAD1478/Files"
METADATA_RELPATH = "WingImages_v3/00_metadata/00_metadata_v3.csv"
FILELIST_V3_RELPATH = "filelist.json"      # v3 images, [{"path", "size", "type"}]; filelist.tsv has paths only
FILELIST_V2_RELPATH = "file_list.json"     # v2 release: zips, v1/v2 metadata and the segmentation masks
MASK_DIR_RELPATH = "MosquitoWingImages_v2/Files/annotations/segmentation_labels"

# --- Polite-client settings ---------------------------------------------------------------------------------------
USER_AGENT = "research-client/0.1 (dataset audit)"   # generic: no personal information
REQUEST_PAUSE_S = 0.5                                 # pause after every request
MAX_RETRIES = 4                                       # retry with exponential backoff (1, 2, 4, 8 s)

# --- Heuristics. They are not in config.yaml yet, see the audit report ("needed config changes"). ----------------
BALANCED_MAX_IMAGES_PER_GENUS = 600      # heuristic size of the balanced pilot subset
MIN_PLAUSIBLE_IMAGE_BYTES = 1_000_000    # a full-size wing TIFF is >= 2.1 MB; one listed file is 4096 B (truncated)

TARGET_GENERA = ("Aedes", "Anopheles", "Culex")

# Real column names of 00_metadata_v3.csv -> short snake_case names used in the code.
COLUMN_MAP: Dict[str, str] = {
    "1. Taxonomic Level": "family",
    "2. Taxonomic Level": "genus",
    "3. Taxonomic Level": "species_group",     # complex/pair/group; the Darwin Core file calls it taxon_subgenus
    "4. Taxonomic Level": "species",           # specific epithet only, e.g. "aegypti"
    "5. Taxonomic Level": "infraspecific",     # e.g. "biotype molestus"
    "Capture location": "capture_location",
    "Capture location - LAT": "lat",
    "Capture location - LONG": "lon",
    "Capture method": "capture_method",
    "Date of Sample Collection": "collection_date",
    "Device": "device",
    "File Name": "file_name",
    "Image ID": "image_id",
    "Method of Identification": "identification_method",
    "Organisation": "organisation",
    "Project": "project",
    "Sex": "sex_raw",
    "Specimen ID": "specimen_id",
    "Wing side": "wing_side_raw",
    "Damaged Wing": "damaged_raw",
    "Landmark Label": "landmark_label_raw",
    "Segmentation Label": "segmentation_label_raw",
    "Country": "country_raw",
}

# Tokens the curators used for "no value". "-" in the taxonomy columns means "rank not applicable / not given".
MISSING_TOKENS = ("", "MISSING VALUE", "-")

# Spelling variants seen in the real Country column (value -> canonical English short name).
COUNTRY_CANON = {
    "Republic Of Moldova": "Moldova",
    "Cote d'Ivoire": "Côte d'Ivoire",
    "Côte D'Ivoire": "Côte d'Ivoire",
    "Gabun": "Gabon",                                   # German spelling
    "Bosnia And Hercegovina": "Bosnia and Herzegovina",
}
# "X" also appears as sex/wing-side code; its meaning is not documented in the CSV, so it is treated as unknown.
SEX_CODES = {"F": "female", "M": "male"}
WING_SIDE_CODES = {"L": "left", "R": "right"}
LABEL_FLAGS = {"labeled": True, "not labeled": False}
SPECIES_GROUP_FIXES = {"morsitans-fuminpennis-pair": "morsitans-fumipennis-pair"}   # typo in the CSV


# ==================================================================================================================
# Download helpers
# ==================================================================================================================
def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def download_cached(url: str, dest: Path, session: Optional[requests.Session] = None) -> Path:
    """Download `url` to `dest` unless `dest` already exists; retry with exponential backoff.

    The file is written to `<dest>.part` and renamed at the end, so an interrupted download never looks complete.
    """
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        log.debug("cached: %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = session or _session()
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(MAX_RETRIES):
        try:
            with session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            tmp.replace(dest)
            log.info("downloaded %s (%d bytes)", url, dest.stat().st_size)
            return dest
        except requests.RequestException as err:
            wait = 2 ** attempt
            log.warning("attempt %d failed for %s (%s); retrying in %d s", attempt + 1, url, err, wait)
            time.sleep(wait)
        finally:
            time.sleep(REQUEST_PAUSE_S)
    raise RuntimeError(f"could not download {url} after {MAX_RETRIES} attempts")


def archive_url(relpath: str) -> str:
    """Public HTTPS URL of a file given its path relative to the archive's Files/ folder."""
    return f"{ARCHIVE_FILES_URL}/{relpath}"


def download_metadata(cache_dir: Path) -> Path:
    """Download (once) the v3 metadata CSV into `cache_dir` and return its local path."""
    return download_cached(archive_url(METADATA_RELPATH), Path(cache_dir) / Path(METADATA_RELPATH).name)


def download_file_lists(cache_dir: Path) -> Dict[str, Path]:
    """Download (once) the v3 and v2 JSON file lists (paths + sizes in bytes)."""
    return {name: download_cached(archive_url(rel), Path(cache_dir) / rel)
            for name, rel in (("v3", FILELIST_V3_RELPATH), ("v2", FILELIST_V2_RELPATH))}


def load_file_list(path: Path) -> pd.DataFrame:
    """Read a BioStudies JSON file list into columns relpath, size_bytes, file_name."""
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    fl = pd.DataFrame(rows).rename(columns={"path": "relpath", "size": "size_bytes"})
    fl["file_name"] = fl["relpath"].str.rsplit("/", n=1).str[-1]
    return fl[["relpath", "size_bytes", "file_name"]]


# ==================================================================================================================
# Metadata normalisation
# ==================================================================================================================
def _clean_text(s: pd.Series) -> pd.Series:
    """Strip whitespace (including non-breaking spaces) and turn missing-value tokens into NaN."""
    s = s.astype("string").str.replace(" ", " ", regex=False).str.strip()
    return s.mask(s.isin(MISSING_TOKENS))


def _map_codes(s: pd.Series, codes: Dict) -> pd.Series:
    """Map coded values (e.g. 'F' -> 'female'); anything not in `codes` (X, missing) becomes NaN."""
    return s.map(codes).astype("object")


def _normalise_species_group(s: pd.Series) -> pd.Series:
    """'cinereus-geminus pair' and 'cinereus-geminus-pair' are the same group: unify the spelling."""
    s = s.str.replace(r"\s+pair$", "-pair", regex=True)
    return s.replace(SPECIES_GROUP_FIXES)


def _identification_level(df: pd.DataFrame) -> pd.Series:
    """Finest rank that was recorded: 'species', 'species_group' or 'genus'."""
    level = pd.Series("genus", index=df.index, dtype="object")
    level[df["species_group"].notna()] = "species_group"
    level[df["species"].notna()] = "species"
    return level


def _taxon_label(df: pd.DataFrame) -> pd.Series:
    """Readable label at the finest recorded rank, e.g. 'Aedes aegypti', 'Culex pipiens s.l.-torrentium-pair'."""
    finest = df["species"].fillna(df["species_group"])
    return (df["genus"].fillna("?") + " " + finest.fillna("sp.")).astype("object")


def normalise_metadata(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename the real CSV columns, clean messy values and add derived columns.

    Derived columns: sex ('female'/'male'/NaN), wing_side ('left'/'right'/NaN), damaged / landmark_labeled /
    segmentation_labeled (True/False/<NA>), country (canonical), identification_level, taxon_label and
    specimen_key = '<project>|<specimen_id>' (the grouping key for leakage-safe splits).
    """
    df = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")]).rename(columns=COLUMN_MAP)
    for col in df.columns:
        df[col] = _clean_text(df[col])
    df["species_group"] = _normalise_species_group(df["species_group"])
    df["country"] = df["country_raw"].replace(COUNTRY_CANON)
    df["sex"] = _map_codes(df["sex_raw"], SEX_CODES)
    df["wing_side"] = _map_codes(df["wing_side_raw"], WING_SIDE_CODES)
    df["damaged"] = df["damaged_raw"].map({"True": True, "False": False}).astype("boolean")
    df["landmark_labeled"] = df["landmark_label_raw"].map(LABEL_FLAGS).astype("boolean")
    df["segmentation_labeled"] = df["segmentation_label_raw"].map(LABEL_FLAGS).astype("boolean")
    for col in ("lat", "lon"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["identification_level"] = _identification_level(df)
    df["taxon_label"] = _taxon_label(df)
    df["specimen_key"] = _specimen_key(df)
    return df


def _specimen_key(df: pd.DataFrame) -> pd.Series:
    """Group key per insect. Project is part of the key because numeric IDs (0, 1, 2...) are per-project counters.

    An image without a specimen ID becomes its own group (we cannot prove it shares an insect with anything).
    """
    key = df["project"].fillna("?") + "|" + df["specimen_id"]
    return key.fillna("image|" + df["image_id"].fillna(df["file_name"])).astype("object")


def load_metadata(path: Path) -> pd.DataFrame:
    """Read 00_metadata_v3.csv (UTF-8, ';'-separated) as text and normalise it (see normalise_metadata)."""
    # dtype=str + keep_default_na=False: read every cell verbatim, so we decide what counts as missing
    raw = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, encoding="utf-8")
    return normalise_metadata(raw)


def culicidae_subset(df: pd.DataFrame, genera: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Rows of family Culicidae (mosquitoes), optionally restricted to the given genera."""
    out = df[df["family"] == "Culicidae"]
    if genera is not None:
        out = out[out["genus"].isin(list(genera))]
    return out.copy()


# ==================================================================================================================
# Summaries
# ==================================================================================================================
def _count_by_genus(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Images per value of `col` (rows) and genus (columns), missing values shown as '<missing>'."""
    return pd.crosstab(df[col].astype("object").fillna("<missing>"), df["genus"], margins=True, margins_name="total")


def specimen_repetition(df: pd.DataFrame) -> pd.DataFrame:
    """How many specimens have 1, 2, 3... images, per genus."""
    per = df.groupby(["genus", "specimen_key"]).size().rename("images_per_specimen").reset_index()
    return pd.crosstab(per["images_per_specimen"], per["genus"], margins=True, margins_name="total")


def summarise(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Audit tables (one DataFrame per topic) for a metadata subset."""
    genus = df.groupby("genus").agg(images=("file_name", "size"), specimens=("specimen_key", "nunique"),
                                    species_labels=("taxon_label", "nunique"), projects=("project", "nunique"),
                                    devices=("device", "nunique"), countries=("country", "nunique"))
    tables = {"genus": genus.sort_values("images", ascending=False)}
    for col in ("identification_level", "taxon_label", "sex", "wing_side", "device", "country", "project",
                "damaged", "segmentation_labeled", "landmark_labeled", "identification_method"):
        tables[col] = _count_by_genus(df, col)
    tables["specimen_repetition"] = specimen_repetition(df)
    tables["specimen_label_conflicts"] = specimen_label_conflicts(df)
    return tables


def specimen_label_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    """Specimens whose images carry more than one genus (a metadata error: one insect has one genus)."""
    n_genera = df.groupby("specimen_key")["genus"].nunique()
    bad = n_genera[n_genera > 1].index
    return (df[df["specimen_key"].isin(bad)].groupby(["specimen_key", "genus"]).size()
            .rename("images").reset_index())


# ==================================================================================================================
# Download manifest and leakage-safe split
# ==================================================================================================================
def attach_files(df: pd.DataFrame, file_list: pd.DataFrame) -> pd.DataFrame:
    """Add relpath, size_bytes and url from the archive file list (NaN where the image is not in the archive)."""
    out = df.merge(file_list, on="file_name", how="left", validate="one_to_one")
    out["url"] = out["relpath"].map(archive_url, na_action="ignore")
    return out


def cap_by_groups(df: pd.DataFrame, by: Sequence[str], cap: int, seed: int) -> pd.DataFrame:
    """Keep at most `cap` images per value of `by`, adding WHOLE specimens in random order.

    Adding whole specimens (never single images) keeps both wings of an insect together; a specimen that would
    push the total over `cap` is skipped, so the result can be slightly below `cap`.
    """
    rng = np.random.default_rng(seed)
    keep = []
    for _, part in df.groupby(list(by), sort=True):
        sizes = part.groupby("specimen_key").size()
        order = sizes.index.to_numpy(dtype=object)
        rng.shuffle(order)
        total, chosen = 0, []
        for key in order:
            if total + sizes[key] <= cap:
                chosen.append(key)
                total += sizes[key]
        keep.append(part[part["specimen_key"].isin(chosen)])
    return pd.concat(keep) if keep else df.iloc[0:0]


def _drop(df: pd.DataFrame, mask: pd.Series, reason: str) -> pd.DataFrame:
    """Remove rows where `mask` is True and log how many and why."""
    mask = mask.fillna(False).astype(bool)
    if mask.any():
        log.info("excluded %d images: %s", int(mask.sum()), reason)
    return df[~mask]


def build_selection(df: pd.DataFrame, file_list: pd.DataFrame, genera: Sequence[str] = TARGET_GENERA,
                    exclude_damaged: bool = True, max_per_species: Optional[int] = None,
                    max_per_genus: Optional[int] = BALANCED_MAX_IMAGES_PER_GENUS, seed: int = 42,
                    fractions: Sequence[float] = (0.70, 0.15, 0.15)) -> pd.DataFrame:
    """Download manifest for a wing-image genus classifier, with leakage-safe split columns.

    Steps: keep Culicidae of `genera` -> drop images missing from the archive or truncated -> drop damaged wings
    (if asked; unknown damage status is kept) -> drop specimens whose images disagree on the genus -> optionally cap
    images per species (whole specimens) -> split by specimen (`split`) and, separately, by project
    (`split_by_project`) -> flag a balanced subset (`in_balanced_subset`: at most `max_per_genus` images per genus,
    drawn inside each split so the subset keeps the split fractions).
    """
    sel = attach_files(culicidae_subset(df, genera), file_list)
    sel = _drop(sel, sel["relpath"].isna(), "file not in archive file list")
    sel = _drop(sel, sel["size_bytes"] < MIN_PLAUSIBLE_IMAGE_BYTES, f"file smaller than {MIN_PLAUSIBLE_IMAGE_BYTES} B")
    if exclude_damaged:
        sel = _drop(sel, sel["damaged"] == True, "wing marked damaged")  # noqa: E712 (nullable boolean)
    conflicts = specimen_label_conflicts(sel)["specimen_key"].unique()
    sel = _drop(sel, sel["specimen_key"].isin(conflicts), "specimen carries more than one genus")
    if max_per_species is not None:
        sel = cap_by_groups(sel, ["taxon_label"], max_per_species, seed)
    sel = sel.sort_values("file_name").reset_index(drop=True)
    sel["split"] = group_stratified_split(sel["specimen_key"], sel["genus"], fractions, seed=seed)
    assert_no_group_leakage(sel["specimen_key"], sel["split"])
    # A project-level split is a harder test: no project (= lab, device, colony) is seen in training.
    sel["split_by_project"] = group_stratified_split(sel["project"].fillna("?"), sel["genus"], fractions, seed=seed)
    sel["in_balanced_subset"] = _balanced_flag(sel, max_per_genus, fractions, seed)
    return sel[MANIFEST_COLUMNS]


def _balanced_flag(sel: pd.DataFrame, max_per_genus: Optional[int], fractions: Sequence[float],
                   seed: int) -> pd.Series:
    """True for images in the balanced subset: per (genus, split) cap = max_per_genus x split fraction."""
    if max_per_genus is None:
        return pd.Series(True, index=sel.index)
    caps = dict(zip(("train", "val", "test"), fractions))
    chosen = [cap_by_groups(part, ["genus"], int(round(max_per_genus * caps[split])), seed)
              for split, part in sel.groupby("split")]
    return sel.index.isin(pd.concat(chosen).index)


MANIFEST_COLUMNS = ["file_name", "relpath", "url", "size_bytes", "genus", "taxon_label", "identification_level",
                    "sex", "wing_side", "damaged", "device", "project", "country", "specimen_id", "specimen_key",
                    "segmentation_labeled", "landmark_labeled", "split", "split_by_project", "in_balanced_subset"]


def split_composition(manifest: pd.DataFrame, col: str, split_col: str = "split") -> pd.DataFrame:
    """Images per value of `col` (project, device...) x (split, genus): shows confounders inside each split."""
    return pd.crosstab(manifest[col].fillna("<missing>"), [manifest[split_col], manifest["genus"]])


def estimate_download_size(manifest: pd.DataFrame) -> pd.DataFrame:
    """Images and bytes per genus plus a total row; sizes come from the archive file list (GB = 1e9 bytes)."""
    by = manifest.groupby("genus").agg(images=("file_name", "size"), bytes=("size_bytes", "sum"))
    by.loc["total"] = by.sum()
    by["GB"] = (by["bytes"] / 1e9).round(2)
    return by.astype({"images": int, "bytes": "int64"})


# ==================================================================================================================
# Segmentation masks
# ==================================================================================================================
def mask_table(file_list_v2: pd.DataFrame, file_list_v3: pd.DataFrame) -> pd.DataFrame:
    """The v2 segmentation masks with their matching v3 wing image (same stem: <name>.png <-> <name>.tif)."""
    masks = file_list_v2[file_list_v2["relpath"].str.startswith(MASK_DIR_RELPATH + "/")].copy()
    masks["stem"] = masks["file_name"].str.replace(r"\.png$", "", regex=True)
    images = file_list_v3.assign(stem=file_list_v3["file_name"].str.replace(r"\.tif$", "", regex=True))
    return masks.merge(images, on="stem", how="left", suffixes=("_mask", "_image"))


def choose_masks(masks: pd.DataFrame, metadata: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Pick `n` masks spread over genus and device (round-robin over the (genus, device) cells, seeded)."""
    m = masks.merge(metadata[["file_name", "genus", "device", "project"]], left_on="file_name_image",
                    right_on="file_name", how="left")
    m = m[m["relpath_image"].notna()]
    rng = np.random.default_rng(seed)
    cells = [part.sample(frac=1.0, random_state=int(rng.integers(1 << 31))) for _, part in m.groupby(["genus", "device"])]
    picked, i = [], 0
    while len(picked) < n and any(i < len(c) for c in cells):
        picked += [c.iloc[i] for c in cells if i < len(c)][: n - len(picked)]
        i += 1
    return pd.DataFrame(picked).reset_index(drop=True)


def describe_mask(mask: np.ndarray, top: int = 3) -> Dict[str, object]:
    """Shape, dtype and value distribution of a mask array.

    Reports the number of distinct values, the `top` most frequent ones, and the share of pixels that are 0, at the
    maximum value, and in between. Many in-between values mean a soft (grey-level) mask, not a binary label image.
    """
    values, counts = np.unique(mask, return_counts=True)
    order = np.argsort(counts)[::-1][:top]
    vmax = values.max()
    return {"shape": tuple(mask.shape), "dtype": str(mask.dtype), "n_unique_values": int(len(values)),
            "min": int(values.min()), "max": int(vmax),
            "most_frequent": {int(values[i]): int(counts[i]) for i in order},
            "share_zero": round(float((mask == 0).mean()), 4),
            "share_max": round(float((mask == vmax).mean()), 4),
            "share_between": round(float(((mask > 0) & (mask < vmax)).mean()), 4),
            "share_ge_128": round(float((mask >= 128).mean()), 4)}


def inspect_masks(chosen: pd.DataFrame, cache_dir: Path, figure_path: Path) -> pd.DataFrame:
    """Download the chosen masks + wing images, describe them and save an overlay figure."""
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, session = [], _session()
    fig, axes = plt.subplots(3, len(chosen), figsize=(3.6 * len(chosen), 6), squeeze=False)
    for col, (_, r) in enumerate(chosen.iterrows()):
        mpath = download_cached(archive_url(r["relpath_mask"]), Path(cache_dir) / r["relpath_mask"], session)
        ipath = download_cached(archive_url(r["relpath_image"]), Path(cache_dir) / r["relpath_image"], session)
        with Image.open(mpath) as m, Image.open(ipath) as im:
            mask = np.asarray(m)
            info = {"mask": r["file_name_mask"], "genus": r["genus"], "device": r["device"], "mask_mode": m.mode,
                    "image_mode": im.mode, "image_size_wh": im.size, "mask_size_wh": m.size,
                    "image_bytes": int(r["size_bytes_image"]), **describe_mask(mask)}
            # show the image at the mask resolution so both arrays line up pixel for pixel
            small = np.asarray(im.convert("RGB").resize(m.size, Image.BILINEAR))
        rows.append(info)
        ax_img, ax_mask, ax_over = axes[0, col], axes[1, col], axes[2, col]
        ax_img.imshow(small)
        ax_img.set_title(f"{r['genus']} | {r['device']}", fontsize=8)
        ax_mask.imshow(mask, cmap="gray", vmin=0, vmax=255)
        ax_mask.set_title("mask (grey values)", fontsize=8)
        ax_over.imshow(small)
        # zeros transparent, every other value drawn in colour: shows where the mask sits on the wing
        ax_over.imshow(np.ma.masked_equal(mask, 0), cmap="autumn", alpha=0.5, vmin=0, vmax=255)
        ax_over.set_title("overlay (mask > 0)", fontsize=8)
        for ax in (ax_img, ax_mask, ax_over):
            ax.axis("off")
    fig.suptitle("S-BIAD1478: v2 segmentation masks and matching v3 wing images (image resized to mask size)",
                 fontsize=10)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


# ==================================================================================================================
# Command line
# ==================================================================================================================
def _write_tables(tables: Dict[str, pd.DataFrame], out_dir: Path, prefix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{prefix}{name}.csv")


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Download metadata + file lists, write audit tables, the selection manifest and (optionally) mask checks."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", default=repo_path(cfg["datasets"]["wing_repository"]["raw_dir"]))
    ap.add_argument("--out", default=repo_path(cfg["paths"]["splits"]) / "wing_repository_selection.csv")
    ap.add_argument("--report-dir", default=repo_path(cfg["paths"]["reports"]) / "dataset_audit" / "wing_repository")
    ap.add_argument("--inspect-masks", type=int, default=0, help="download and inspect N masks + images")
    args = ap.parse_args(argv)
    cache, report = Path(args.cache_dir), Path(args.report_dir)
    seed, fr = cfg["project"]["seed"], cfg["audit"]["split_fractions"]
    fractions = (fr["train"], fr["val"], fr["test"])

    meta = load_metadata(download_metadata(cache))
    lists = download_file_lists(cache)
    v3, v2 = load_file_list(lists["v3"]), load_file_list(lists["v2"])
    log.info("metadata rows %d, v3 files %d, v2 files %d", len(meta), len(v3), len(v2))

    _write_tables({"family": meta["family"].value_counts().to_frame("images")}, report / "tables", "all_")
    _write_tables(summarise(culicidae_subset(meta)), report / "tables", "culicidae_")
    _write_tables(summarise(culicidae_subset(meta, TARGET_GENERA)), report / "tables", "target_")

    manifest = build_selection(meta, v3, TARGET_GENERA, exclude_damaged=True, seed=seed, fractions=fractions)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out, index=False)
    sizes = {"all_target": estimate_download_size(manifest),
             "balanced": estimate_download_size(manifest[manifest["in_balanced_subset"]])}
    comp = {f"{name}_by_{col}": split_composition(manifest if name == "all" else manifest[manifest.in_balanced_subset], col)
            for name in ("all", "balanced") for col in ("project", "device")}
    comp["all_split_counts"] = pd.crosstab(manifest["split"], manifest["genus"], margins=True)
    comp["all_split_by_project_counts"] = pd.crosstab(manifest["split_by_project"], manifest["genus"], margins=True)
    comp["balanced_split_counts"] = pd.crosstab(manifest.loc[manifest.in_balanced_subset, "split"],
                                                manifest.loc[manifest.in_balanced_subset, "genus"], margins=True)
    _write_tables({**{f"size_{k}": v for k, v in sizes.items()}, **comp}, report / "tables", "selection_")
    for k, v in sizes.items():
        log.info("download size (%s):\n%s", k, v.to_string())

    masks = mask_table(v2, v3)
    masks.to_csv(report / "tables" / "segmentation_masks.csv", index=False)
    log.info("masks %d, matched to a v3 image %d", len(masks), int(masks["relpath_image"].notna().sum()))
    if args.inspect_masks:
        chosen = choose_masks(masks, meta, args.inspect_masks, seed)
        info = inspect_masks(chosen, cache, report / "mask_overlay.png")
        info.to_csv(report / "tables" / "mask_inspection.csv", index=False)
        log.info("\n%s", info.to_string())


if __name__ == "__main__":
    main()
