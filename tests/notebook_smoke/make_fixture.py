"""Tiny synthetic stand-in for the AI Mosquito Alert Challenge Dataset 2023 + a fake MosqVision-3K folder.

The zip layout copies the VERIFIED real one (central directory of mosquito_dataset_ai_v1.zip read by HTTP Range):
    images/train_XXXXX.jpeg, labels/annotations.csv, license.txt, dataset_description.pdf   (no top-level folder)
annotations.csv columns (verified): img_fName,img_w,img_h,bbx_xtl,bbx_ytl,bbx_xbr,bbx_ybr,class_label

Known problems are planted so the smoke test can check the notebook finds them (written to expected.json).
Usage: python make_fixture.py <out_dir>
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

log = logging.getLogger("fixture")
N_IMAGES = 48
CLASS_PLAN = (["albopictus"] * 12 + ["culex"] * 12 + ["culiseta"] * 6 + ["japonicus-koreicus"] * 6
              + ["anopheles"] * 6 + ["aegypti"] * 6)
# Verified text of license.txt from Zenodo record 15063886 (md5 ac2c9ce33cda63a48ffad275c52ba7b3 for the real file, with BOM)
LICENSE_TEXT = ("﻿This dataset is distributed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 "
                "International License (CC BY-NC-SA 4.0). It was created through the efforts of the Mosquito Alert team, "
                "collaborators and thousands of citizen scientists. Please credit the Mosquito Alert Community if you use "
                "this dataset (e.g., 'Mosquito Alert dataset, downloaded from [link], CC BY-NC-SA 4.0').")
CROP_MARGIN = 0.10   # must equal the notebook's CROP_MARGIN so the planted square crop matches its square crop


def picture(seed: int, w: int, h: int, box: Tuple[int, int, int, int]) -> Image.Image:
    """Random coloured blobs on a gradient, plus a dark elongated 'mosquito' inside `box`."""
    rng = np.random.default_rng(seed)
    gx = np.linspace(0, 1, w)[None, :, None]
    gy = np.linspace(0, 1, h)[:, None, None]
    base = rng.integers(60, 200, 3)[None, None, :] + 50 * gx * rng.uniform(-1, 1, 3) + 50 * gy * rng.uniform(-1, 1, 3)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(10):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        rw, rh = int(rng.integers(w // 10, w // 3)), int(rng.integers(h // 10, h // 3))
        d.ellipse([x, y, x + rw, y + rh], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    x0, y0, x1, y1 = box
    d.ellipse([x0 + (x1 - x0) * 0.15, y0 + (y1 - y0) * 0.35, x1 - (x1 - x0) * 0.15, y1 - (y1 - y0) * 0.35], fill=(25, 20, 15))
    for _ in range(6):   # legs
        sx, sy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        d.line([sx, sy, sx + rng.uniform(-1, 1) * (x1 - x0) / 2, sy + rng.uniform(-1, 1) * (y1 - y0) / 2], fill=(10, 10, 10), width=2)
    return im


def jpeg_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def square_box(x0, y0, x1, y1, w, h, margin):
    """Same formula as the notebook's square_box (duplicated here on purpose: the fixture must not import the notebook)."""
    side = max(x1 - x0, y1 - y0) * (1 + margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx = min(max(cx - side / 2, 0), max(w - side, 0))
    sy = min(max(cy - side / 2, 0), max(h - side, 0))
    return int(round(sx)), int(round(sy)), int(round(sx + side)), int(round(sy + side))


def build(out: Path) -> Dict:
    """Write the fixture zip, a Zenodo-style record JSON and a fake MosqVision folder. Returns the planted facts."""
    rng = np.random.default_rng(7)
    rows: List[list] = []
    files: Dict[str, bytes] = {}
    images: Dict[int, Tuple[Image.Image, Tuple[int, int, int, int]]] = {}
    for i in range(N_IMAGES):
        w, h = int(rng.integers(320, 900)), int(rng.integers(320, 900))
        if i == 10:
            w, h = 800, 450                    # landscape; the box goes beyond x = 450, so a swapped CSV size looks wrong
        bw, bh = int(rng.integers(w // 4, w // 2)), int(rng.integers(h // 4, h // 2))
        x0, y0 = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
        if i == 10:
            x0, bw = 500, 200
        box = (x0, y0, x0 + bw, y0 + bh)
        im = picture(1000 + i, w, h, box)
        cls = CLASS_PLAN[i]
        if i == 1:                             # exact byte copy of image 0
            im, box, cls = images[0][0], images[0][1], CLASS_PLAN[0]
        if i == 3:                             # mirrored copy of image 2
            src, (a, b, c, d) = images[2]
            im, box, cls = src.transpose(Image.FLIP_LEFT_RIGHT), (src.width - c, b, src.width - a, d), CLASS_PLAN[2]
        if i == 5:                             # copy of image 4 rotated 90 degrees counter-clockwise (PIL convention)
            src, (a, b, c, d) = images[4]
            im, box, cls = src.rotate(90, expand=True), (b, src.width - c, d, src.width - a), CLASS_PLAN[4]
        images[i] = (im, box)
        w, h = im.size
        name = f"train_{i:05d}.jpeg"
        data = files["images/train_00000.jpeg"] if i == 1 else jpeg_bytes(im.convert("L") if i == 14 else im)
        if i == 15:
            data = data[:300]                  # truncated JPEG: must be reported as unreadable, not crash the notebook
        if i != 12:                            # image 12 is listed in the CSV but missing from the zip
            files[f"images/{name}"] = data
        csv_w, csv_h = (h, w) if i == 10 else (w, h)
        x0, y0, x1, y1 = box
        if i == 11:
            x1 = w + 40                        # box leaves the image -> clipped
        if i == 13:
            x1 = x0                            # zero-area box -> invalid
        rows.append([name, csv_w, csv_h, x0, y0, x1, y1, cls])
    files["images/train_99999.jpeg"] = jpeg_bytes(picture(5, 400, 300, (50, 50, 200, 200)))   # on disk, not in the CSV

    csv = "img_fName,img_w,img_h,bbx_xtl,bbx_ytl,bbx_xbr,bbx_ybr,class_label\n" + "".join(
        ",".join(str(v) for v in r) + "\n" for r in rows)
    fx = out / "fixture_zip"
    fx.mkdir(parents=True, exist_ok=True)
    zpath = fx / "mosquito_dataset_ai_v1.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:   # same member order/type as the real archive
        z.writestr("labels/", "")
        z.writestr("labels/annotations.csv", csv)
        z.writestr("dataset_description.pdf", b"%PDF-1.4 fixture placeholder\n")
        z.writestr("images/", "")
        for k, v in files.items():
            z.writestr(k, v)
        z.writestr("license.txt", LICENSE_TEXT.encode("utf-8"))
    md5 = hashlib.md5(zpath.read_bytes()).hexdigest()
    record = {"doi": "10.5281/zenodo.15063886 (FIXTURE)", "metadata": {"title": "FIXTURE - not the real dataset",
                                                                        "license": {"id": "cc-by-nc-4.0"}},
              "files": [{"key": "license.txt", "size": 396, "checksum": "md5:ac2c9ce33cda63a48ffad275c52ba7b3",
                         "links": {"self": "file:///not-used"}},
                        {"key": "mosquito_dataset_ai_v1.zip", "size": zpath.stat().st_size, "checksum": f"md5:{md5}",
                         "links": {"self": "file:///not-used-in-smoke-test"}}]}
    (out / "zenodo_record.json").write_text(json.dumps(record, indent=1))

    # Fake MosqVision-3K folder at the default Drive path (224x224 jpgs in AEDES/ANOPHELES/CULEX)
    mv = out / "drive" / "MyDrive" / "MosquitoVision" / "data" / "extracted" / "Mosquito_dataset"
    for gi, g in enumerate(["AEDES", "ANOPHELES", "CULEX"]):
        (mv / g).mkdir(parents=True, exist_ok=True)
        for k in range(3):
            picture(9000 + 10 * gi + k, 224, 224, (60, 60, 170, 170)).save(mv / g / f"indep_{k}.jpg", quality=92)

    def sq(i: int) -> Image.Image:
        im, (a, b, c, d) = images[i]
        return im.crop(square_box(a, b, c, d, im.width, im.height, CROP_MARGIN)).resize((224, 224), Image.LANCZOS)

    sq(20).save(mv / "CULEX" / "mv_square_20.jpg", quality=92)
    images[30][0].resize((224, 224), Image.LANCZOS).save(mv / "AEDES" / "mv_full_30.jpg", quality=92)
    shutil.copyfile(mv / "AEDES" / "mv_full_30.jpg", mv / "AEDES" / "mv_full_30_copy.jpg")
    im40, b40 = images[40]
    im40.crop(b40).resize((224, 224), Image.LANCZOS).save(mv / "ANOPHELES" / "mv_tight_40.jpg", quality=92)
    sq(21).transpose(Image.FLIP_LEFT_RIGHT).save(mv / "ANOPHELES" / "mv_mirror_square_21.jpg", quality=92)

    expected = {"rows": N_IMAGES, "missing": ["train_00012.jpeg"], "unreadable": ["train_00015.jpeg"],
                "md5_pair": ["train_00000.jpeg", "train_00001.jpeg"],
                "visual_pairs": [["train_00002.jpeg", "train_00003.jpeg"], ["train_00004.jpeg", "train_00005.jpeg"]],
                "swapped_size": ["train_00010.jpeg"], "clipped": ["train_00011.jpeg"], "invalid_box": ["train_00013.jpeg"],
                "not_in_csv": ["train_99999.jpeg"],
                "ma_overlapping_mosqvision": ["train_00020.jpeg", "train_00021.jpeg", "train_00030.jpeg", "train_00040.jpeg"],
                "mv_same_genus_matches": 3,   # 20 culex->CULEX, 30 jap-kor->AEDES, 40 anopheles->ANOPHELES; 21 culex->ANOPHELES disagrees
                "mv_files": 9 + 5, "mv_unique": 9 + 4, "zip_md5": md5,
                "classes": {c: CLASS_PLAN.count(c) for c in set(CLASS_PLAN)}}
    # copies inherit the class of their source, so recount from the rows actually written
    expected["classes"] = {c: sum(r[7] == c for r in rows) for c in sorted({r[7] for r in rows})}
    (out / "expected.json").write_text(json.dumps(expected, indent=1))
    log.info(f"fixture written to {out}: zip {zpath.stat().st_size} bytes, md5 {md5}")
    return expected


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build(Path(sys.argv[1]))
