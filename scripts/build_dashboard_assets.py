"""Build the static files the dashboard needs (run once from the repository root; the outputs are committed):

    python scripts/build_dashboard_assets.py

frontend/public/geo/land_dots.json   evenly spread points on land, for the 3D globe (Natural Earth 1:50m land)
frontend/public/geo/countries.json   simplified outlines of the seven study countries (Natural Earth 1:50m)
frontend/public/demo/*.jpg           three real Mosquito Alert 2023 photos from the detector's HELD-OUT TEST split,
                                     resized to at most 1600 px, with ATTRIBUTION.txt (CC BY-NC-SA 4.0)

Natural Earth is public domain. Photos are read from the Zenodo zip without downloading all of it.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import requests
from matplotlib.path import Path as Polygon
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "core"))
from mosquitovision.datasets.remote_zip import fetch_members  # noqa: E402

NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/"
STUDY = {"MAR": "MA", "DZA": "DZ", "TUN": "TN", "ESP": "ES", "PRT": "PT", "FRA": "FR", "ITA": "IT"}
ZIP_URL = "https://zenodo.org/api/records/15063886/files/mosquito_dataset_ai_v1.zip/content"
DEMOS = [  # (file in the Zenodo zip, dataset label, genus) - all three are in the detector's held-out test split
    ("train_00730.jpeg", "albopictus", "Aedes"),
    ("train_01823.jpeg", "culex", "Culex"),
    ("train_03617.jpeg", "anopheles", "Anopheles"),
]
GLOBE_POINTS = 26000          # points on the whole sphere; about 29 % fall on land


def geojson(name: str, cache: Path) -> dict:
    path = cache / name
    if not path.is_file():
        answer = requests.get(NE + name, timeout=120)
        answer.raise_for_status()
        path.write_bytes(answer.content)
    return json.loads(path.read_text(encoding="utf-8"))


def polygons(geometry: dict):
    return geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]


def land_dots(land: dict) -> list:
    """Fibonacci sphere: points evenly spaced over the globe, kept when they fall on land."""
    k = np.arange(GLOBE_POINTS) + 0.5
    lat = np.degrees(np.arcsin(1 - 2 * k / GLOBE_POINTS))
    lon = (np.degrees(np.pi * (1 + 5 ** 0.5) * k) % 360) - 180
    points = np.column_stack([lon, lat])
    inside = np.zeros(len(points), bool)
    for feature in land["features"]:
        for polygon in polygons(feature["geometry"]):
            ring = np.asarray(polygon[0], float)
            box = (points[:, 0] >= ring[:, 0].min()) & (points[:, 0] <= ring[:, 0].max()) & \
                  (points[:, 1] >= ring[:, 1].min()) & (points[:, 1] <= ring[:, 1].max())
            if box.any():
                inside[box] |= Polygon(ring).contains_points(points[box])
    return [v for p in points[inside] for v in (round(float(p[1]), 2), round(float(p[0]), 2))]   # lat, lon, ...


def simplify(ring: list, step: float = 0.06) -> list:
    out = [ring[0]]
    for x, y in ring[1:]:
        if math.hypot(x - out[-1][0], y - out[-1][1]) >= step:
            out.append([x, y])
    return [[round(x, 2), round(y, 2)] for x, y in out] if len(out) >= 4 else []


def countries(admin: dict) -> list:
    out = []
    for feature in admin["features"]:
        p = feature["properties"]
        if p.get("ADM0_A3") not in STUDY:
            continue
        rings = [r for polygon in polygons(feature["geometry"]) if (r := simplify(polygon[0]))]
        xs = [x for r in rings for x, _ in r]
        ys = [y for r in rings for _, y in r]
        if STUDY[p["ADM0_A3"]] == "FR":                     # leave out overseas France (outside the study area)
            rings = [r for r in rings if -10 < r[0][0] < 15 and 40 < r[0][1] < 52]
            xs = [x for r in rings for x, _ in r]
            ys = [y for r in rings for _, y in r]
        out.append({"code": STUDY[p["ADM0_A3"]], "name": p["NAME"], "label": [p["LABEL_X"], p["LABEL_Y"]],
                    "bbox": [min(xs), min(ys), max(xs), max(ys)], "rings": rings})
    return sorted(out, key=lambda c: c["name"])


def demos(folder: Path, cache: Path) -> list:
    fetched = fetch_members(ZIP_URL, [f"images/{name}" for name, _, _ in DEMOS], cache / "demo_raw", workers=3)
    failed = [k for k, v in fetched.items() if str(v).startswith("ERROR")]
    if failed:
        raise SystemExit(f"download failed: {failed}")
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for name, label, genus in DEMOS:
        image = ImageOps.exif_transpose(Image.open(cache / "demo_raw" / name)).convert("RGB")
        image.thumbnail((1600, 1600), Image.LANCZOS)
        target = folder / f"demo_{genus.lower()}.jpg"
        image.save(target, quality=88)
        items.append({"file": target.name, "source_file": name, "dataset_label": label, "genus": genus,
                      "width": image.width, "height": image.height})
    (folder / "demos.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    (folder / "ATTRIBUTION.txt").write_text(
        "Demonstration photos: AI Mosquito Alert Challenge Dataset 2023, Mosquito Alert Community "
        "(www.mosquitoalert.com), doi:10.5281/zenodo.15063886, licence CC BY-NC-SA 4.0.\n"
        "Changes: orientation corrected, resized to at most 1600 px. Non-commercial use only; share alike.\n"
        "Files: " + ", ".join(f"{i['file']} <- {i['source_file']} (label {i['dataset_label']})" for i in items)
        + "\nAll three are in the held-out TEST split of the project's detector; Baseline V1 was trained on another "
          "dataset (MosqVision-3K) and never saw them.\n", encoding="utf-8")
    return items


def main() -> None:
    cache = REPO / "data" / "raw" / "dashboard_assets"
    cache.mkdir(parents=True, exist_ok=True)
    geo = REPO / "frontend" / "public" / "geo"
    geo.mkdir(parents=True, exist_ok=True)
    dots = land_dots(geojson("ne_50m_land.geojson", cache))
    (geo / "land_dots.json").write_text(json.dumps(dots, separators=(",", ":")), encoding="utf-8")
    shapes = countries(geojson("ne_50m_admin_0_countries.geojson", cache))
    (geo / "countries.json").write_text(json.dumps(shapes, separators=(",", ":")), encoding="utf-8")
    print(len(dots) // 2, "land dots;", [c["name"] for c in shapes])
    print(demos(REPO / "frontend" / "public" / "demo", cache))


if __name__ == "__main__":
    main()
