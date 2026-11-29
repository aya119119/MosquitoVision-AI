"""One page of every measured result, read from the report files in the repository.

A section is "measured" only when its result file exists; otherwise it says what to run and where to unzip the
result. Nothing here computes or invents a number: values are copied from the files named in `source`.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter

router = APIRouter(prefix="/api/results", tags=["results"])


def root() -> Path:
    configured = os.environ.get("MV_RESULTS_ROOT")
    if configured:
        return Path(configured)
    from mosquitovision.utils.config import repo_path

    return repo_path(".")


def _json(rel: str) -> Optional[Any]:
    path = root() / rel
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _csv(rel: str) -> Optional[List[Dict[str, str]]]:
    path = root() / rel
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _pct(value: Any) -> str:
    return f"{100 * float(value):.1f}%"


def section(id_: str, title: str, source: str, build: Callable[[], Optional[Dict[str, Any]]],
            waiting: str) -> Dict[str, Any]:
    try:
        body = build()
    except (KeyError, ValueError, TypeError) as exc:                 # a file of an unexpected shape
        body, waiting = None, f"The result file exists but could not be read ({exc})."
    if body is None:
        return {"id": id_, "title": title, "status": "waiting", "source": source, "numbers": [], "caveats": [waiting]}
    return {"id": id_, "title": title, "status": "measured", "source": source, **body}


# ------------------------------------------------------------------------------------------------ sections
def dataset_audit() -> Optional[Dict[str, Any]]:
    s = _json("reports/dataset_audit/existing_3000/verified_summary.json")
    if s is None:
        return None
    per = s["independent_groups_per_class"]
    return {"numbers": [
        {"label": "Unique files in the 3,000-image dataset", "value": str(s["unique_images"])},
        {"label": "Verified copy pairs (same photo, flipped, zoomed or shifted)", "value": str(s["verified_copy_pairs"])},
        {"label": "Independent photos", "value": f"{sum(per.values())} (Aedes {per['Aedes']}, Anopheles "
                                                 f"{per['Anopheles']}, Culex {per['Culex']})"},
    ], "caveats": ["Copies are found by geometric matching; zoomed crops just below the threshold may remain, so the "
                   "independent count is an upper bound."]}


def baseline_v1() -> Optional[Dict[str, Any]]:
    if not (root() / "reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md").is_file():
        return None
    return {"numbers": [                                       # copied from sections 2b and 4 of the audit
        {"label": "Reported test accuracy (copies of test photos in training)", "value": "98.15%"},
        {"label": "Accuracy on 73 test photos with no copy in training", "value": "95.9% (Culex: 3 photos)"},
        {"label": "Accuracy when shown only the four image corners (background)", "value": "73.6% (chance 33.3%)"},
    ], "caveats": ["Same source and backgrounds as training: not evidence of performance on field photos."]}


def detector() -> Optional[Dict[str, Any]]:
    m = _json("reports/dataset_audit/mosquito_alert_2023/training/training_and_test_metrics.json")
    if m is None:
        return None
    t, e = m["held_out_test_metrics"], m["held_out_error_analysis"]
    numbers = [
        {"label": "Mosquitoes found in held-out test photos (IoU ≥ 0.5)",
         "value": f"{e['true_positives_iou50']} of {e['test_images']} ({e['true_positives_iou50'] / e['test_images']:.1%})"},
        {"label": "Precision / recall / mAP50", "value": f"{_pct(t['metrics/precision(B)'])} / "
                                                         f"{_pct(t['metrics/recall(B)'])} / {_pct(t['metrics/mAP50(B)'])}"},
    ]
    ext = _json("reports/visual_evaluation/detector_ma_v1_external/summary.json")
    if ext:
        at = ext["thresholds"]["0.25"]
        numbers.append({"label": "Other dataset (never trained on): photos with a box at confidence 0.25",
                        "value": at["mosquito_photos_with_a_box"]})
    return {"numbers": numbers, "caveats": [
        "Trained on a split later found to group photos incorrectly; a retrain on the corrected split is planned.",
        "No mosquito-free test photos were supplied, so false alarms on real scenes are not measured."]}


def classifier() -> Optional[Dict[str, Any]]:
    rows = _csv("reports/visual_evaluation/classifier_v2/summary.csv")
    if rows is None:
        return None
    readme = root() / "reports/visual_evaluation/classifier_v2/README.txt"
    quick = readme.is_file() and "Quick baseline" in readme.read_text(encoding="utf-8")
    names = {"ma": "Mosquito Alert", "mv": "3,000-image dataset"}
    numbers = [{"label": f"Trained on {names.get(r['trained_on'], r['trained_on'])}, tested on {r['tested_on']} "
                         f"({r['n']} photos)",
                "value": f"balanced accuracy {_pct(r['balanced_accuracy'])}, macro-F1 {float(r['macro_f1']):.3f}"}
               for r in rows if r.get("tested_on", "").endswith(("test", "external"))]
    caveats = ["Splits keep verified copies of a photo together."]
    if quick:
        caveats.insert(0, "Quick baseline: frozen ImageNet ConvNeXt-Tiny with a linear classifier, one run. Not "
                          "fine-tuned; no fusion model, seed repeats, calibration or Grad-CAM yet.")
    return {"numbers": numbers, "caveats": caveats}


def segmentation() -> Optional[Dict[str, Any]]:
    rows = _csv("reports/visual_evaluation/segmentation_v1/summary.csv")
    if rows is None:
        return None
    numbers = [{"label": f"{r['method']} ({r['masks']} masks, {r['photos']} photos)",
                "value": f"Dice {r['dice']}, boundary F {r['boundary_f']}"} for r in rows if r["masks"] == "all"]
    return {"numbers": numbers, "caveats": [
        "Agreement with mostly unchecked SAM 2 masks, not accuracy: most masks were accepted unchanged."]}


def suitability() -> Optional[Dict[str, Any]]:
    data = _json("reports/environmental_evaluation/suitability_v1/suitability.json")
    if data is None:
        return None
    from mosquitovision.prediction.reliability import annotate

    genera = annotate(data)["genera"]
    info = data["info"]
    numbers = [{"label": "GBIF records used / study cells",
                "value": f"{info['records_after_quality_filters']:,} / {info['study_cells']:,}"}]
    numbers += [{"label": f"{g} map", "value": v["reliability"]["label"]} for g, v in genera.items()]
    return {"numbers": numbers, "caveats": [
        "Relative suitability, not presence or risk.",
        "Few records south of 30°N: colours there are extrapolation."]}


def experts() -> Optional[Dict[str, Any]]:
    from . import store

    s = store.summary()
    return {"numbers": [{"label": "Expert verifications recorded", "value": str(s["expert_verifications"])}],
            "caveats": ["No expert accounts are created by the software; verification starts when real experts are "
                        "given tokens."]}


@router.get("")
def results() -> Dict[str, Any]:
    return {"sections": [
        section("dataset", "Dataset audit", "reports/dataset_audit/existing_3000/verified_summary.json",
                dataset_audit, "Run python -m mosquitovision.datasets.existing_3000."),
        section("v1", "Baseline V1 classifier (frozen)", "reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md",
                baseline_v1, "Run notebooks/00_v1_baseline_audit.ipynb."),
        section("detector", "Mosquito detector (YOLOv8n)",
                "reports/dataset_audit/mosquito_alert_2023/training/training_and_test_metrics.json", detector,
                "Run notebooks/01_dataset_audit_mosquito_alert.ipynb."),
        section("classifier", "Genus classifier (ConvNeXt-Tiny)", "reports/visual_evaluation/classifier_v2/summary.csv",
                classifier, "Waiting for notebook 02: unzip classifier_results.zip into "
                            "reports/visual_evaluation/classifier_v2/."),
        section("segmentation", "Segmentation (U-Net)", "reports/visual_evaluation/segmentation_v1/summary.csv",
                segmentation, "Waiting for notebook 05: unzip segmentation_results.zip into "
                              "reports/visual_evaluation/segmentation_v1/."),
        section("suitability", "Environmental suitability",
                "reports/environmental_evaluation/suitability_v1/suitability.json", suitability,
                "Waiting for notebook 03."),
        section("experts", "Expert verification", "local database", experts, ""),
    ]}
