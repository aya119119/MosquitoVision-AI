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

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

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


FIGURES = {   # id -> (file, caption); only these files can be served
    "dataset_gallery": ("reports/dataset_audit/existing_3000/verified_gallery.png",
                        "Examples of verified copies of one photo (flipped, zoomed, shifted) in the 3,000-image dataset"),
    "detector_errors": ("reports/dataset_audit/mosquito_alert_2023/training/held_out_error_gallery.png",
                        "Detector mistakes on held-out test photos"),
    "classifier_ma": ("reports/visual_evaluation/classifier_v2/confusion_ma.png",
                      "Classifier V2 trained on Mosquito Alert: confusion matrices (validation, test, other dataset)"),
    "classifier_mv": ("reports/visual_evaluation/classifier_v2/confusion_mv.png",
                      "Classifier trained on the 3,000-image dataset: confusion matrices"),
    "segmentation_examples": ("reports/visual_evaluation/segmentation_v1/examples_photo_savedmask_unet.jpg",
                              "Photo | saved mask | U-Net, from lowest to highest agreement"),
    "suitability_aedes": ("reports/environmental_evaluation/suitability_v1/figures/map_Aedes.png",
                          "Aedes relative suitability in January, April, July and October"),
}


def figures(*ids: str) -> List[Dict[str, str]]:
    return [{"id": i, "caption": FIGURES[i][1]} for i in ids if (root() / FIGURES[i][0]).is_file()]


@router.get("/figure/{figure_id}")
def figure(figure_id: str) -> FileResponse:
    if figure_id not in FIGURES or not (root() / FIGURES[figure_id][0]).is_file():
        raise HTTPException(status_code=404, detail="No such figure.")
    return FileResponse(root() / FIGURES[figure_id][0])


def _pct(value: Any) -> str:
    return f"{100 * float(value):.1f}%"


def section(id_: str, title: str, source: str, build: Callable[[], Optional[Dict[str, Any]]],
            waiting: str) -> Dict[str, Any]:
    try:
        body = build()
    except (KeyError, ValueError, TypeError) as exc:                 # a file of an unexpected shape
        body, waiting = None, f"The result file exists but could not be read ({exc})."
    if body is None:
        return {"id": id_, "title": title, "status": "waiting", "source": source, "numbers": [], "figures": [],
                "caveats": [waiting]}
    return {"id": id_, "title": title, "status": "measured", "source": source, "figures": [], **body}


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
    ], "figures": figures("dataset_gallery"), "caveats": ["Copies are found by geometric matching; zoomed crops just below the threshold may remain, so the "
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
    return {"numbers": numbers, "figures": figures("detector_errors"), "caveats": [
        "Trained on a split later found to group photos incorrectly; a retrain on the corrected split is planned.",
        "No mosquito-free test photos were supplied, so false alarms on real scenes are not measured."]}


def classifier() -> Optional[Dict[str, Any]]:
    rows = _csv("reports/visual_evaluation/classifier_v2/summary.csv")
    if rows is None:
        return None
    readme = root() / "reports/visual_evaluation/classifier_v2/README.txt"
    quick = readme.is_file() and "Quick baseline" in readme.read_text(encoding="utf-8")
    names = {"ma": "Mosquito Alert", "mv": "3,000-image dataset"}
    tests = {"ma_test": "Mosquito Alert test crops", "mv_test": "3,000-image test photos",
             "mv_all_external": "the 3,000-image dataset (never trained on)",
             "ma_all_external": "Mosquito Alert (never trained on)"}
    numbers = [{"label": f"Trained on {names.get(r['trained_on'], r['trained_on'])}, tested on "
                         f"{tests.get(r['tested_on'], r['tested_on'])} ({r['n']})",
                "value": f"balanced accuracy {_pct(r['balanced_accuracy'])}, macro-F1 {float(r['macro_f1']):.3f}"}
               for r in rows if r.get("tested_on", "").endswith(("test", "external"))]
    genus = _csv("reports/visual_evaluation/classifier_v2/per_genus.csv") or []
    for g in genus:
        if g["trained_on"] == "ma" and g["tested_on"] == "ma_test":
            numbers.append({"label": f"Recall for {g['genus']} on Mosquito Alert test crops ({g['n']} crops)",
                            "value": f"{_pct(g['recall'])} (95% interval {g['wilson95'].strip('[]').replace(', ', '–')})"})
    caveats = ["Scores inside one dataset drop sharply on the other dataset (accuracy about 46-49 %, chance 33 %): "
               "each model learnt much of its own dataset's photo style.",
               "Splits keep verified copies of a photo together. Used on the Analyse page as 'Classifier V2'."]
    if quick:
        caveats.insert(0, "Quick baseline: frozen ImageNet ConvNeXt-Tiny with a linear classifier, one run. Not "
                          "fine-tuned; no fusion model, seed repeats or calibration yet. Grad-CAM is computed for "
                          "every photo on the Analyse page.")
    return {"numbers": numbers, "figures": figures("classifier_ma", "classifier_mv"), "caveats": caveats}


def segmentation() -> Optional[Dict[str, Any]]:
    rows = _csv("reports/visual_evaluation/segmentation_v1/summary.csv")
    if rows is None:
        return None
    numbers = [{"label": f"{r['method']} ({r['masks']} masks, {r['photos']} photos)",
                "value": f"Dice {r['dice']}, boundary F {r['boundary_f']}"} for r in rows if r["masks"] == "all"]
    numbers += [{"label": f"{r['method']} on the {r['photos']} hand-edited masks", "value": f"Dice {r['dice']}"}
                for r in rows if r["masks"] == "hand-edited"]
    return {"numbers": numbers, "figures": figures("segmentation_examples"), "caveats": [
        "The SAM 2 row only shows how far the hand edits moved the masks; it is not a fair comparison with U-Net.",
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
    return {"numbers": numbers, "figures": figures("suitability_aedes"), "caveats": [
        "Relative suitability, not presence or risk.",
        "Few records south of 30°N: colours there are extrapolation."]}


def surveillance_priority() -> Optional[Dict[str, Any]]:
    r = _json("reports/surveillance_evaluation/priority_v1/evaluation.json")
    if r is None:
        return None
    numbers = []
    for genus, v in r["genera"].items():
        b = (v.get("universes") or {}).get("all_candidates", {})
        if v["status"] != "evaluated" or "metrics" not in b:
            numbers.append({"label": f"{genus}", "value": "not evaluated: " + v.get("reason", b.get("note", ""))})
            continue
        m, w = b["metrics"], v["label_window"]
        numbers.append({"label": f"{genus}: first reports in {w[0]}-{w[1]} among the top 10 % of cells "
                                 f"({b['positives']} of {b['cells']} cells were new)",
                        "value": f"{_pct(m['engine']['found_top10'])} (random 10 %); PR-AUC {m['engine']['ap']:.3f} vs "
                                 f"{m['random']['ap']:.3f}"})
        s = v["universes"].get("surveyed_before_and_during", {})
        if "metrics" in s:
            numbers.append({"label": f"{genus}, only cells surveyed before and during ({s['cells']})",
                            "value": f"PR-AUC {s['metrics']['engine']['ap']:.3f} vs random {s['metrics']['random']['ap']:.3f}"})
    caveats = ["Records follow observers: the test measures where the genus was REPORTED next, not where it appeared.",
               "Coverage gap alone ranked worse than random, and adding it lowered the score's performance in the "
               "development period (2018-2020), so by a rule fixed beforehand it is shown as a separate layer only.",
               "Suitability was tested with suitability_eval_2020 (trained on records up to 2020): adding it to the "
               "score changed PR-AUC by about -0.005 (95 % interval includes 0), so by the pre-stated rule it stays "
               "out of the score and is shown as context only.",
               "Regional (0.5 degree, about 50 km) priorities, not trap locations. No platform observation is "
               "expert-verified yet."]
    return {"numbers": numbers, "caveats": caveats}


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
        section("classifier", "Genus classifier V2 (ConvNeXt-Tiny)", "reports/visual_evaluation/classifier_v2/summary.csv",
                classifier, "Waiting for notebook 02: unzip classifier_results.zip into "
                            "reports/visual_evaluation/classifier_v2/."),
        section("segmentation", "Segmentation (U-Net)", "reports/visual_evaluation/segmentation_v1/summary.csv",
                segmentation, "Waiting for notebook 05: unzip segmentation_results.zip into "
                              "reports/visual_evaluation/segmentation_v1/."),
        section("suitability", "Environmental suitability",
                "reports/environmental_evaluation/suitability_v1/suitability.json", suitability,
                "Waiting for notebook 03."),
        section("surveillance", "Surveillance prioritisation (Phase 1)",
                "reports/surveillance_evaluation/priority_v1/evaluation.json", surveillance_priority,
                "Run python -m mosquitovision.surveillance.evaluate."),
        section("experts", "Expert verification", "local database", experts, ""),
    ]}
