"""Observations made through the platform, sorted into what may count as evidence and what needs an expert.

* Expert-confirmed (latest decision approved or corrected): counts as a presence record of the confirmed genus.
* Unverified AI observation: does NOT enter the priority score. It only raises a separate "verification needed"
  flag, with the reasons it should be checked first (escalation).
* Rejected: ignored.

Escalation reasons use saved outputs of the Layer 1 models; nothing is re-run. The Classifier V2 review threshold
(0.737) is an OPERATIONAL review threshold: the 5 % quantile of its top score on Mosquito Alert validation crops.
It is not a calibrated probability of being correct.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Tuple

REVIEW_NOTE = ("Operational review threshold (5 % quantile of validation confidences), not a calibrated probability "
               "of correctness.")


def _year_month(created_at: str) -> Tuple[int, int]:
    when = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    return when.year, when.month


def escalation_reasons(item: Dict[str, Any]) -> List[str]:
    """Why an unverified AI observation should be checked by an expert (empty list: routine review)."""
    out = item.get("model_output") or {}
    reasons = []
    detection = out.get("detection")
    if detection is None:
        reasons.append("detector not run")
    elif not detection.get("boxes"):
        reasons.append("detector found no mosquito")
    v2 = out.get("classifier_v2") or {}
    if v2.get("status") == "ok":
        if v2.get("review_recommended"):
            reasons.append(f"Classifier V2 top score {v2.get('top_probability', 0):.2f} below the operational review "
                           f"threshold {v2.get('review_threshold', 0):.3f}")
        if v2.get("label") and v2.get("label") != item.get("predicted_label"):
            reasons.append(f"Classifier V2 ({v2['label']}) and Baseline V1 ({item.get('predicted_label')}) disagree")
        if v2.get("label") == "Anopheles":
            reasons.append("Anopheles suggestion: Classifier V2 recall for Anopheles was 38 % on 13 test crops")
    else:
        reasons.append("Classifier V2 not run")
    return reasons


def split_platform(items: Iterable[Dict[str, Any]]) -> Tuple[List[dict], List[dict]]:
    """(confirmed presence records, unverified located observations). Only located observations are returned."""
    confirmed, unverified = [], []
    for item in items:
        if item.get("latitude") is None or item.get("longitude") is None:
            continue
        year, month = _year_month(item["created_at"])
        base = {"lat": float(item["latitude"]), "lon": float(item["longitude"]), "year": year, "month": month,
                "prediction_id": item["prediction_id"]}
        decision = item.get("decision")
        if decision == "approved":
            confirmed.append({**base, "genus": item["predicted_label"]})
        elif decision == "corrected" and item.get("verified_label"):
            confirmed.append({**base, "genus": item["verified_label"]})
        elif decision is None:
            v2 = (item.get("model_output") or {}).get("classifier_v2") or {}
            unverified.append({**base, "ai_genus_v1": item.get("predicted_label"),
                               "ai_genus_v2": v2.get("label") if v2.get("status") == "ok" else None,
                               "escalation": escalation_reasons(item)})
    return confirmed, unverified
