"""How far can each genus's suitability map be trusted?

A map can look convincing even when the model behind it learnt little. This turns two checks the pipeline already
makes into one plain verdict that is shown next to the map:

1. Baselines: does the climate model rank held-out data better than "month only" AND "location only", both on
   held-out regions and on later years?
2. Background choice: do the maps trained with the two kinds of background rank places and months alike?

Levels
    supported     beats both baselines in every validation, and the rank correlation is at least SIMILAR_MAP_MIN
    weak          neither "supported" nor "not_reliable"
    not_reliable  beats both baselines in no validation, or the rank correlation is negative (the map turns round
                  when the background changes), or there is no validation at all

The rule was written after the first results were seen (2026-11-28). SIMILAR_MAP_MIN is a judgement call, not a
statistical test. "supported" means "passed these two checks", not "proven correct".

Only the standard library is used, so that the API can import this without loading the model libraries.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

SIMILAR_MAP_MIN = 0.5
LABELS = {"supported": "Passed both checks", "weak": "Weak evidence", "not_reliable": "Not reliable"}


def verdict(validation: Sequence[Mapping[str, Any]], background_correlation: Optional[float]) -> Dict[str, Any]:
    """{"level", "label", "reasons"} from the baseline comparison rows of one genus and its rank correlation."""
    tests = len(validation)
    passed = sum(bool(row.get("beats_both_baselines")) for row in validation)
    corr = background_correlation
    if corr is not None and corr != corr:                       # NaN
        corr = None

    reasons = [f"The weather model beat both simple baselines in {passed} of {tests} validations." if tests
               else "No validation against the baselines is available."]
    if corr is None:
        reasons.append("The effect of the background choice was not measured.")
    elif corr < 0:
        reasons.append(f"With a different background the map largely turns round (rank correlation {corr:.2f}).")
    elif corr < SIMILAR_MAP_MIN:
        reasons.append(f"With a different background the map changes a lot (rank correlation {corr:.2f}).")
    else:
        reasons.append(f"With a different background the map stays broadly similar (rank correlation {corr:.2f}).")

    if passed == 0 or (corr is not None and corr < 0):
        level = "not_reliable"
    elif passed == tests and corr is not None and corr >= SIMILAR_MAP_MIN:
        level = "supported"
    else:
        level = "weak"
    return {"level": level, "label": LABELS[level], "reasons": reasons}


def annotate(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Add `reliability` to every genus of a suitability.json payload (works on files from earlier runs too)."""
    for genus in payload.get("genera", {}).values():
        genus["reliability"] = verdict(genus.get("validation", []),
                                       genus.get("background_sensitivity_rank_correlation"))
    return payload
