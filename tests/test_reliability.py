"""The verdict shown next to each suitability map."""
import math

import pytest

from mosquitovision.prediction.reliability import annotate, verdict


def rows(*passed):
    return [{"beats_both_baselines": p} for p in passed]


@pytest.mark.parametrize("validation, correlation, level", [
    (rows(True, True), 0.62, "supported"),
    (rows(True, True), 0.50, "supported"),          # the threshold itself counts as similar
    (rows(True, True), 0.49, "weak"),
    (rows(True, False), 0.80, "weak"),
    (rows(True, True), None, "weak"),               # never "supported" without the background check
    (rows(True, True), math.nan, "weak"),
    (rows(True, True), -0.01, "not_reliable"),      # a reversed map overrules good baseline results
    (rows(False, False), 0.90, "not_reliable"),
    ([], 0.90, "not_reliable"),
])
def test_levels(validation, correlation, level):
    assert verdict(validation, correlation)["level"] == level


def test_reasons_state_the_numbers_and_annotate_covers_every_genus():
    payload = {"genera": {"A": {"validation": rows(True, False), "background_sensitivity_rank_correlation": -0.665},
                          "B": {}}}
    out = annotate(payload)["genera"]
    assert "1 of 2" in out["A"]["reliability"]["reasons"][0]
    assert "-0.67" in out["A"]["reliability"]["reasons"][1] or "-0.66" in out["A"]["reliability"]["reasons"][1]
    assert out["B"]["reliability"]["level"] == "not_reliable"
