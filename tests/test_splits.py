import numpy as np
import pytest

from mosquitovision.datasets.splits import assert_no_group_leakage, group_stratified_split


def test_groups_never_straddle_and_fractions_are_respected():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(300), rng.integers(1, 6, 300))
    labels = np.array(["Aedes", "Anopheles", "Culex"])[groups % 3]
    parts = group_stratified_split(groups, labels, (0.7, 0.15, 0.15), seed=1)
    assert_no_group_leakage(groups, parts)
    for lab in np.unique(labels):
        share = np.mean(parts[labels == lab] == "train")
        assert 0.6 < share < 0.8


def test_split_is_deterministic():
    g, l = np.arange(50), np.array(["a", "b"] * 25)
    assert (group_stratified_split(g, l, seed=3) == group_stratified_split(g, l, seed=3)).all()


def test_leakage_is_detected():
    with pytest.raises(AssertionError):
        assert_no_group_leakage([1, 1], ["train", "test"])
