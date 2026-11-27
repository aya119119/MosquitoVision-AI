"""Leakage-safe data splitting.

Rule: every member of a group (same photo, same specimen, same source series...) goes to ONE partition.
Groups are assigned to train/val/test separately for each label, so class proportions stay similar.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Sequence

import numpy as np


def group_stratified_split(groups: Sequence, labels: Sequence[str], fractions=(0.7, 0.15, 0.15),
                           seed: int = 0, names=("train", "val", "test")) -> np.ndarray:
    """Return a partition name per item. Groups never straddle partitions.

    For each label, its groups are shuffled (fixed seed) and cut by cumulative item count so each partition
    receives roughly the requested fraction of that label's items. A group whose members carry different labels
    is assigned by its most frequent label.
    """
    if abs(sum(fractions) - 1.0) > 1e-9 or len(fractions) != len(names):
        raise ValueError("fractions must sum to 1 and match names")
    groups, labels = np.asarray(groups), np.asarray(labels)
    members: Dict = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    by_label: Dict[str, list] = defaultdict(list)
    for g, idx in members.items():
        vals, counts = np.unique(labels[idx], return_counts=True)
        by_label[vals[counts.argmax()]].append(g)

    rng = np.random.default_rng(seed)
    out = np.empty(len(groups), dtype=object)
    for lab in sorted(by_label):
        glist = sorted(by_label[lab], key=str)
        rng.shuffle(glist)
        total = sum(len(members[g]) for g in glist)
        bounds = np.cumsum(fractions) * total
        done = 0
        for g in glist:
            # the partition is chosen by where the middle of this group falls in the cumulative count
            mid = done + len(members[g]) / 2
            part = names[int(np.searchsorted(bounds, mid, side="right")) if mid < total else len(names) - 1]
            out[members[g]] = part
            done += len(members[g])
    return out


def assert_no_group_leakage(groups: Sequence, partitions: Sequence) -> None:
    """Raise AssertionError if any group appears in more than one partition."""
    seen: Dict = {}
    for g, p in zip(groups, partitions):
        if seen.setdefault(g, p) != p:
            raise AssertionError(f"group {g!r} appears in both {seen[g]!r} and {p!r}")
