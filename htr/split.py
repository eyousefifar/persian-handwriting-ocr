"""Deterministic writer-level split: the same writers land in the same split on every run and every machine."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

SPLITS = ("train", "val", "test")
VAL_SHARE = TEST_SHARE = 0.15  # train gets the rest (0.70)


def writer_splits(writers: Iterable[str], val_share: float = VAL_SHARE, test_share: float = TEST_SHARE) -> dict[str, str]:
    """{writer: split} with round(15%) of the writers in val and in test and the remaining ~70% in train.

    Writers are ranked by the SHA-256 of their id, so the result does not depend on Python's randomized
    `hash()`, on the order of `writers`, or on the language version."""
    order = sorted(writers, key=lambda w: hashlib.sha256(w.encode("utf-8")).hexdigest())
    n_val, n_test = round(val_share * len(order)), round(test_share * len(order))
    cut = len(order) - n_val - n_test
    return {w: "train" for w in order[:cut]} | {w: "val" for w in order[cut : cut + n_val]} | {w: "test" for w in order[cut + n_val :]}
