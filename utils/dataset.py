"""Load the case cache and keep training, validation and test indices disjoint."""
from __future__ import annotations

import json

import numpy as np

from .s2p import EXPECTED_F_HZ, PARAMETER_NAMES, validate_frequency_grid, validate_geometry

SAMPLE_COUNT = 6000
VALIDATION_COUNT = TEST_COUNT = 600
SPLIT_SEED = 20261209


def load_split(path=None):
    if path is None:
        order = np.random.default_rng(SPLIT_SEED).permutation(SAMPLE_COUNT)
        train, test = order[:-TEST_COUNT], order[-TEST_COUNT:]
        validation = None
    else:
        with np.load(path, allow_pickle=False) as split:
            train, test = split["train"], split["test"]
            validation = split["validation"] if "validation" in split else None
    if validation is None:
        if train.shape != (SAMPLE_COUNT - TEST_COUNT,):
            raise ValueError("A legacy split must contain 5400 training indices")
        train, validation = train[:-VALIDATION_COUNT], train[-VALIDATION_COUNT:]
    parts = train, validation, test
    if (
        any(part.ndim != 1 or not part.size or part.dtype.kind not in "iu" for part in parts)
        or not np.array_equal(np.sort(np.concatenate(parts)), np.arange(SAMPLE_COUNT))
    ):
        raise ValueError("Train, validation and test must cover all 6000 indices exactly once")
    return tuple(part.astype(np.int64, copy=False) for part in parts)


def load_cache(cache):
    x = np.load(cache / "X.npy", mmap_mode="r")
    y = np.load(cache / "Y.npy", mmap_mode="r")
    frequency = validate_frequency_grid(np.load(cache / "frequency_hz.npy"))
    if (
        x.shape != (SAMPLE_COUNT, len(PARAMETER_NAMES))
        or y.shape != (SAMPLE_COUNT, len(EXPECTED_F_HZ), 3)
        or not np.iscomplexobj(y)
    ):
        raise ValueError("Invalid case cache: expected geometry and complex S11, S21, S22")
    metadata_path = cache / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["parameter_names"] != PARAMETER_NAMES:
            raise ValueError("Cache uses a different geometry parameter order")
    validate_geometry(x, check_bounds=True)
    return x, y, frequency


def validate_split_geometry(x, *parts):
    seen = set()
    for indices in parts:
        geometries = {tuple(row) for row in x[indices]}
        if not seen.isdisjoint(geometries):
            raise ValueError("Identical geometries must stay in the same split")
        seen.update(geometries)
