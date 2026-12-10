"""Build the deterministic binary cache from the 6000 original S2P files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .dataset import SAMPLE_COUNT
from .s2p import EXPECTED_F_HZ, EXPECTED_POINTS, PARAMETER_NAMES, read_sample

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CACHE_DIR = DATA_DIR / "cache"


def prepare(data_dir: Path, cache_dir: Path):
    start = perf_counter()
    paths = sorted(path for path in data_dir.rglob("*") if path.suffix.lower() == ".s2p" and path.is_file())
    if len(paths) != SAMPLE_COUNT:
        raise ValueError(f"Expected {SAMPLE_COUNT} S2P files, found {len(paths)}")
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_dir.parent, prefix=".cache-") as directory:
        stage = Path(directory)
        summary = build_cache(paths, data_dir, stage, start)
        if not cache_dir.exists():
            stage.replace(cache_dir)
        else:
            for name in ("X.npy", "Y.npy", "frequency_hz.npy", "files.json", "metadata.json"):
                (stage / name).replace(cache_dir / name)
    print(summary)


def build_cache(paths, data_dir, cache_dir, start):
    x = np.lib.format.open_memmap(
        cache_dir / "X.npy", mode="w+", dtype=np.float64, shape=(len(paths), len(PARAMETER_NAMES)),
    )
    y = np.lib.format.open_memmap(
        cache_dir / "Y.npy", mode="w+", dtype=np.complex64, shape=(len(paths), EXPECTED_POINTS, 3),
    )
    max_grid_error = max_reciprocity_error = 0.0
    rows = []
    for index, path in enumerate(paths):
        geometry, frequency, s = read_sample(path)
        max_grid_error = max(max_grid_error, float(np.max(np.abs(frequency - EXPECTED_F_HZ))))
        max_reciprocity_error = max(max_reciprocity_error, float(np.max(np.abs(s[:, 0, 1] - s[:, 1, 0]))))
        x[index] = geometry
        with np.errstate(over="raise"):
            y[index] = s[:, [0, 1, 1], [0, 0, 1]]
        rows.append({"index": index, "file": path.relative_to(data_dir).as_posix()})
        if (index + 1) % 1000 == 0:
            print(f"Prepared {index + 1}/{len(paths)} in {perf_counter() - start:.1f} s", flush=True)
    x.flush()
    y.flush()
    np.save(cache_dir / "frequency_hz.npy", EXPECTED_F_HZ)
    (cache_dir / "files.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {
        "samples": len(paths), "frequency_points": EXPECTED_POINTS, "parameter_names": PARAMETER_NAMES,
        "max_grid_error_hz": max_grid_error, "max_reciprocity_error": max_reciprocity_error,
        "preparation_seconds": perf_counter() - start,
        "x_min": x.min(axis=0).tolist(), "x_max": x.max(axis=0).tolist(),
    }
    summary = json.dumps(metadata, ensure_ascii=False, indent=2)
    (cache_dir / "metadata.json").write_text(summary, encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    args = parser.parse_args()
    prepare(args.data, args.cache)
