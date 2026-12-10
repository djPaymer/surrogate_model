"""Read geometry and two-port responses from the filter dataset."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

PARAMETER_NAMES = (
    "cavity_l1 cavity_l2 cavity_l3 cavity_l4 cavity_l5 cavity_l6 "
    "iris_h01 iris_h12 iris_h23 iris_h34 iris_h45 iris_h49 "
    "iris_h56 iris_h58 iris_h67 iris_h211 iris_h310"
).split()
EXPECTED_POINTS = 2001
EXPECTED_F_HZ = 12.627912e9 + np.arange(EXPECTED_POINTS) * 102_501.0


def read_s2p_geometry(path: str | Path) -> np.ndarray:
    """Read the 17 geometry values in model order from the Parameters comment."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    match = re.search(r"^!\s*Parameters\s*=\s*\{([^}]*)\}", text, re.M)
    if match is None:
        raise ValueError(f"Parameters not found: {path}")
    parameters = {}
    for item in match.group(1).split(";"):
        if not item.strip():
            continue
        name, value = (part.strip() for part in item.split("=", 1))
        if name in PARAMETER_NAMES:
            if name in parameters:
                raise ValueError(f"Duplicate parameter {name}: {path}")
            parameters[name] = float(value)
    missing = [name for name in PARAMETER_NAMES if name not in parameters]
    if missing:
        raise ValueError(f"Missing parameters {', '.join(missing)}: {path}")
    geometry = np.array([parameters[name] for name in PARAMETER_NAMES], dtype=np.float64)
    if not np.isfinite(geometry).all():
        raise ValueError(f"Non-finite geometry: {path}")
    return geometry


def read_s2p(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the dataset's GHz/S/RI files as frequencies in Hz and S matrices."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        values = np.loadtxt(stream, comments=("!", "#"), dtype=np.float64)
    if values.shape != (EXPECTED_POINTS, 9):
        raise ValueError(f"Expected ({EXPECTED_POINTS}, 9), got {values.shape}: {path}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite response data: {path}")
    frequency_hz = values[:, 0] * 1e9
    s11, s21, s12, s22 = (values[:, 1::2] + 1j * values[:, 2::2]).T
    s = np.empty((EXPECTED_POINTS, 2, 2), dtype=np.complex128)
    s[:, 0, 0], s[:, 1, 0], s[:, 0, 1], s[:, 1, 1] = s11, s21, s12, s22
    return frequency_hz, s


def read_sample(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return geometry, frequencies in Hz, and the original S matrices."""
    geometry = read_s2p_geometry(path)
    frequency_hz, s = read_s2p(path)
    return geometry, frequency_hz, s
