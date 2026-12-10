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
BASE_VALUES_MM = np.array([
    15.1984, 16.8424, 17.1034, 17.2674, 17.1291, 17.5979,
    8.82, 5.60, 5.20, 5.08, 4.93, 4.62, 4.80, 4.44, 6.58, 3.66, 3.97,
])
FREQUENCY_SCALES = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}


def validate_geometry(geometry, *, check_bounds=False):
    geometry = np.asarray(geometry)
    if (
        geometry.ndim not in (1, 2) or geometry.shape[-1] != len(PARAMETER_NAMES)
        or not geometry.size or geometry.dtype.kind not in "fiu"
        or not np.isfinite(geometry).all()
    ):
        raise ValueError("Expected one or more rows of 17 finite real geometry values in mm")
    if check_bounds and np.any(np.abs(geometry - BASE_VALUES_MM) > 0.05 + 1e-9):
        raise ValueError("Geometry is outside the case range of nominal dimensions ±0.05 mm")
    return geometry


def validate_frequency_grid(frequency, reference=EXPECTED_F_HZ):
    if (
        frequency.shape != EXPECTED_F_HZ.shape or frequency.dtype.kind not in "fiu"
        or not np.allclose(frequency, reference, rtol=0, atol=1)
    ):
        raise ValueError("Frequency grid must match the 2001 case frequencies in order (±1 Hz)")
    return frequency


def read_s2p_geometry(path: str | Path) -> np.ndarray:
    """Read the 17 geometry values in model order from the Parameters comment."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    match = re.search(r"^[ \t]*!\s*Parameters\s*=\s*\{([^}]*)\}", text, re.M)
    if match is None:
        raise ValueError(f"Parameters not found: {path}")
    parameters = {}
    for item in match.group(1).split(";"):
        if not item.strip():
            continue
        name, separator, value = (part.strip() for part in item.partition("="))
        if not separator:
            raise ValueError(f"Invalid parameter entry {item.strip()}: {path}")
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
    """Read two-port S/RI data with 50-ohm reference impedance."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        options = [line.partition("!")[0].strip().lower().split()
                   for line in stream if line.lstrip().startswith("#")]
        if (
            len(options) != 1 or len(options[0]) != 6
            or options[0][1] not in FREQUENCY_SCALES
            or options[0][2:5] != ["s", "ri", "r"]
            or float(options[0][5]) != 50
        ):
            raise ValueError(f"Expected Touchstone options '# <frequency unit> S RI R 50': {path}")
        stream.seek(0)
        values = np.loadtxt(stream, comments=("!", "#"), dtype=np.float64)
    if values.shape != (EXPECTED_POINTS, 9):
        raise ValueError(f"Expected ({EXPECTED_POINTS}, 9), got {values.shape}: {path}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite response data: {path}")
    with np.errstate(over="raise"):
        frequency_hz = values[:, 0] * FREQUENCY_SCALES[options[0][1]]
    s11, s21, s12, s22 = (values[:, 1::2] + 1j * values[:, 2::2]).T
    s = np.empty((EXPECTED_POINTS, 2, 2), dtype=np.complex128)
    s[:, 0, 0], s[:, 1, 0], s[:, 0, 1], s[:, 1, 1] = s11, s21, s12, s22
    return frequency_hz, s


def read_sample(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return geometry, frequencies in Hz, and the original S matrices."""
    geometry = read_s2p_geometry(path)
    frequency_hz, s = read_s2p(path)
    try:
        validate_geometry(geometry, check_bounds=True)
        validate_frequency_grid(frequency_hz)
    except ValueError as error:
        raise ValueError(f"{error}: {path}") from error
    return geometry, frequency_hz, s
