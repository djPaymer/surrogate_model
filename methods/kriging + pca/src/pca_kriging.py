"""Train and run an ordinary kriging surrogate for Case 01."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
from time import perf_counter, perf_counter_ns
from zoneinfo import ZoneInfo

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
METHODS_DIR = PROJECT.parent
ROOT = METHODS_DIR.parent
OUTPUT = PROJECT / "output"
MLP_RUN = "2026-12-09_17-12-16_383852"
MLP_DIR = METHODS_DIR / "mlp + pca" / "output" / MLP_RUN
MIN_LENGTH, MAX_LENGTH = 0.1, 100.0

sys.path.insert(0, str(ROOT))
from utils.prepare_data import CACHE_DIR
from utils.responses import (
    CHANNELS, N_COMPONENTS, assemble_sparams, decode_responses, encode_responses, pca_weighting_info,
    save_response_plot, score_responses,
)
from utils.s2p import EXPECTED_F_HZ, PARAMETER_NAMES, read_sample


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def matern52(left, right, right_norm):
    """Correlation for inputs already divided by the ARD length scales."""
    distance = left @ right.T
    distance *= -2.0
    distance += np.einsum("ij,ij->i", left, left)[:, None]
    distance += right_norm
    np.maximum(distance, 0.0, out=distance)
    distance *= 5.0
    np.sqrt(distance, out=distance)
    return (1.0 + distance + distance**2 / 3.0) * np.exp(-distance)


def fit_ordinary_kriging(scaled_x, targets, lengths, nugget):
    sites = scaled_x / lengths
    norm = np.einsum("ij,ij->i", sites, sites)
    count = len(sites)
    correlation = np.empty((count, count), dtype=np.float64, order="F")
    for start in range(0, count, 256):
        block = slice(start, start + 256)
        correlation[block] = matern52(sites[block], sites, norm)
    np.fill_diagonal(correlation, 1.0 + nugget)
    factor = torch.linalg.cholesky(torch.from_numpy(correlation))
    del correlation

    # Solve K^{-1}[1, Z] together. The GLS intercept is separate for each column of Z.
    rhs = np.empty((count, 1 + targets.shape[1]), dtype=np.float64, order="F")
    rhs[:, 0] = 1.0
    rhs[:, 1:] = targets
    solved = torch.cholesky_solve(torch.from_numpy(rhs), factor).numpy()
    inv_ones, inv_targets = solved[:, :1], solved[:, 1:]
    mean = inv_targets.sum(axis=0) / inv_ones.sum()
    weights = inv_targets - inv_ones * mean
    return mean, np.ascontiguousarray(weights)


@dataclass
class KrigingModel:
    x_mean: np.ndarray
    x_std: np.ndarray
    pca_mean: np.ndarray
    components: np.ndarray
    frequency_hz: np.ndarray
    train_x: np.ndarray
    lengths: np.ndarray
    nugget: float
    mean: np.ndarray
    weights: np.ndarray
    pca_scale: np.ndarray | None = None

    def __post_init__(self):
        self.sites = self.train_x / self.lengths
        self.site_norm = np.einsum("ij,ij->i", self.sites, self.sites)

    def save(self, path):
        weighting = {} if self.pca_scale is None else {"pca_scale": self.pca_scale}
        np.savez_compressed(
            path, parameter_names=PARAMETER_NAMES, x_mean=self.x_mean, x_std=self.x_std,
            pca_mean=self.pca_mean, components=self.components, frequency_hz=self.frequency_hz,
            train_x=self.train_x, lengths=self.lengths, nugget=self.nugget,
            mean=self.mean, weights=self.weights, **weighting,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            names = archive["parameter_names"].tolist()
            if names != PARAMETER_NAMES:
                raise ValueError("Model uses a different parameter order")
            parameters = {name: archive[name] for name in cls.__dataclass_fields__ if name != "pca_scale"}
            return cls(**parameters, pca_scale=archive.get("pca_scale"))

    def predict(self, geometry):
        geometry = np.asarray(geometry)
        single = geometry.ndim == 1
        geometry = np.atleast_2d(geometry)
        if (
            geometry.ndim != 2 or geometry.shape[1] != len(PARAMETER_NAMES)
            or not len(geometry) or geometry.dtype.kind not in "fiu"
            or not np.isfinite(geometry).all()
        ):
            raise ValueError("Expected one or more rows of 17 finite geometry values in mm")
        scaled = (geometry - self.x_mean) / self.x_std
        with np.errstate(over="raise", invalid="raise"):
            correlation = matern52(scaled / self.lengths, self.sites, self.site_norm)
        coefficients = self.mean + correlation @ self.weights
        response = decode_responses(
            coefficients.astype(self.components.dtype), self.pca_mean, self.components, self.pca_scale,
        )
        if not np.isfinite(response).all():
            raise FloatingPointError("Model returned non-finite S-parameters")
        s = assemble_sparams(response[..., 0], response[..., 1], response[..., 2])
        return (s[0], coefficients[0]) if single else (s, coefficients)


def tune_lengths(fit_x, fit_z, val_x, val_z, nugget):
    cache = {}
    history = []

    def evaluate(lengths, stage):
        key = tuple(lengths)
        if key in cache:
            return cache[key]
        start = perf_counter()
        mean, weights = fit_ordinary_kriging(fit_x, fit_z, lengths, nugget)
        sites = fit_x / lengths
        norm = np.einsum("ij,ij->i", sites, sites)
        prediction = mean + matern52(val_x / lengths, sites, norm) @ weights
        loss = float(np.mean(np.sum((prediction - val_z)**2, axis=1)))
        cache[key] = loss
        history.append({
            "evaluation": len(history) + 1, "stage": stage, "length_scales": lengths.tolist(),
            "validation_squared_error": loss, "seconds": perf_counter() - start,
        })
        print(f"  {len(history):3d}  {stage:30s}  validation SSE/sample {loss:.6f}", flush=True)
        return loss

    # Each candidate uses only the tuning fit/validation subsets. Squared error in
    # the orthonormal PCA coordinates equals projected response squared error.
    dimensions = fit_x.shape[1]
    print("Selecting ARD length scales on the training split", flush=True)
    lengths = min(
        (np.full(dimensions, value) for value in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)),
        key=lambda candidate: evaluate(candidate, "isotropic initialization"),
    )
    for sweep, factor in enumerate((2.0, 1.6, 1.35, 1.2), start=1):
        for axis, name in enumerate(PARAMETER_NAMES):
            smaller, larger = lengths.copy(), lengths.copy()
            smaller[axis] = max(MIN_LENGTH, lengths[axis] / factor)
            larger[axis] = min(MAX_LENGTH, lengths[axis] * factor)
            lengths = min((lengths, smaller, larger), key=lambda c: evaluate(c, f"sweep {sweep} {name}"))
        candidates = (lengths, np.maximum(lengths / factor, MIN_LENGTH), np.minimum(lengths * factor, MAX_LENGTH))
        lengths = min(candidates, key=lambda c: evaluate(c, f"sweep {sweep} global"))
    return lengths, history


def load_training_inputs(cache, reference_run):
    run_id = reference_run.name
    with np.load(reference_run / f"splits_{run_id}.npz", allow_pickle=False) as split:
        train_idx, test_idx = split["train"], split["test"]
    if (
        train_idx.shape != (5400,) or test_idx.shape != (600,)
        or any(idx.dtype.kind not in "iu" for idx in (train_idx, test_idx))
        or not np.array_equal(np.sort(np.concatenate((train_idx, test_idx))), np.arange(6000))
    ):
        raise ValueError("The 5400/600 split must be disjoint and cover all 6000 indices")

    x = np.load(cache / "X.npy")
    y = np.load(cache / "Y.npy", mmap_mode="r")
    frequency = np.load(cache / "frequency_hz.npy")
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(reference_run / f"model_{run_id}.pt", map_location="cpu", weights_only=True)
    if (
        x.shape != (6000, len(PARAMETER_NAMES)) or not np.isfinite(x).all()
        or y.shape != (6000, len(EXPECTED_F_HZ), len(CHANNELS)) or not np.iscomplexobj(y)
        or metadata["parameter_names"] != PARAMETER_NAMES
        or checkpoint["parameter_names"] != PARAMETER_NAMES
        or not np.array_equal(test_idx, checkpoint["test_indices"].numpy())
        or frequency.shape != EXPECTED_F_HZ.shape
        or not np.allclose(frequency, EXPECTED_F_HZ, rtol=0, atol=1)
        or not np.array_equal(frequency, checkpoint["frequency_hz"].numpy())
    ):
        raise ValueError("Cache or split differs from the reference checkpoint")
    preprocessing = {key: checkpoint[key].numpy() for key in ("x_mean", "x_std", "pca_mean", "components")}
    if (
        preprocessing["components"].shape != (N_COMPONENTS, 2 * len(EXPECTED_F_HZ) * len(CHANNELS))
        or preprocessing["pca_mean"].shape != preprocessing["components"].shape[1:]
        or any(preprocessing[k].shape != (len(PARAMETER_NAMES),) for k in ("x_mean", "x_std"))
        or not all(np.isfinite(array).all() for array in preprocessing.values())
        or np.any(preprocessing["x_std"] <= 0)
    ):
        raise ValueError("Invalid geometry scaling or PCA in the reference checkpoint")
    if "pca_scale" in checkpoint:
        scale = checkpoint["pca_scale"].numpy()
        if scale.shape != preprocessing["pca_mean"].shape or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Invalid PCA weighting in the reference checkpoint")
        preprocessing["pca_scale"] = scale
    baseline = json.loads((reference_run / f"metrics_{run_id}.json").read_text(encoding="utf-8"))
    if not np.array_equal(baseline["plotted_samples"], test_idx[:10]):
        raise ValueError("Plot indices differ from the reference run")
    print("Verified disjoint 5400/600 split, cache and PCA checkpoint", flush=True)
    return x, y, frequency, train_idx, test_idx, preprocessing, baseline


def project_targets(y, indices, preprocessing):
    targets = np.empty((len(indices), N_COMPONENTS), dtype=np.float64)
    for start in range(0, len(indices), 256):
        block = slice(start, start + 256)
        targets[block] = encode_responses(
            y[indices[block]], preprocessing["pca_mean"], preprocessing["components"],
            preprocessing.get("pca_scale"),
        )
    if not np.isfinite(targets).all():
        raise ValueError("Non-finite training PCA coefficients")
    return targets


def selected_channels(s):
    return np.stack((s[..., 0, 0], s[..., 1, 0], s[..., 1, 1]), axis=-1)


def measure_latency(model, geometry):
    for _ in range(10):
        model.predict(geometry)
    elapsed_ms = []
    for _ in range(100):
        start = perf_counter_ns()
        model.predict(geometry)
        elapsed_ms.append((perf_counter_ns() - start) / 1_000_000)
    return {
        "device": "cpu", "warmups": 10, "repeats": 100,
        "median_ms": float(np.median(elapsed_ms)), "p95_ms": float(np.percentile(elapsed_ms, 95)),
        "samples_ms": elapsed_ms,
    }


def train(args):
    if not args.reference_run.is_dir():
        raise FileNotFoundError(
            f"Missing MLP run: {args.reference_run}. Restore the reference run or pass --reference-run."
        )
    started = datetime.now(ZoneInfo("Asia/Krasnoyarsk"))
    run = args.output_dir / started.strftime("%Y-%m-%d_%H-%M-%S_%f")
    run.mkdir(parents=True)
    print(f"Run directory: {run}", flush=True)
    x, y, frequency, train_idx, test_idx, preprocessing, baseline = load_training_inputs(args.cache, args.reference_run)
    weighting = pca_weighting_info(preprocessing.get("pca_scale"))
    print(f"PCA weighting: {weighting}", flush=True)
    fit_count, val_count = args.tuning_train, args.tuning_validation
    if fit_count + val_count > len(train_idx):
        raise ValueError("The tuning subsets must both fit inside the 5400 training indices")
    tuning_order = np.random.default_rng(args.seed).permutation(len(train_idx))
    fit_pos, val_pos = tuning_order[:fit_count], tuning_order[fit_count:fit_count + val_count]
    np.savez(
        run / "splits.npz", train=train_idx, test=test_idx,
        tuning_train=train_idx[fit_pos], tuning_validation=train_idx[val_pos],
    )
    print(f"Tuning split: {fit_count} fit, {val_count} validation, seed {args.seed}", flush=True)

    start = perf_counter()
    train_x = (x[train_idx] - preprocessing["x_mean"]) / preprocessing["x_std"]
    targets = project_targets(y, train_idx, preprocessing)
    projection_seconds = perf_counter() - start
    tuning_start = perf_counter()
    lengths, history = tune_lengths(
        train_x[fit_pos], targets[fit_pos], train_x[val_pos], targets[val_pos], args.nugget,
    )
    tuning_seconds = perf_counter() - tuning_start
    hyperparameters = {
        "kernel": "Matérn 5/2 ARD", "nugget": args.nugget,
        "length_scales": dict(zip(PARAMETER_NAMES, lengths.tolist())),
    }
    print(json.dumps(hyperparameters, ensure_ascii=False, indent=2), flush=True)
    write_json(run / "hyperparameters.json", hyperparameters)
    write_json(run / "tuning_history.json", history)

    print(f"Fitting ordinary kriging on all {len(train_idx)} training variants", flush=True)
    fit_start = perf_counter()
    mean, weights = fit_ordinary_kriging(train_x, targets, lengths, args.nugget)
    model = KrigingModel(
        **preprocessing, frequency_hz=frequency, train_x=train_x, lengths=lengths,
        nugget=args.nugget, mean=mean, weights=weights,
    )
    fit_seconds = perf_counter() - fit_start
    model.save(run / "model.npz")

    latency = measure_latency(model, x[test_idx[0]])
    actual = y[test_idx]
    prediction = np.concatenate([
        selected_channels(model.predict(x[test_idx[start:start + 64]])[0])
        for start in range(0, len(test_idx), 64)
    ])
    scores = score_responses(actual, prediction)
    timing = {
        "device": "cpu", "platform": platform.platform(), "torch_threads": torch.get_num_threads(),
        "geometry_and_pca_projection_seconds": projection_seconds,
        "hyperparameter_tuning_seconds": tuning_seconds, "final_fit_seconds": fit_seconds,
        "training_seconds": projection_seconds + tuning_seconds + fit_seconds,
        "single_variant_latency": {"test_index": int(test_idx[0]), **latency},
    }
    summary = {
        "started_at": started.isoformat(), "cache": str(args.cache.resolve()),
        "reference_run": args.reference_run.name, "split_sizes": {"train": len(train_idx), "test": len(test_idx)},
        "plotted_samples": baseline["plotted_samples"],
        "pca_weighting": weighting,
        "tuning": {
            "seed": args.seed, "train_size": fit_count, "validation_size": val_count,
            "evaluations": len(history), "objective": "mean squared Euclidean error in PCA coordinates",
            "best_validation_squared_error": min(row["validation_squared_error"] for row in history),
        },
        "kriging_and_pca": scores,
        "mlp_and_pca": baseline["mlp_and_pca"],
        "mlp_single_variant_latency": baseline["single_variant_latency"],
    }
    write_json(run / "timing.json", timing)
    write_json(run / "metrics.json", summary)
    print(json.dumps(scores, indent=2), flush=True)
    print(
        f"Training {timing['training_seconds']:.3f} s (final fit {fit_seconds:.3f} s)"
        f" | CPU prediction median {latency['median_ms']:.4f} ms, p95 {latency['p95_ms']:.4f} ms",
        flush=True,
    )
    for number, sample in enumerate(baseline["plotted_samples"], start=1):
        save_response_plot(
            frequency, actual[number - 1], prediction[number - 1], sample,
            run / f"sparams_{number:02d}_sample_{sample}.png",
        )
    print(f"Saved training results to {run}", flush=True)


def predict(args):
    model = KrigingModel.load(args.model)
    if args.s2p is not None:
        geometry, frequency, actual = read_sample(args.s2p)
        if not np.allclose(frequency, model.frequency_hz, rtol=0, atol=1):
            raise ValueError("Touchstone frequency grid differs from the training grid")
    else:
        geometry = np.asarray(args.geometry)
    s, coefficients = model.predict(geometry)
    payload = {
        "s": s, "frequency_hz": model.frequency_hz, "coefficients": coefficients,
        "x": geometry, "parameter_names": PARAMETER_NAMES,
    }
    if args.s2p is not None:
        scores = score_responses(selected_channels(actual)[None], selected_channels(s)[None])
        print(json.dumps(scores, indent=2))
        payload["actual_s"] = actual
        payload["actual_frequency_hz"] = frequency
        write_json(args.output.with_suffix(".json"), {"source": str(args.s2p), **scores})
    np.savez_compressed(args.output, **payload)
    print(f"Saved {args.output}, S-parameter shape {s.shape}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--cache", type=Path, default=CACHE_DIR)
    training.add_argument("--reference-run", type=Path, default=MLP_DIR, help="Directory of a completed PCA + MLP run")
    training.add_argument("--output-dir", type=Path, default=OUTPUT)
    training.add_argument("--seed", type=int, default=20261210)
    training.add_argument("--tuning-train", type=int, default=1200)
    training.add_argument("--tuning-validation", type=int, default=400)
    training.add_argument("--nugget", type=float, default=1e-6)
    inference = commands.add_parser("predict")
    inference.add_argument("--model", type=Path, required=True)
    inference.add_argument("--output", type=Path, default=Path("kriging_prediction.npz"))
    geometry = inference.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--geometry", type=float, nargs=len(PARAMETER_NAMES), help="mm in order: " + " ".join(PARAMETER_NAMES))
    geometry.add_argument("--s2p", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        if args.seed < 0 or min(args.tuning_train, args.tuning_validation) < 1:
            training.error("Expected a non-negative seed and positive tuning subset sizes")
        if not np.isfinite(args.nugget) or args.nugget < 0:
            training.error("Expected a finite non-negative nugget")
        train(args)
    else:
        if args.output.suffix != ".npz":
            inference.error("--output must end in .npz")
        predict(args)


if __name__ == "__main__":
    main()
