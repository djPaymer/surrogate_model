"""Train and run an ordinary kriging surrogate for Case 01."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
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
from utils.dataset import load_cache, load_split, validate_split_geometry
from utils.prepare_data import CACHE_DIR
from utils.responses import (
    CHANNELS, N_COMPONENTS, assemble_sparams, decode_responses, encode_responses, fit_preprocessing,
    plot_error_extremes, score_responses, pca_weighting_info,
)
from utils.s2p import EXPECTED_F_HZ, PARAMETER_NAMES, read_sample, validate_frequency_grid, validate_geometry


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
        geometry = validate_geometry(geometry)
        single = geometry.ndim == 1
        geometry = np.atleast_2d(geometry)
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


def load_reference(x, y, reference_run, frequency, seed):
    run_id = reference_run.name
    train_idx, validation_idx, test_idx = load_split(reference_run / f"splits_{run_id}.npz")
    validate_split_geometry(x, train_idx, validation_idx, test_idx)
    if len(train_idx) < N_COMPONENTS:
        raise ValueError(f"PCA needs at least {N_COMPONENTS} training variants")
    checkpoint = torch.load(reference_run / f"model_{run_id}.pt", map_location="cpu", weights_only=True)
    if (
        checkpoint["parameter_names"] != PARAMETER_NAMES
        or not np.array_equal(test_idx, checkpoint["test_indices"].numpy())
    ):
        raise ValueError("Split or parameter order differs from the reference checkpoint")
    validate_frequency_grid(checkpoint["frequency_hz"].numpy(), frequency)
    if "validation_indices" not in checkpoint:
        # Legacy PCA included the rows now reserved for validation.
        torch.manual_seed(seed)
        preprocessing, targets = fit_preprocessing(x, y, train_idx, weighted="pca_scale" in checkpoint)
        print("Recomputed legacy checkpoint preprocessing on the new training subset", flush=True)
        return train_idx, validation_idx, test_idx, preprocessing, targets, None
    if (
        not np.array_equal(train_idx, checkpoint["train_indices"].numpy())
        or not np.array_equal(validation_idx, checkpoint["validation_indices"].numpy())
    ):
        raise ValueError("Training or validation split differs from the reference checkpoint")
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
    return train_idx, validation_idx, test_idx, preprocessing, None, checkpoint.get("metrics")


def load_training_inputs(cache, reference_run):
    x, y, frequency = load_cache(cache)
    train, validation, test, prep, _, _ = load_reference(x, y, reference_run, frequency, 20261209)
    return x, y, frequency, train, test, prep, {"validation": validation, "plotted_samples": test[:10].tolist()}


def project_targets(y, indices, preprocessing):
    targets = np.empty((len(indices), N_COMPONENTS), dtype=np.float64)
    for start in range(0, len(indices), 256):
        block = slice(start, start + 256)
        targets[block] = encode_responses(
            y[indices[block]], preprocessing["pca_mean"], preprocessing["components"],
            preprocessing.get("pca_scale"),
        )
    if not np.isfinite(targets).all():
        raise ValueError("Non-finite PCA coefficients")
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
        "device": "cpu", "batch_size": 1, "includes_model_loading": False, "warmups": 10, "repeats": 100,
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    x, y, frequency = load_cache(args.cache)
    start = perf_counter()
    train_idx, validation_idx, test_idx, preprocessing, targets, baseline = load_reference(
        x, y, args.reference_run, frequency, args.seed,
    )
    fit_count, val_count = args.tuning_train, args.tuning_validation
    if fit_count > len(train_idx) or val_count > len(validation_idx):
        raise ValueError("Tuning subsets must fit inside the training and validation sets respectively")
    rng = np.random.default_rng(args.seed)
    fit_pos = rng.permutation(len(train_idx))[:fit_count]
    tuning_validation = rng.permutation(validation_idx)[:val_count]
    train_x = (x[train_idx] - preprocessing["x_mean"]) / preprocessing["x_std"]
    val_x = (x[tuning_validation] - preprocessing["x_mean"]) / preprocessing["x_std"]
    if targets is None:
        targets = project_targets(y, train_idx, preprocessing)
    val_targets = project_targets(y, tuning_validation, preprocessing)
    projection_seconds = perf_counter() - start
    print(f"Tuning split: {fit_count} fit, {val_count} validation, seed {args.seed}", flush=True)
    tuning_start = perf_counter()
    lengths, history = tune_lengths(
        train_x[fit_pos], targets[fit_pos], val_x, val_targets, args.nugget,
    )
    tuning_seconds = perf_counter() - tuning_start
    hyperparameters = {
        "kernel": "Matérn 5/2 ARD", "nugget": args.nugget,
        "length_scales": dict(zip(PARAMETER_NAMES, lengths.tolist())),
    }
    print(json.dumps(hyperparameters, ensure_ascii=False, indent=2), flush=True)

    print(f"Fitting ordinary kriging on all {len(train_idx)} training variants", flush=True)
    fit_start = perf_counter()
    mean, weights = fit_ordinary_kriging(train_x, targets, lengths, args.nugget)
    model = KrigingModel(
        **preprocessing, frequency_hz=frequency, train_x=train_x, lengths=lengths,
        nugget=args.nugget, mean=mean, weights=weights,
    )
    fit_seconds = perf_counter() - fit_start
    latency = measure_latency(model, x[validation_idx[0]])

    def predict_partition(indices):
        return np.concatenate([
            selected_channels(model.predict(x[indices[start:start + 64]])[0])
            for start in range(0, len(indices), 64)
        ])

    validation = score_responses(y[validation_idx], predict_partition(validation_idx))
    actual = y[test_idx]
    prediction = predict_partition(test_idx)
    scores = score_responses(actual, prediction)
    timing = {
        "device": "cpu", "platform": platform.platform(), "processor": platform.processor(),
        "torch_threads": torch.get_num_threads(),
        "preprocessing_seconds": projection_seconds,
        "hyperparameter_tuning_seconds": tuning_seconds, "final_fit_seconds": fit_seconds,
        "training_seconds": projection_seconds + tuning_seconds + fit_seconds,
        "single_variant_latency": {"validation_index": int(validation_idx[0]), **latency},
    }
    summary = {
        "started_at": started.isoformat(), "cache": str(args.cache.resolve()),
        "reference_run": args.reference_run.name,
        "pca_weighting": pca_weighting_info(preprocessing.get("pca_scale")),
        "split_sizes": {"train": len(train_idx), "validation": len(validation_idx), "test": len(test_idx)},
        "tuning": {
            "seed": args.seed, "train_size": fit_count, "validation_size": val_count,
            "evaluations": len(history), "objective": "mean squared Euclidean error in PCA coordinates",
            "best_validation_squared_error": min(row["validation_squared_error"] for row in history),
        },
        "validation": validation,
        "kriging_and_pca": scores,
    }
    if baseline is not None:
        summary["mlp_validation"] = baseline["validation"]
        if "mlp_and_pca" in baseline:
            summary["mlp_and_pca"] = baseline["mlp_and_pca"]
        summary["mlp_single_variant_latency"] = baseline["single_variant_latency"]
    with TemporaryDirectory(dir=args.output_dir, prefix=".saving-") as temporary_directory:
        stage = Path(temporary_directory)
        np.savez(
            stage / "splits.npz", train=train_idx, validation=validation_idx, test=test_idx,
            tuning_train=train_idx[fit_pos], tuning_validation=tuning_validation,
        )
        model.save(stage / "model.npz")
        summary["plotted_samples"] = plot_error_extremes(frequency, actual, prediction, test_idx, stage)
        write_json(stage / "hyperparameters.json", hyperparameters)
        write_json(stage / "tuning_history.json", history)
        write_json(stage / "timing.json", timing)
        write_json(stage / "metrics.json", summary)
        stage.replace(run)
    print(json.dumps(scores, indent=2), flush=True)
    print(
        f"Training {timing['training_seconds']:.3f} s (final fit {fit_seconds:.3f} s)"
        f" | CPU prediction median {latency['median_ms']:.4f} ms, p95 {latency['p95_ms']:.4f} ms",
        flush=True,
    )
    print(f"Saved training results to {run}", flush=True)


def predict(args):
    model = KrigingModel.load(args.model)
    if args.s2p is not None:
        geometry, frequency, actual = read_sample(args.s2p)
        validate_frequency_grid(frequency, model.frequency_hz)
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
    torch.set_num_threads(min(torch.get_num_threads(), 4))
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
