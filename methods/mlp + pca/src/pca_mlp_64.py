"""Train and run a 17 → 32 → 64 PCA + MLP filter surrogate."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import platform
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "output"
ROOT = PROJECT.parents[1]
sys.path.insert(0, str(ROOT))

from utils.dataset import SPLIT_SEED, TEST_COUNT, load_cache, load_split, validate_split_geometry
from utils.prepare_data import CACHE_DIR
from utils.responses import (
    N_COMPONENTS, assemble_sparams, decode_responses, encode_responses, fit_preprocessing,
    plot_error_extremes, response_scores, score_responses, pca_weighting_info,
)
from utils.s2p import PARAMETER_NAMES, read_s2p_geometry, validate_geometry


HIDDEN_WIDTH = 32
DEFAULT_MODEL = OUTPUT / "legacy" / "pca_mlp_64.pt"
SEED = SPLIT_SEED


class PcaMlp(nn.Sequential):
    def __init__(self, hidden_widths=(HIDDEN_WIDTH,)):
        layers = []
        inputs = len(PARAMETER_NAMES)
        for width in hidden_widths:
            layers.extend([nn.Linear(inputs, width), nn.ReLU()])
            inputs = width
        super().__init__(*layers, nn.Linear(inputs, N_COMPONENTS))


def read_geometry(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if next(csv.reader(stream), None) != PARAMETER_NAMES:
                raise ValueError("CSV header must contain the 17 case parameter names in the required order")
            return np.loadtxt(stream, delimiter=",", ndmin=2)
    raise ValueError("Input must be .csv or .npy")


def predict_responses(model, x, checkpoint):
    x = np.atleast_2d(validate_geometry(x))
    scaled = (x - checkpoint["x_mean"].numpy()) / checkpoint["x_std"].numpy()
    with torch.inference_mode():
        coefficients = model(torch.from_numpy(scaled.astype(np.float32))).numpy()
    scale = checkpoint.get("pca_scale")
    response = decode_responses(
        coefficients, checkpoint["pca_mean"].numpy(), checkpoint["components"].numpy(),
        None if scale is None else scale.numpy(),
    )
    if not np.isfinite(response).all():
        raise FloatingPointError("Model returned non-finite S-parameters")
    return response, coefficients


def predict_sparams(model, x, checkpoint):
    response, coefficients = predict_responses(model, x, checkpoint)
    s = assemble_sparams(response[..., 0], response[..., 1], response[..., 2])
    return s, coefficients


def model_scores(checkpoint, test_response, predicted_response):
    pca_mean = checkpoint["pca_mean"].numpy()
    components = checkpoint["components"].numpy()
    scale = checkpoint.get("pca_scale")
    scale = None if scale is None else scale.numpy()
    test_coefficients = encode_responses(test_response, pca_mean, components, scale)
    pca_response = decode_responses(test_coefficients, pca_mean, components, scale)
    scores = score_responses(test_response, predicted_response)
    return {
        "pca_only": response_scores(test_response, pca_response),
        "mlp_and_pca": scores["overall"],
        "mlp_by_channel": scores["by_channel"],
        "pca_weighting": pca_weighting_info(scale),
    }


def single_variant_latency(model, checkpoint, sample, repeats):
    for _ in range(10):
        predict_sparams(model, sample, checkpoint)
    elapsed_ms = []
    for _ in range(repeats):
        start = perf_counter_ns()
        predict_sparams(model, sample, checkpoint)
        elapsed_ms.append((perf_counter_ns() - start) / 1_000_000)
    return {
        "device": "cpu",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_threads": torch.get_num_threads(),
        "batch_size": 1,
        "warmups": 10,
        "includes_model_loading": False,
        "repeats": repeats,
        "median_ms": float(np.median(elapsed_ms)),
        "p95_ms": float(np.percentile(elapsed_ms, 95)),
    }


def save_training_plot(history, architecture, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 8), layout="constrained")
    FigureCanvasAgg(figure)
    loss, r2, mae = figure.subplots(3, 1, sharex=True)
    epochs = [row["epoch"] for row in history]
    train_mse = [row["train_mse"] for row in history]
    validation_mse = [row["validation_mse"] for row in history]
    figure.suptitle("PCA + MLP · " + " → ".join(map(str, architecture)), fontsize=16, fontweight="bold")
    loss.plot(epochs, train_mse, color="#2563a5", label="Обучение")
    loss.plot(epochs, validation_mse, color="#a34913", label="Валидация")
    loss.set_yscale("log")
    loss.set_ylabel("MSE коэффициентов")
    loss.legend()
    r2.plot(epochs, [row["r2"] for row in history], color="#a34913")
    r2.set_ylabel("R² на валидации")
    mae.plot(epochs, [row["magnitude_mae"] for row in history], color="#a34913")
    mae.set_ylabel("MAE по модулю\nна валидации")
    mae.set_xlabel("Эпоха")
    for axis in (loss, r2, mae):
        axis.grid(alpha=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)


def train(args, *, score_test=True):
    started = datetime.now(ZoneInfo("Asia/Krasnoyarsk"))
    stamp = started.strftime("%Y-%m-%d_%H-%M-%S_%f")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.output_dir / stamp
    print(f"Run directory: {run_dir.resolve()}", flush=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    x, y, frequency = load_cache(args.cache)
    train_idx, validation_idx, test_idx = load_split(args.splits)
    validate_split_geometry(x, train_idx, validation_idx, test_idx)
    if len(train_idx) < N_COMPONENTS:
        raise ValueError(f"PCA needs at least {N_COMPONENTS} training variants")
    start = perf_counter()
    preprocessing, targets = fit_preprocessing(x, y, train_idx, weighted=args.weighted_pca)
    pca_mean, components = preprocessing["pca_mean"], preprocessing["components"]
    x_scaled = torch.from_numpy(((x - preprocessing["x_mean"]) / preprocessing["x_std"]).astype(np.float32))
    train_targets = torch.from_numpy(targets)
    validation_response = y[validation_idx]
    validation_targets = torch.from_numpy(encode_responses(validation_response, pca_mean, components, preprocessing.get("pca_scale")))

    hidden = [args.width] * args.depth
    architecture = [len(PARAMETER_NAMES), *hidden, N_COMPONENTS]
    model = PcaMlp(hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    train_x = x_scaled[train_idx]
    validation_x = x_scaled[validation_idx]
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in torch.randperm(len(train_idx)).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(train_x[batch]), train_targets[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            train_loss = loss_fn(model(train_x), train_targets).item()
            validation_coefficients = model(validation_x)
            validation_loss = loss_fn(validation_coefficients, validation_targets).item()
        decoded_validation = decode_responses(validation_coefficients.numpy(), pca_mean, components, preprocessing.get("pca_scale"))
        validation_scores = response_scores(validation_response, decoded_validation)
        history.append({
            "epoch": epoch,
            "train_mse": train_loss,
            "validation_mse": validation_loss,
            **validation_scores,
        })
        r2 = validation_scores["r2"]
        r2_text = "N/A" if r2 is None else f"{r2:.6f}"
        print(
            f"Epoch {epoch}/{args.epochs} | train MSE {train_loss:.6f} | validation MSE {validation_loss:.6f}"
            f" | validation magnitude MAE {validation_scores['magnitude_mae']:.6f} | validation R² {r2_text}",
            flush=True,
        )

    checkpoint = {
        "state_dict": model.state_dict(),
        "train_indices": torch.from_numpy(train_idx),
        "validation_indices": torch.from_numpy(validation_idx),
        "test_indices": torch.from_numpy(test_idx),
        "parameter_names": PARAMETER_NAMES,
        **{key: torch.from_numpy(value) for key, value in preprocessing.items()},
        "frequency_hz": torch.from_numpy(frequency),
    }
    results = {
        "final_epoch": args.epochs,
        "training_seconds": perf_counter() - start,
        "validation": validation_scores,
        "single_variant_latency": single_variant_latency(model, checkpoint, x[validation_idx[:1]], 100),
    }
    if score_test:
        test_response = y[test_idx]
        predicted_response, _ = predict_responses(model, x[test_idx], checkpoint)
        results.update(model_scores(checkpoint, test_response, predicted_response))
        results["test_variants"] = len(test_idx)
    checkpoint["metrics"] = results
    checkpoint["history"] = history
    with TemporaryDirectory(dir=args.output_dir, prefix=".saving-") as temporary_directory:
        stage = Path(temporary_directory)
        with (stage / f"history_{stamp}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
        save_training_plot(history, architecture, stage / f"training_{stamp}.png")
        plotted = {}
        if score_test:
            plotted = plot_error_extremes(frequency, test_response, predicted_response, test_idx, stage, f"_{stamp}")
        split_path = stage / f"splits_{stamp}.npz"
        np.savez(split_path, train=train_idx, validation=validation_idx, test=test_idx)
        summary = {
            "architecture": architecture,
            "mlp_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "started_at": started.isoformat(), "epochs": args.epochs, "batch_size": args.batch_size,
            "seed": SEED, "learning_rate": optimizer.param_groups[0]["lr"],
            "cache": str(args.cache.resolve()), "splits": split_path.name,
            "split_sizes": {"train": len(train_idx), "validation": len(validation_idx), "test": len(test_idx)},
            "plotted_samples": plotted, **results,
        }
        (stage / f"metrics_{stamp}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        torch.save(checkpoint, stage / f"model_{stamp}.pt")
        stage.replace(run_dir)
    print(json.dumps(results, indent=2))
    print(f"Saved training results to {run_dir.resolve()}")
    return run_dir, summary


def grid(args):
    rows = []
    stamp = datetime.now(ZoneInfo("Asia/Krasnoyarsk")).strftime("%Y-%m-%d_%H-%M-%S_%f")
    for depth in (1, 2, 3):
        for width in (32, 64, 128):
            print(f"Training {depth} × {width}", flush=True)
            run_args = argparse.Namespace(**vars(args), depth=depth, width=width)
            directory, summary = train(run_args, score_test=False)
            rows.append({
                "depth": depth, "width": width, "parameters": summary["mlp_parameters"],
                **{f"validation_{key}": value for key, value in summary["validation"].items()},
                "run": directory.name,
            })
    rows.sort(key=lambda row: (
        row["validation_r2"] is None, -(row["validation_r2"] or 0), row["validation_magnitude_mae"],
    ))
    best = rows[0]
    print(f"Selected {best['depth']} × {best['width']} on validation. Training it for final test evaluation.", flush=True)
    directory, _ = train(argparse.Namespace(**vars(args), depth=best["depth"], width=best["width"]))
    best["final_test_run"] = directory.name
    path = args.output_dir / f"grid_{stamp}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved grid comparison to {path.resolve()}", flush=True)


def load_model(path):
    if path is None:
        path = max(OUTPUT.glob("[0-9]*/model_*.pt"), default=DEFAULT_MODEL)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["parameter_names"] != PARAMETER_NAMES:
        raise ValueError("Checkpoint uses a different geometry parameter order")
    state = checkpoint["state_dict"]
    layer_widths = [weight.shape[0] for name, weight in state.items() if name.endswith(".weight")]
    model = PcaMlp(hidden_widths=layer_widths[:-1])
    model.load_state_dict(state)
    model.eval()
    return model, checkpoint


def evaluate(args):
    model, checkpoint = load_model(args.model)
    x, y, frequency = load_cache(args.cache)
    if not np.allclose(frequency, checkpoint["frequency_hz"].numpy(), rtol=0, atol=1):
        raise ValueError("Cache frequency grid differs from the checkpoint")
    if args.splits is not None:
        with np.load(args.splits, allow_pickle=False) as splits:
            test_idx = splits["test"]
    elif "test_indices" in checkpoint:
        test_idx = checkpoint["test_indices"].numpy()
    else:
        test_idx = np.random.default_rng(SEED).permutation(len(x))[-TEST_COUNT:]
    if (
        test_idx.ndim != 1 or not test_idx.size or test_idx.dtype.kind not in "iu"
        or np.any(test_idx < 0) or np.any(test_idx >= len(x)) or np.unique(test_idx).size != test_idx.size
    ):
        raise ValueError("Expected unique, valid indices for the test set")
    for key in ("train_indices", "validation_indices"):
        if key in checkpoint and np.intersect1d(test_idx, checkpoint[key].numpy()).size:
            raise ValueError("Test indices overlap the checkpoint's training or validation set")
    prediction, _ = predict_responses(model, x[test_idx], checkpoint)
    results = {
        "test_variants": len(test_idx),
        **model_scores(checkpoint, y[test_idx], prediction),
        "single_variant_latency": single_variant_latency(model, checkpoint, x[test_idx[:1]], args.repeats),
    }
    print(json.dumps(results, indent=2))


def predict(args):
    if args.s2p:
        x = read_s2p_geometry(args.s2p)
    elif args.input:
        x = read_geometry(args.input)
    else:
        x = np.array(args.geometry)
    x = np.atleast_2d(validate_geometry(x)).astype(np.float64, copy=False)
    model, checkpoint = load_model(args.model)
    s, coefficients = predict_sparams(model, x, checkpoint)
    np.savez_compressed(
        args.output, s=s, frequency_hz=checkpoint["frequency_hz"].numpy(),
        coefficients=coefficients, x=x, parameter_names=PARAMETER_NAMES,
    )
    print(f"Saved {args.output}, S-parameter shape {s.shape}")


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    training = argparse.ArgumentParser(add_help=False)
    training.add_argument("--cache", type=Path, default=CACHE_DIR)
    training.add_argument(
        "--splits", type=Path,
        help="Override the deterministic train/validation/test split",
    )
    training.add_argument("--output-dir", type=Path, default=OUTPUT)
    training.add_argument("--epochs", type=positive_int, default=200)
    training.add_argument("--batch-size", type=positive_int, default=256)
    training.add_argument("--weighted-pca", action="store_true", help="Equalize the training variance of S11, S21 and S22")
    trainer = commands.add_parser("train", parents=[training], help="Train one architecture")
    trainer.add_argument("--depth", type=positive_int, default=1)
    trainer.add_argument("--width", type=positive_int, default=HIDDEN_WIDTH)
    trainer.set_defaults(run=train)
    sweep = commands.add_parser("grid", parents=[training], help="Compare 1–3 layers of width 32, 64 or 128")
    sweep.set_defaults(run=grid)

    evaluator = commands.add_parser("evaluate", help="Measure test metrics and CPU latency for one variant")
    evaluator.add_argument("--cache", type=Path, default=CACHE_DIR)
    evaluator.add_argument("--splits", type=Path, help="Override the checkpoint test indices")
    evaluator.add_argument("--model", type=Path, help="Defaults to the newest model in output")
    evaluator.add_argument("--repeats", type=positive_int, default=100)
    evaluator.set_defaults(run=evaluate)

    predictor = commands.add_parser("predict", help="Decode 64 predicted coefficients into complex S-parameters")
    predictor.add_argument("--model", type=Path, help="Defaults to the newest model in output")
    geometry = predictor.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--input", type=Path, help="Geometry from CSV or NPY")
    geometry.add_argument("--s2p", type=Path, help="Geometry from the Parameters comment of a case S2P file")
    geometry.add_argument("--geometry", type=float, nargs=len(PARAMETER_NAMES), metavar="MM",
                          help="17 values in order: " + ", ".join(PARAMETER_NAMES))
    predictor.add_argument("--output", type=Path, default=Path("predictions_pca_mlp_64.npz"))
    predictor.set_defaults(run=predict)

    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    args.run(args)


if __name__ == "__main__":
    main()
