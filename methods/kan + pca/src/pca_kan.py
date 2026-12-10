"""Piecewise-linear spline KAN for PCA coefficients of microwave filter responses."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
METHODS = PROJECT.parent
sys.path[:0] = [str(METHODS.parent), str(METHODS / "mlp + pca" / "src"),
                str(METHODS / "kriging + pca" / "src")]
from pca_kriging import load_training_inputs, project_targets, selected_channels
from pca_mlp_64 import predict_sparams, single_variant_latency
from utils.prepare_data import CACHE_DIR
from utils.responses import N_COMPONENTS, save_response_plot, score_responses, pca_weighting_info
from utils.s2p import PARAMETER_NAMES, read_sample

REFERENCE = METHODS / "mlp + pca/output/2026-12-10_11-36-51_782993"
SEED = 20261209


class SplineLayer(nn.Module):
    """Sum trainable univariate functions, one per input-output edge."""

    def __init__(self, inputs, outputs, knots=9):
        super().__init__()
        self.register_buffer("grid", torch.linspace(-2, 2, knots))
        self.linear = nn.Linear(inputs, outputs)
        self.spline = nn.Linear(inputs * knots, outputs, bias=False)
        nn.init.normal_(self.spline.weight, std=0.02)

    def forward(self, x):
        spacing = self.grid[1] - self.grid[0]
        basis = (1 - (x.unsqueeze(-1) - self.grid).abs() / spacing).clamp_min(0)
        return self.linear(x) + self.spline(basis.flatten(1))


def network(hidden=(64,)):
    widths = [len(PARAMETER_NAMES), *hidden, N_COMPONENTS]
    return nn.Sequential(*(SplineLayer(a, b) for a, b in zip(widths, widths[1:])))


def fit_network(features, targets, hidden, epochs):
    torch.manual_seed(SEED)
    model = network(hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    history = []
    for epoch in range(epochs):
        squared_loss = 0.0
        for batch in torch.randperm(len(features)).split(256):
            loss = nn.functional.mse_loss(model(features[batch]), targets[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            squared_loss += loss.item() * len(batch)
        history.append(squared_loss / len(features))
        if (epoch + 1) % 25 == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch + 1}: training MSE {history[-1]:.6f}", flush=True)
    return model.eval(), history


def train(args):
    x, y, freq, tr, te, prep, reference = load_training_inputs(args.cache, args.reference_run)
    run = PROJECT / "output" / datetime.now(ZoneInfo("Asia/Krasnoyarsk")).strftime("%Y-%m-%d_%H-%M-%S_%f")
    run.mkdir(parents=True)
    print(f"Run directory: {run}", flush=True)
    start = perf_counter()
    features = torch.from_numpy(((x[tr] - prep["x_mean"]) / prep["x_std"]).astype(np.float32))
    targets = torch.from_numpy(project_targets(y, tr, prep).astype(np.float32))
    checkpoint = {k: torch.from_numpy(v) for k, v in prep.items()}
    hidden = args.hidden or [64]
    if args.sweep:
        order = np.random.default_rng(SEED).permutation(len(tr))
        fit, validation = order[600:], order[:600]
        np.savez(run / "selection_split.npz", fit=tr[fit], validation=tr[validation])
        fit_x, fit_y = features[fit], targets[fit]
        candidates = []
        for widths in ([32], [64], [128], [32, 32], [64, 64], [128, 64], [64, 64, 32]):
            model, _ = fit_network(fit_x, fit_y, widths, args.epochs)
            prediction = selected_channels(predict_sparams(model, x[tr[validation]], checkpoint)[0])
            scores = score_responses(y[tr[validation]], prediction)["overall"]
            candidates.append(dict(hidden=widths, **scores))
            print(f"Validation {widths}: {scores}", flush=True)
        hidden = min(candidates, key=lambda row: row["magnitude_mae"])["hidden"]
        (run / "selection.json").write_text(json.dumps(candidates, indent=2))
        print(f"Selected hidden layers: {hidden}", flush=True)
        start = perf_counter()
    model, history = fit_network(features, targets, hidden, args.epochs)
    fit_seconds = perf_counter() - start
    model.eval()
    checkpoint.update(hidden=hidden, state_dict=model.state_dict(), parameter_names=PARAMETER_NAMES,
                      frequency_hz=torch.from_numpy(freq))
    torch.save(checkpoint, run / "model.pt")
    np.savez(run / "splits.npz", train=tr, test=te)
    pred = selected_channels(predict_sparams(model, x[te], checkpoint)[0])
    scores = score_responses(y[te], pred)
    metrics = dict(kan_and_pca=scores, reference_run=args.reference_run.name,
                   pca_weighting=pca_weighting_info(prep.get("pca_scale")), seed=SEED,
                   epochs=args.epochs, training_seconds=fit_seconds, train_mse=history,
                   architecture=[len(PARAMETER_NAMES), *hidden, N_COMPONENTS], knots_per_edge=9, spline_degree=1,
                   single_variant_latency=single_variant_latency(model, checkpoint, x[te[:1]], 100))
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for i, sample in enumerate(reference["plotted_samples"]):
        save_response_plot(freq, y[sample], pred[i], sample, run / f"sparams_{i+1:02d}_sample_{sample}.png")
    print(json.dumps(scores, indent=2))


def predict(args):
    cp = torch.load(args.model, map_location="cpu", weights_only=True)
    if cp["parameter_names"] != PARAMETER_NAMES:
        raise ValueError("Unexpected geometry parameter order")
    model = network(cp.get("hidden", [64]))
    model.load_state_dict(cp["state_dict"])
    model.eval()
    if args.s2p:
        x, freq, actual = read_sample(args.s2p)
        np.testing.assert_allclose(freq, cp["frequency_hz"].numpy(), rtol=0, atol=1)
    else:
        x = np.array(args.geometry)
    if not np.isfinite(x).all():
        raise ValueError("Geometry must be finite")
    s, z = predict_sparams(model, x[None], cp)
    np.savez_compressed(args.output, s=s[0], coefficients=z[0], x=x,
                        frequency_hz=cp["frequency_hz"].numpy(), parameter_names=PARAMETER_NAMES)
    if args.s2p:
        print(score_responses(selected_channels(actual)[None], selected_channels(s))["overall"])
    print(f"Saved {args.output}, shape {s[0].shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--cache", type=Path, default=CACHE_DIR)
    training.add_argument("--reference-run", type=Path, default=REFERENCE)
    training.add_argument("--epochs", type=int, default=200)
    architecture = training.add_mutually_exclusive_group()
    architecture.add_argument("--hidden", type=int, nargs="+", help="Widths of hidden KAN layers")
    architecture.add_argument("--sweep", action="store_true", help="Select hidden layers by validation magnitude MAE")
    prediction = commands.add_parser("predict")
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--output", type=Path, default=Path("kan_prediction.npz"))
    group = prediction.add_mutually_exclusive_group(required=True)
    group.add_argument("--s2p", type=Path)
    group.add_argument("--geometry", type=float, nargs=17)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command == "train":
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        if args.hidden and min(args.hidden) < 1:
            parser.error("Hidden widths must be positive")
        train(args)
    else:
        predict(args)
