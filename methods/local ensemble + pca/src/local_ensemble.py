"""Random-subspace ensemble of locally weighted linear smoothers for PCA scores."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
METHODS = PROJECT.parent
sys.path[:0] = [str(METHODS.parent), str(METHODS / "kriging + pca/src")]
from pca_kriging import load_training_inputs, measure_latency, project_targets, selected_channels
from utils.prepare_data import CACHE_DIR
from utils.responses import assemble_sparams, decode_responses, save_response_plot, score_responses
from utils.s2p import PARAMETER_NAMES, read_sample

REFERENCE = METHODS / "mlp + pca/output/2026-12-10_11-36-51_782993"
SEED = 20261209
MEMBERS = 24


class LocalEnsemble:
    def __init__(self, arrays):
        self.arrays = arrays
        self.members = []
        for rows, columns in zip(arrays["rows"], arrays["columns"]):
            sites = np.ascontiguousarray(arrays["scaled_x"][np.ix_(rows, columns)])
            self.members.append((columns, sites, (sites * sites).sum(axis=1), arrays["targets"][rows]))

    @classmethod
    def fit(cls, x, targets, prep, frequency):
        rng = np.random.default_rng(SEED)
        n, d = x.shape
        rows = np.stack([rng.choice(n, int(0.9 * n), replace=False) for _ in range(MEMBERS)])
        columns = np.stack([rng.choice(d, d - 2, replace=False) for _ in range(MEMBERS)])
        return cls(dict(**prep, scaled_x=(x - prep["x_mean"]) / prep["x_std"], targets=targets,
                        rows=rows, columns=columns, frequency_hz=frequency, parameter_names=PARAMETER_NAMES))

    def coefficients(self, x, k):
        scaled = (x - self.arrays["x_mean"]) / self.arrays["x_std"]
        result = np.zeros((len(x), self.arrays["targets"].shape[1]))
        for columns, sites, norms, targets in self.members:
            for start in range(0, len(x), 32):
                block = slice(start, start + 32)
                query = scaled[block][:, columns]
                dist = np.maximum((query * query).sum(axis=1)[:, None] + norms - 2 * query @ sites.T, 0)
                near = np.argpartition(dist, k - 1, axis=1)[:, :k]
                d2 = np.take_along_axis(dist, near, axis=1)
                weights = np.exp(-2 * d2 / np.maximum(d2.max(axis=1, keepdims=True), 1e-12))
                # Center the local design at the query. Its fitted intercept is the prediction.
                design = np.ones((*near.shape, 1 + len(columns)))
                design[:, :, 1:] = sites[near] - query[:, None, :]
                weighted_t = (design * weights[..., None]).transpose(0, 2, 1)
                gram = weighted_t @ design
                slopes = np.arange(1, design.shape[2])
                gram[:, slopes, slopes] += 0.001 * weights.sum(axis=1, keepdims=True)
                intercept = np.zeros((len(query), design.shape[2], 1))
                intercept[:, 0] = 1
                dual = np.linalg.solve(gram, intercept)
                smoother = dual.transpose(0, 2, 1) @ weighted_t
                result[block] += (smoother @ targets[near])[:, 0]
        return result / len(self.members)

    def predict(self, geometry, k=None):
        geometry = np.asarray(geometry, dtype=np.float64)
        single = geometry.ndim == 1
        x = np.atleast_2d(geometry)
        if x.ndim != 2 or x.shape[1] != len(PARAMETER_NAMES) or not np.isfinite(x).all():
            raise ValueError("Expected 17 finite geometry values per sample")
        a = self.arrays
        z = self.coefficients(x, int(a["neighbors"]) if k is None else k)
        response = decode_responses(z.astype(np.float32), a["pca_mean"], a["components"], a.get("pca_scale"))
        s = assemble_sparams(response[..., 0], response[..., 1], response[..., 2])
        return (s[0], z[0]) if single else (s, z)


def train(args):
    x, y, freq, tr, te, prep, reference = load_training_inputs(args.cache, args.reference_run)
    run = PROJECT / "output" / datetime.now(ZoneInfo("Asia/Krasnoyarsk")).strftime("%Y-%m-%d_%H-%M-%S_%f")
    run.mkdir(parents=True)
    print(f"Run directory: {run}", flush=True)
    start = perf_counter()
    z = project_targets(y, tr, prep)
    order = np.random.default_rng(SEED).permutation(len(tr))
    fit, val = order[600:], order[:600]
    tuning = LocalEnsemble.fit(x[tr[fit]], z[fit], prep, freq)
    candidates = []
    for k in (32, 64, 128):
        s, _ = tuning.predict(x[tr[val]], k)
        scores = score_responses(y[tr[val]], selected_channels(s))["overall"]
        candidates.append(dict(neighbors=k, **scores))
        print(f"Validation k={k}: {scores}", flush=True)
    best = min(candidates, key=lambda r: r["magnitude_mae"])["neighbors"]
    model = LocalEnsemble.fit(x[tr], z, prep, freq)
    model.arrays["neighbors"] = best
    train_seconds = perf_counter() - start
    np.savez_compressed(run / "model.npz", **model.arrays)
    np.savez(run / "splits.npz", train=tr, test=te, fit=tr[fit], validation=tr[val])
    pred = selected_channels(model.predict(x[te])[0])
    results = dict(reference_run=args.reference_run.name, seed=SEED, members=MEMBERS, neighbors=best,
                   candidates=candidates, test=score_responses(y[te], pred), training_seconds=train_seconds,
                   latency=measure_latency(model, x[te[0]]))
    (run / "metrics.json").write_text(json.dumps(results, indent=2))
    for i, sample in enumerate(reference["plotted_samples"]):
        save_response_plot(freq, y[sample], pred[i], sample, run / f"sparams_{i+1:02d}_sample_{sample}.png")
    print(results["test"], flush=True)


def predict(args):
    with np.load(args.model, allow_pickle=False) as data:
        if data["parameter_names"].tolist() != PARAMETER_NAMES:
            raise ValueError("Unexpected geometry parameter order")
        model = LocalEnsemble(dict(data))
    if args.s2p:
        x, freq, actual = read_sample(args.s2p)
        np.testing.assert_allclose(freq, model.arrays["frequency_hz"], rtol=0, atol=1)
    else:
        x = np.asarray(args.geometry)
    s, z = model.predict(x)
    np.savez_compressed(args.output, x=x, s=s, coefficients=z, frequency_hz=model.arrays["frequency_hz"],
                        parameter_names=PARAMETER_NAMES)
    if args.s2p:
        print(score_responses(selected_channels(actual)[None], selected_channels(s)[None])["overall"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--cache", type=Path, default=CACHE_DIR)
    training.add_argument("--reference-run", type=Path, default=REFERENCE)
    prediction = commands.add_parser("predict")
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--output", type=Path, default=Path("ensemble_prediction.npz"))
    group = prediction.add_mutually_exclusive_group(required=True)
    group.add_argument("--geometry", type=float, nargs=17)
    group.add_argument("--s2p", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        predict(args)
