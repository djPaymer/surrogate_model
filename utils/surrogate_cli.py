"""Train and evaluate supplementary microwave filter surrogates."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import torch

METHODS = Path(__file__).resolve().parents[1] / "methods"
sys.path.insert(0, str(METHODS / "kriging + pca/src"))
from pca_kriging import load_training_inputs, project_targets, selected_channels
from utils.prepare_data import CACHE_DIR
from utils.responses import assemble_sparams, decode_responses, save_response_plot, score_responses
from utils.s2p import PARAMETER_NAMES, read_sample

REFERENCE = METHODS / "mlp + pca/output/2026-12-10_11-36-51_782993"


def decode(z, prep):
    return decode_responses(z.astype(np.float32), prep["pca_mean"], prep["components"], prep.get("pca_scale"))


def predict(bundle, geometry):
    x = np.atleast_2d(np.asarray(geometry, dtype=np.float64))
    if x.ndim != 2 or x.shape[1] != 17 or not np.isfinite(x).all():
        raise ValueError("Expected 17 finite geometry dimensions")
    a = bundle["preprocessing"]
    output = bundle["model"].predict((x - a["x_mean"]) / a["x_std"])
    if "components" in a:
        output = decode(output, a)
    return assemble_sparams(output[..., 0], output[..., 1], output[..., 2])


def select_regressor(build, configs, x, z, truth, prep, run, ids, validation, fit_size):
    order = np.random.default_rng(20261209).permutation(len(x))
    fit = order[:fit_size]
    val, val_x = validation
    np.savez(run / "selection_split.npz", fit=ids[fit], validation=val)
    history = []
    actual = truth[val]
    for cfg in configs:
        model = build(**cfg).fit(x[fit], z[fit])
        mae = float(np.abs(np.abs(decode(model.predict(val_x), prep)) - np.abs(actual)).mean())
        history.append(dict(config=cfg, validation_mae=mae))
    best = min(history, key=lambda row: row["validation_mae"])["config"]
    (run / "selection.json").write_text(json.dumps(history, indent=2))
    print(f"Selected {best}", flush=True)
    return build(**best).fit(x, z)


def train(args, method, fit_model, uses_pca):
    x, y, freq, tr, te, prep, ref = load_training_inputs(args.cache, args.reference_run)
    run = args.output_dir / datetime.now(ZoneInfo("Asia/Krasnoyarsk")).strftime("%Y-%m-%d_%H-%M-%S_%f")
    run.mkdir(parents=True)
    print(f"Run directory: {run}", flush=True)
    start = perf_counter()
    xs = (x[tr] - prep["x_mean"]) / prep["x_std"]
    if uses_pca:
        z = project_targets(y, tr, prep)
        val = ref["validation"]
        val_x = (x[val] - prep["x_mean"]) / prep["x_std"]
        model = fit_model(xs, z, y, prep, run, tr, (val, val_x))
    else:
        prep = {key: prep[key] for key in ("x_mean", "x_std")}
        model = fit_model(xs, y[tr], freq)
    seconds = perf_counter() - start
    bundle = dict(model=model, preprocessing=prep, method=method, frequency_hz=freq,
                  parameter_names=PARAMETER_NAMES)
    joblib.dump(bundle, run / "model.joblib")
    np.savez(run / "splits.npz", train=tr, validation=ref["validation"], test=te)
    truth = y[te]
    pred = np.concatenate([selected_channels(predict(bundle, x[te[i:i+32]])) for i in range(0, len(te), 32)])
    timing = []
    for i in range(110):
        start = perf_counter()
        predict(bundle, x[te[0]])
        if i >= 10:
            timing.append((perf_counter() - start) * 1000)
    results = dict(method=method, reference=args.reference_run.name, train_seconds=seconds,
                   test=score_responses(truth, pred), median_ms=float(np.median(timing)),
                   p95_ms=float(np.percentile(timing, 95)), samples_ms=timing)
    if method == "rational":
        results["representation_only"] = score_responses(truth, model.decode(model.encode(truth)))
    (run / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    for i, sample in enumerate(ref["plotted_samples"]):
        save_response_plot(freq, truth[i], pred[i], sample, run / f"sparams_{i+1:02d}_sample_{sample}.png")
    print(results["test"]["overall"], flush=True)


def inference(args, method):
    bundle = joblib.load(args.model)
    if bundle["method"] != method:
        raise ValueError(f"Expected a {method} model, got {bundle['method']}")
    if args.s2p:
        x, freq, actual = read_sample(args.s2p)
        np.testing.assert_allclose(freq, bundle["frequency_hz"], rtol=0, atol=1)
    else:
        x = np.array(args.geometry)
    s = predict(bundle, x)[0]
    np.savez_compressed(args.output, s=s, x=x, frequency_hz=bundle["frequency_hz"], parameter_names=PARAMETER_NAMES)
    if args.s2p:
        print(score_responses(selected_channels(actual)[None], selected_channels(s)[None])["overall"])


def run_method(script, method, fit_model, *, uses_pca):
    parser = argparse.ArgumentParser(description=f"Train or run the {method} filter surrogate")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--output-dir", type=Path, default=Path(script).resolve().parents[1] / "output")
    training.add_argument("--cache", type=Path, default=CACHE_DIR)
    training.add_argument("--reference-run", type=Path, default=REFERENCE)
    prediction = commands.add_parser("predict")
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--output", type=Path, default=Path("prediction.npz"))
    group = prediction.add_mutually_exclusive_group(required=True)
    group.add_argument("--s2p", type=Path)
    group.add_argument("--geometry", type=float, nargs=17)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.command == "train":
        train(args, method, fit_model, uses_pca)
    else:
        inference(args, method)
