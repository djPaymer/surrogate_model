"""PCA response representation, metrics and plots shared by both models."""
from __future__ import annotations

import numpy as np

CHANNELS = ("S11", "S21", "S22")
N_COMPONENTS = 64


def assemble_sparams(s11, s21, s22):
    s11, s21, s22 = np.broadcast_arrays(s11, s21, s22)
    s = np.empty(s11.shape + (2, 2), dtype=np.result_type(s11, s21, s22))
    s[..., 0, 0], s[..., 1, 0] = s11, s21
    s[..., 0, 1], s[..., 1, 1] = s21, s22
    return s


def real_features(response):
    flat = response.reshape(len(response), -1)
    return np.concatenate((flat.real, flat.imag), axis=1).astype(np.float32)


def encode_responses(response, mean, components):
    return (real_features(response) - mean) @ components.T


def fit_preprocessing(x, y, indices):
    import torch

    geometry = x[indices]
    x_mean, x_std = geometry.mean(axis=0), geometry.std(axis=0)
    x_std[np.all(geometry == geometry[:1], axis=0)] = 1
    features = real_features(y[indices])
    if not np.isfinite(features).all():
        raise ValueError("Non-finite training S-parameters")
    pca_mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    features -= pca_mean
    print("Fitting PCA on the training split", flush=True)
    _, _, vectors = torch.pca_lowrank(
        torch.from_numpy(features), q=min(N_COMPONENTS + 12, *features.shape), center=False, niter=4,
    )
    components = vectors[:, :N_COMPONENTS].T.contiguous().numpy()
    return dict(x_mean=x_mean, x_std=x_std, pca_mean=pca_mean, components=components), features @ components.T


def decode_responses(coefficients, mean, components):
    features = coefficients @ components + mean
    half = features.shape[1] // 2
    response = features[:, :half] + 1j * features[:, half:]
    return response.reshape(len(coefficients), -1, len(CHANNELS))


def per_sample_squared_error(truth, response):
    truth, response = validated_responses(truth, response)
    return np.sum(np.abs(response - truth)**2, axis=tuple(range(1, truth.ndim)))


def validated_responses(truth, response):
    if truth.shape != response.shape or truth.ndim < 2 or not truth.size:
        raise ValueError("Expected matching, nonempty S-parameter arrays")
    if not np.isfinite(truth).all() or not np.isfinite(response).all():
        raise ValueError("Non-finite S-parameters during scoring")
    return truth.astype(np.complex128, copy=False), response.astype(np.complex128, copy=False)


def response_scores(truth, response):
    truth, response = validated_responses(truth, response)
    mae = float(np.mean(np.abs(np.abs(response) - np.abs(truth))))
    r2 = None
    if not np.all(truth == truth[:1]):
        denominator = np.sum(np.abs(truth - truth.mean(axis=0))**2)
        error = np.sum(np.abs(response - truth)**2)
        r2 = float(1 - error / denominator) if denominator else None
    return {"r2": r2, "magnitude_mae": mae}


def plot_error_extremes(frequency, truth, response, indices, directory, suffix=""):
    errors = per_sample_squared_error(truth, response)
    plotted = {}
    for label, position in (("best", errors.argmin()), ("worst", errors.argmax())):
        sample = int(indices[position])
        save_response_plot(frequency, truth[position], response[position], sample,
                           directory / f"sparams_{label}_sample_{sample}{suffix}.png")
        plotted[label] = {"index": sample, "squared_error": float(errors[position])}
    return plotted


def save_response_plot(frequency, actual, predicted, sample, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 1, sharex=True)
    figure.suptitle(f"S-параметры · тестовый вариант {sample}")
    for channel, (axis, name) in enumerate(zip(axes, CHANNELS)):
        for values, style, label in ((actual, "-", "Исходные данные"), (predicted, "--", "Прогноз")):
            db = 20 * np.log10(np.maximum(np.abs(values[:, channel]), 1e-12))
            axis.plot(frequency / 1e9, db, style, label=label)
        axis.set_ylabel(f"|{name}|, дБ")
        axis.grid(alpha=0.2)
    axes[0].legend()
    axes[-1].set_xlabel("Частота, ГГц")
    figure.savefig(path, dpi=180)
