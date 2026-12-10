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


def balanced_pca_scale(centered_features):
    """Equalize the total centered variance of S11, S21 and S22."""
    channels = centered_features.reshape(len(centered_features), -1, len(CHANNELS))
    energies = np.einsum("nfc,nfc->c", channels, channels, dtype=np.float64)
    if not np.isfinite(energies).all():
        raise ValueError("Non-finite training response variance")
    scale = np.divide(np.sqrt(energies.mean()), np.sqrt(energies),
                      out=np.ones_like(energies), where=energies > 0)
    return np.tile(scale.astype(centered_features.dtype), channels.shape[1])


def encode_responses(response, mean, components, scale=None):
    features = real_features(response) - mean
    if scale is not None:
        features *= scale
    return features @ components.T


def decode_responses(coefficients, mean, components, scale=None):
    features = coefficients @ components
    if scale is not None:
        features /= scale
    features += mean
    half = features.shape[1] // 2
    response = features[:, :half] + 1j * features[:, half:]
    return response.reshape(len(coefficients), -1, len(CHANNELS))


def response_scores(truth, response, denominator):
    if not np.isfinite(response).all():
        raise FloatingPointError("Non-finite S-parameters during scoring")
    mae = float(np.mean(np.abs(np.abs(response) - np.abs(truth))))
    r2 = None
    if denominator:
        error = np.sum(np.abs(response - truth)**2, dtype=np.float64)
        r2 = float(1 - error / denominator)
    return {"r2": r2, "magnitude_mae": mae}


def score_responses(actual, predicted):
    def score(truth, prediction):
        denominator = 0.0
        if len(truth) > 1:
            denominator = np.sum(np.abs(truth - truth.mean(axis=0))**2, dtype=np.float64)
        return response_scores(truth, prediction, denominator)

    return {
        "overall": score(actual, predicted),
        "by_channel": {
            name: score(actual[..., index], predicted[..., index])
            for index, name in enumerate(CHANNELS)
        },
    }


def pca_weighting_info(scale):
    multipliers = [1.0] * len(CHANNELS) if scale is None else scale[:len(CHANNELS)].tolist()
    return {
        "mode": "unweighted" if scale is None else "equal_channel_variance",
        "feature_multipliers": dict(zip(CHANNELS, multipliers)),
    }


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
