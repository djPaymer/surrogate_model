"""Train and run the kernel ridge + pca surrogate."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from sklearn.kernel_ridge import KernelRidge
from utils.surrogate_cli import run_method, select_regressor


def kernel(kind, alpha, gamma):
    return KernelRidge(kernel=kind, degree=3, coef0=1, gamma=gamma, alpha=alpha)


def fit(x, z, truth, prep, run, ids, validation):
    configs = [dict(kind=kind, gamma=g, alpha=a) for kind in ("rbf", "polynomial")
               for g in (0.025, 0.1) for a in (0.0001, 0.01)]
    return select_regressor(kernel, configs, x, z, truth, prep, run, ids, validation, fit_size=1600)


if __name__ == "__main__":
    run_method(__file__, "kernel", fit, uses_pca=True)
