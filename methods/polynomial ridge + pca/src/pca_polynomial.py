"""Train and run the polynomial ridge + pca surrogate."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.ridge import polynomial
from utils.surrogate_cli import run_method, select_regressor


def fit(x, z, truth, prep, run, ids, validation):
    configs = [dict(degree=d, alpha=a) for d in (2, 3) for a in (0.01, 1., 100.)]
    return select_regressor(polynomial, configs, x, z, truth, prep, run, ids, validation, fit_size=4800)


if __name__ == "__main__":
    run_method(__file__, "polynomial", fit, uses_pca=True)
