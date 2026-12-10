"""Train and run the gradient boosting + pca surrogate."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from regressors import TreeBoost
from utils.surrogate_cli import run_method


def fit(x, z, truth, prep, run, ids, validation):
    return TreeBoost().fit(x, z)


if __name__ == "__main__":
    run_method(__file__, "boost", fit, uses_pca=True)
