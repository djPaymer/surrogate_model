"""Train and run the vector fitting surrogate."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from rational import RationalModel
from utils.surrogate_cli import run_method


def fit(x, y, frequency):
    return RationalModel().fit(x, y, frequency)


if __name__ == "__main__":
    run_method(__file__, "rational", fit, uses_pca=False)
