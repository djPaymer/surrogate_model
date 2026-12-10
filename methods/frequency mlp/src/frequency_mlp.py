"""Train and run the frequency mlp surrogate."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from frequency import FrequencyModel
from utils.surrogate_cli import run_method


def fit(x, y, frequency):
    return FrequencyModel().fit(x, y, frequency)


if __name__ == "__main__":
    run_method(__file__, "frequency", fit, uses_pca=False)
