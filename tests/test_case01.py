import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from utils.dataset import SPLIT_SEED, load_split, validate_split_geometry
from utils.prepare_data import prepare
from utils.responses import assemble_sparams, per_sample_squared_error, response_scores
from utils.s2p import BASE_VALUES_MM, EXPECTED_F_HZ, PARAMETER_NAMES, read_sample


class CaseDataTests(unittest.TestCase):
    def test_split_preserves_original_test_and_rejects_overlap(self):
        order = np.random.default_rng(SPLIT_SEED).permutation(6000)
        train, validation, test = load_split()
        np.testing.assert_array_equal(train, order[:4800])
        np.testing.assert_array_equal(validation, order[4800:5400])
        np.testing.assert_array_equal(test, order[5400:])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "splits.npz"
            np.savez(path, train=order[:5400], test=test)
            for actual, expected in zip(load_split(path), (train, validation, test)):
                np.testing.assert_array_equal(actual, expected)
            validation[0] = test[0]
            np.savez(path, train=train, validation=validation, test=test)
            with self.assertRaisesRegex(ValueError, "exactly once"):
                load_split(path)

    def test_duplicate_geometry_cannot_cross_partitions(self):
        rows = np.stack((BASE_VALUES_MM, BASE_VALUES_MM, BASE_VALUES_MM + 0.01))
        validate_split_geometry(rows, [0, 1], [2])
        with self.assertRaisesRegex(ValueError, "Identical geometries"):
            validate_split_geometry(rows, [0], [1, 2])

    def test_touchstone_format_and_grid(self):
        fields = "; ".join(f"{name}={value}" for name, value in reversed(list(zip(PARAMETER_NAMES, BASE_VALUES_MM))))
        data = np.empty((len(EXPECTED_F_HZ), 9))
        data[:, 0] = EXPECTED_F_HZ / 1e9
        data[:, 1:] = np.arange(1, 9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.s2p"

            def write_sample(format_, unit="GHz"):
                header = f"  ! Parameters = {{{fields}}}\n# {unit} S {format_} R 50"
                np.savetxt(path, data, header=header, comments="", fmt="%.12g")

            write_sample("RI")
            x, frequency, response = read_sample(path)
            np.testing.assert_array_equal(x, BASE_VALUES_MM)
            np.testing.assert_allclose(frequency, EXPECTED_F_HZ, rtol=0, atol=1)
            np.testing.assert_array_equal(response[0], [[1 + 2j, 5 + 6j], [3 + 4j, 7 + 8j]])
            data[:, 0] = EXPECTED_F_HZ
            write_sample("RI", "Hz")
            np.testing.assert_array_equal(read_sample(path)[1], EXPECTED_F_HZ)
            data[:, 0] = EXPECTED_F_HZ / 1e9
            write_sample("MA")
            with self.assertRaisesRegex(ValueError, "Touchstone options"):
                read_sample(path)
            data[[0, 1]] = data[[1, 0]]
            write_sample("RI")
            with self.assertRaisesRegex(ValueError, "Frequency grid"):
                read_sample(path)

            cache = path.parent / "cache"
            with patch("utils.prepare_data.SAMPLE_COUNT", 1):
                with self.assertRaisesRegex(ValueError, "Frequency grid"):
                    prepare(path.parent, cache)
                self.assertFalse(cache.exists())
                data[[0, 1]] = data[[1, 0]]
                write_sample("RI")
                with patch("builtins.print"):
                    prepare(path.parent, cache)
                saved = (cache / "Y.npy").read_bytes()
                write_sample("DB")
                with self.assertRaisesRegex(ValueError, "Touchstone options"):
                    prepare(path.parent, cache)
                self.assertEqual((cache / "Y.npy").read_bytes(), saved)


class ResponseTests(unittest.TestCase):
    def test_complex_score_and_per_sample_error(self):
        truth = np.array([1 + 0j, 3 + 0j])[:, None, None]
        prediction = np.array([1j, 3 + 0j])[:, None, None]
        scores = response_scores(truth, prediction)
        self.assertAlmostEqual(scores["r2"], 0.0)
        self.assertEqual(scores["magnitude_mae"], 0.0)
        np.testing.assert_allclose(per_sample_squared_error(truth, prediction), [2, 0])
        response = assemble_sparams(truth, prediction, truth)
        np.testing.assert_array_equal(response[..., 0, 1], response[..., 1, 0])

    def test_invalid_or_constant_scores(self):
        truth = np.full((600, 1, 3), 0.1 + 0.2j, dtype=np.complex64)
        self.assertIsNone(response_scores(truth, truth)["r2"])
        self.assertIsNone(response_scores(truth[:1], truth[:1])["r2"])
        with self.assertRaises(ValueError):
            response_scores(truth, truth[:1])
        truth[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            response_scores(truth, np.zeros_like(truth))
