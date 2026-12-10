"""Shared-pole vector fitting on a positive-frequency band in complex baseband coordinates."""
import numpy as np
from utils.ridge import polynomial


def dictionary(s, poles):
    return np.column_stack((np.ones(len(s)), 1 / (s[:, None] - poles)))


class RationalModel:
    def fit(self, x, y, freq):
        s = 1j * (2 * (freq - freq[0]) / (freq[-1] - freq[0]) - 1)
        count = 32
        poles = -0.05 + 1j * np.linspace(-1, 1, count)
        sub = s[::5]
        rng = np.random.default_rng(20261209)
        traces = y[rng.choice(len(y), 64, replace=False), ::5].transpose(1, 0, 2).reshape(len(sub), -1)
        # Dominant training traces reduce the size of the shared denominator system.
        _, vectors = np.linalg.eigh(traces.conj().T @ traces)
        traces = traces @ vectors[:, -8:]
        for _ in range(8):
            basis = dictionary(sub, poles)
            q = np.linalg.qr(basis)[0]
            # Eliminate the individual numerators from H(s)*sigma(s) = numerator(s).
            lhs = traces[:, :, None] * basis[:, None, 1:]
            lhs = lhs.reshape(len(sub), -1)
            lhs -= q @ (q.conj().T @ lhs)
            rhs = q @ (q.conj().T @ traces) - traces
            correction = np.linalg.lstsq(lhs.reshape(-1, count), rhs.ravel(), rcond=1e-9)[0]
            poles = np.linalg.eigvals(np.diag(poles) - np.ones((count, 1)) @ correction[None, :])
            poles = -np.maximum(abs(poles.real), 1e-6) + 1j * poles.imag
        self.poles = poles
        # Orthonormal coordinates span the same rational functions and avoid poorly scaled residues.
        u, singular, _ = np.linalg.svd(dictionary(s, poles), full_matrices=False)
        self.basis = u[:, singular > singular[0] * 1e-10]
        z = self.encode(y)
        self.regressor = polynomial(3, 1.0).fit(x, np.concatenate((z.real, z.imag), axis=1))
        return self

    def encode(self, y):
        return (y.transpose(0, 2, 1) @ self.basis.conj()).reshape(len(y), -1)

    def decode(self, z):
        return (z.reshape(len(z), 3, -1) @ self.basis.T).transpose(0, 2, 1)

    def predict(self, x):
        real, imag = np.split(self.regressor.predict(x), 2, axis=1)
        return self.decode(real + 1j * imag)
