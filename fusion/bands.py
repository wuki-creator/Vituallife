"""Exploratory residual fits, with Mag-only and frequency-agnostic controls."""
import numpy as np


def recalibrate(mag, wave, mean, V, ycal, cis, n_bands=4):
    """Calibrate against errors of Mag on the two non-test calibration panels."""
    n = len(ycal)
    valid = np.arange(len(mean))[None, :] != cis[:, None]
    assert n < len(mag) and mag.shape == wave.shape
    fields = []
    for v in (mag - mean, wave - mag):
        if n_bands == 1:
            fields.append(v)
        else:
            for U in np.array_split(V, n_bands, axis=1):
                fields.append((v @ U) @ U.T)
    X = np.stack(fields, axis=-1)
    x, y = X[:n][valid], (ycal - mag[:n])[valid]
    results = []
    for k in [n_bands, 2*n_bands]:
        gram = x[:, :k].T @ x[:, :k]
        regularizer = np.diag(.1*np.diag(gram) + 1.e-10)
        beta = np.linalg.solve(gram + regularizer, x[:, :k].T @ y)
        results.append((mag[n:] + X[n:, :, :k] @ beta, beta))
    return results
