"""Spectral regression over a signed gene graph. No dependence on column order."""
import numpy as np


def kernel(views, tr):
    # Each view contributes a standardized linear kernel and a Gaussian kernel.
    # Width, origin and 99th-percentile norm cap are learned on training rows.
    gram = 0.
    for view in views:
        x = np.asarray(view, dtype=np.float64)
        x = x - x[tr].mean(0)
        norm = np.linalg.norm(x, axis=1)
        cap = max(np.percentile(norm[tr], 99), 1.e-10)
        x *= np.minimum(1., cap / np.maximum(norm, 1.e-10))[:, None]
        s = (x[tr]**2).sum() / len(tr)
        x /= np.sqrt(max(s, 1.e-10))
        b = x @ x[tr].T
        n = np.sum(x*x, axis=1)
        d = np.maximum(n[:, None] + n[tr] - 2*b, 0.)
        gram += (b + np.exp(-.5*d)) / (2*len(views))
    z = gram - gram[tr].mean(0)
    return z - z.mean(1, keepdims=True)


def basis(y, neighbors=24):
    """Signed graph Fourier modes from training expression deltas only."""
    a = y - y.mean(0)
    a /= np.maximum(np.linalg.norm(a, axis=0), 1.e-12)
    c = a.T @ a
    np.fill_diagonal(c, 0.)
    v = np.abs(c)
    mask = v >= np.partition(v, -min(neighbors, len(v)), axis=1)[:, -min(neighbors, len(v)), None]
    adj = c * (mask | mask.T)
    deg = np.sqrt(np.maximum(np.abs(adj).sum(1), 1.e-12))
    L = np.eye(len(c)) - adj / deg[:, None] / deg[None, :]
    w, V = np.linalg.eigh(L)
    return np.clip(w, 0., 2.), V


def wave(views, tr, q, yt, seed):
    """Ridge in graph Fourier coordinates with training-only GCV."""
    B = kernel(views, tr)
    s, U = np.linalg.eigh(B[tr])
    s = np.maximum(s[:, None], 0.)
    right = B[q] @ U
    mu = yt.mean(0)
    left = U.T @ (yt - mu)
    freq, V = basis(yt)
    perm = np.random.default_rng(seed).permutation(len(freq))
    result, chosen = {}, {}
    for name, f, vec in [('flat', 0*freq, V), ('wave', freq, V), ('scrambled', freq, V[perm])]:
        z = left @ vec
        penalty = 1. + f**2
        # The intercept consumes one df. GCV is summed across readout modes.
        def gcv(lam):
            keep = s / (s + lam*penalty)
            residual = (1.-keep)*z
            df = 1. + keep.sum(axis=0)
            return np.sum((residual**2).sum(axis=0) / np.maximum(len(tr)-df, 1.e-8)**2)
        lam = min(10.**np.arange(-3, 4), key=gcv)
        result[name] = mu + (right @ (z / (s + lam*penalty))) @ vec.T
        chosen[name] = lam
    return result, chosen


def blend(mag, alt, ycal, cis):
    """First len(ycal) rows are calibration, remaining rows are held out."""
    n = len(ycal)
    assert n and len(mag) == len(alt) > n
    err = ycal - mag[:n]
    step = alt[:n] - mag[:n]
    valid = np.arange(ycal.shape[1])[None, :] != cis[:, None]
    gain = np.sum(step[valid]*err[valid])
    denom = np.sum(step[valid]**2)
    alpha = np.clip(gain/denom, 0., 1.) if denom > 1.e-12 else 0.
    return mag[n:] + alpha*(alt[n:]-mag[n:]), float(alpha)
