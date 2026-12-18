"""Fold-specific response operators. No labels from the evaluation panel."""
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-12)


def local_expert(views, source, tr, query, yt):
    """Transfer a response from similar training perturbations.
    Similarity is computed on control features and optional source measurements.
    """
    def cosine(z):
        z = np.asarray(z, dtype=float)
        u = unit(z - z[tr].mean(0))
        return u[query] @ u[tr].T
    sim = sum(cosine(v) for v in views)/len(views)
    if source is not None:
        sim = .5*(sim + cosine(source))
    pos = np.maximum(sim, 0.)**4
    # One pseudo-observation at the training mean.
    return yt.mean(0) + pos @ (yt - yt.mean(0))/(1 + pos.sum(1, keepdims=True))


def components(yt, omega, basis):
    """SVD projectors and graph resolvent in the same gene coordinates."""
    _, _, m = np.linalg.svd(yt-yt.mean(0), full_matrices=True)
    blocks = [m[:1], m[1:8], m[8:32], m[32:]]
    smooth = (basis/(1.+omega**2)) @ basis.T
    return [b for b in blocks if len(b)], smooth


def design(yt, mag, wave, local, omega, basis):
    """The first axis is calibration followed by test. Last axis indexes operators."""
    blocks, smooth = components(yt, omega, basis)
    fields = [mag-yt.mean(0), wave-mag, local-mag]
    raw = np.stack(fields, axis=2)
    sub = []
    filtered = []
    for v in fields:
        for b in blocks:
            part = (v @ b.T) @ b
            sub.append(part)
            filtered.append(part @ smooth)
    return raw, np.stack(sub, axis=2), np.stack(filtered, axis=2)


def correction(mag, design, ycal, cis):
    """Calibrate a ridge residual once. Shrink toward the frozen prediction."""
    n = len(ycal)
    assert n == len(cis) and 0 < n < len(mag)
    ok = np.arange(ycal.shape[1])[None, :] != cis[:, None]
    x = design[:n][ok]
    r = (ycal - mag[:n])[ok]
    gram = x.T @ x
    ridge = (.05 + 32./n) * (np.diag(gram) + 1.e-10)
    coeff = np.linalg.solve(gram + np.diag(ridge), x.T @ r)
    obj = np.sum((r - x @ coeff)**2) + np.dot(ridge, coeff**2)
    base = r @ r
    assert obj <= base + 1.e-7*max(base, 1.)
    return mag[n:] + design[n:] @ coeff, coeff, float(base-obj)


def shared_state(yt, mag, wave, local, omega, basis, ycal, cis):
    raw, modes, graph = design(yt, mag, wave, local, omega, basis)
    rows, audit = {}, []
    for model, x in [('scalar', raw), ('svd_only', modes),
                     ('shared', np.concatenate((modes, graph), axis=2))]:
        pred, weights, decrease = correction(mag, x, ycal, cis)
        rows[model] = pred
        audit.append(dict(model=model, width=len(weights), l2=np.linalg.norm(weights),
                          calibration_objective_drop=decrease))
    return rows, audit


def control_map(source, target):
    """Regularized mapping estimated solely from control correlations.
    Rows denote matching targets. Columns denote matching readout genes.
    """
    a, b = source, target
    gram = a.T @ a
    lam = max(np.trace(gram)/len(gram), 1.e-10)
    eye = np.eye(len(gram))
    return eye + np.linalg.solve(gram + lam*eye, a.T @ (b-a)), lam


def transport(src, tgt, si, ti, sp, tp, cis):
    """Same ordering of anchors and readouts in both lines, self entries removed."""
    def stack(view, idx, cols):
        blocks = []
        for name in ('wb_coreg512', 'res_coreg512'):
            x = view[name][idx][:,cols].astype(float)
            ii = np.flatnonzero(cis >= 0)
            x[ii,cis[ii]] = 0.
            blocks.append(x)
        return np.vstack(blocks)
    return control_map(stack(src, si, sp), stack(tgt, ti, tp))
