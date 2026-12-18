"""Numerical smoke test for SharedGeometry.lean. Synthetic inputs only.

Run with python fusion/check_geometry.py. This exercises the actual graph-basis
routine and the full SVD convention in the pinned MagAOP-Cell trainer. No
prediction accuracy is inferred from the test.
"""
import numpy as np
from spectrum import basis, blend


def check():
    rng = np.random.default_rng(617)
    n, g = 73, 512
    y = rng.standard_normal((n, g))
    centered = y - y.mean(0)
    omega, W = basis(y)
    _, _, Vt = np.linalg.svd(centered, full_matrices=True)
    Q = Vt @ W
    # Columns represent centred response vectors.
    x, y0 = rng.standard_normal((2, g))
    z = W.T @ x
    delta = x - y0
    m = Vt @ x
    graph_ratio = np.sqrt(1 + np.linalg.norm(omega*(W.T @ delta))**2 /
                          np.linalg.norm(delta)**2)
    r, d = rng.standard_normal((2, g))
    a = 0.27
    errors = dict(
        orthogonality=np.max(np.abs(Q.T @ Q - np.eye(g))),
        change_of_basis=np.max(np.abs(Q @ z - m)),
        round_trip=np.max(np.abs(Q.T @ (Q @ z) - z)),
        inner_product=abs((Q @ z) @ (Q @ (W.T @ y0)) - x @ y0),
        distance=abs(np.linalg.norm(Q @ (W.T @ delta)) - np.linalg.norm(delta)),
        blend_loss=abs(np.linalg.norm(r - a*d)**2 -
                       (r @ r - 2*a*(r @ d) + a*a*(d @ d))))
    assert max(errors.values()) < 1.e-9
    assert 1 <= graph_ratio <= np.sqrt(5) + 1.e-10

    # One masked coordinate, one calibration row, one evaluation row.
    # In the retained coordinates <r,d> / <d,d> = 2 / 5.
    mag = np.zeros((2, 3))
    alt = np.array([[100., 1., 2.], [1., 2., 3.]])
    pred, alpha = blend(mag, alt, np.array([[-100., 0., 1.]]), np.array([0]))
    assert abs(alpha-.4) < 1.e-12
    np.testing.assert_allclose(pred[0], .4*alt[1])
    print('synthetic rows', n, 'readouts', g, 'max error', max(errors.values()))
    print('graph/Euclidean distance', graph_ratio, 'masked weight', alpha)
    print(errors)


if __name__ == '__main__':
    check()
