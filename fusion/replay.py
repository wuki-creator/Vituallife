"""Replay the frozen MagAOP-Cell predictor, retaining its calibration predictions."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

import numpy as np

# Upstream checkout 2a2168ce461e9ec7c4500a995bb20ff4dcc2c73a, trusted NPZs only.
CODE = Path(os.environ['MAG_CODE'])
DATA = Path(os.environ['MAG_DATA'])
K562 = Path(os.environ.get('MAG_K562', str(DATA)))
HERE = Path(__file__).resolve().parent
WORK = HERE / 'private'
WORK.mkdir(exist_ok=True)
BASE = 'magaop_precision_corsi'
CASES = ['adamson', 'norman', 'k562', 'rpe1', 'rpe1_shared', 'rpe1_transfer']
FROZEN = {
    'aop_ising': '020d56f928271ac85c1ec2c7f8beafa1b5b536b331dca5be0111a2f0876d85ab',
    'losses': 'f000beac2beb229eb69e4071434b9628ec1110cf902a3e7ea143418c6f4c2b89',
    'model': '1cb92586a35cf8f24b359e63c090dd01ac4252064865b9098aa71de953697581',
    'rsi': '3f723f1f65020714f98f0269586e84d98b6d97f4552d7473ced20b7238569faa',
    'trainer': 'ef188ce8c50041669d81cd2c17853c11653258f7017db89c3f390c001e24e431',
    'metrics': 'dd214ce41a2c54a0284913099da434818cbd57c3ee06c0d889859accf387314a',
    '../scripts/run_external': 'c3ee9e1d5c3ba49a536d5287f7ead65ee1cec4a545eab64206f923dfdeded90a',
}
for name, digest in FROZEN.items():
    data = (CODE / 'magaop_cell' / (name + '.py')).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Not the pinned source: ' + name)
sys.path[:0] = [str(CODE), str(CODE / 'scripts')]
from run_external import fit_fold, load, make_cv_split, score


def inputs(case):
    assert case in CASES
    ds = case.split('_')[0]
    t, f = DATA / (ds + '_targets.npz'), DATA / (ds + '_features.npz')
    if ds == 'k562' and not t.exists():
        t, f = K562 / 'k562_rich_features_v2.npz', K562 / 'k562_v4b_multiscale_id.npz'
    ex = DATA / 'k562_effect_field.npz' if case.startswith('rpe1_') else None
    T, F, field = load(t, f, ex)
    return T, F, None if case == 'rpe1_shared' else field


def run(case):
    start = time.monotonic()
    T, F, ex = inputs(case)
    for fold in range(5):
        tr, inner, outer, test = make_cv_split(T['ids'], fold)
        panel = np.r_[inner, outer, test]
        assert len(np.unique(np.r_[tr, panel])) == len(tr) + len(panel) == len(T['y'])
        # Explicitly exclude all test outcomes from the upstream fit, even at API level.
        masked = dict(T)
        for key in ('y', 'y_logvar'):
            masked[key] = T[key].copy()
            masked[key][test] = 0
        r = fit_fold(masked, F, ex, tr, inner, outer, seed=fold, epochs=95,
                     device=os.environ.get('MAG_DEVICE', 'cuda'))
        pred = r['precision_corsi'][panel]
        assert np.isfinite(pred).all()
        np.savez(WORK / f'{case}_{fold}.npz', index=panel, pred=pred)
        print(case, fold, len(test), round(time.monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    for case in sys.argv[1:] or CASES:
        run(case)
