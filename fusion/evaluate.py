"""Compare predictions on the same held-out perturbations using upstream metrics."""
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay import BASE, CASES, HERE, WORK, inputs, make_cv_split, score
from spectrum import basis, blend, wave
from bands import recalibrate

SCORES = Path(os.environ['MAG_SCORES'])
OUT = HERE / 'results'
OUT.mkdir(exist_ok=True)
HASHES = {
    'adamson': '3a805ab6c6d1fa00ab71ceb11008db682868cc6d26241c027dcd9ff6479f8574',
    'norman': '3576fd7e9d6db4043226eb329a66393c904350f0b3f8d33d751eb699e67cda0f',
    'k562': '039498ae83374f07213f46f2eda9a55b059b30e4d386658109e6adba4dabc83d',
    'rpe1': '233f09ef6d6127613315f70feca2b2c7e879bc28b834d5c71b39c1a321146e37',
    'rpe1_shared': '62d8b7686fe07937460056ebca7e954adb7e2efd3c18f2a061fdae9d53de72ec',
    'rpe1_transfer': '1131e99b5eab7f803027a9f3ebd30a5b7d6b2ce28340c28333a66cca5f275635',
}


def evaluate(case):
    path = SCORES / f'cv_{case}.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[case]:
        raise ValueError('Unexpected reference file: ' + str(path))
    ref = np.load(path, allow_pickle=True)  # pinned public artifact, legacy names
    T, F, ex = inputs(case)
    y = T['y'].astype(np.float64)
    cis = T['cis']
    assert np.array_equal(ref['names'], T['names'])
    views = [F[k] for k in ('wb_pca96', 'res_pca96', 'wb_coexp25', 'res_coexp25')]
    if ex is not None:
        views += [ex]*4  # half of the total kernel weight
    mu = np.empty_like(y)
    methods, audit, coefs = {}, [], []
    counts = np.zeros(len(y), int)
    for fold in range(5):
        tr, inner, outer, test = make_cv_split(T['ids'], fold)
        cal = np.r_[inner, outer]
        idx = np.r_[cal, test]
        p = np.load(WORK / f'{case}_{fold}.npz')
        assert np.array_equal(idx, p['index']) and np.all(ref['fold'][test] == fold)
        assert np.array_equal(np.sort(np.r_[tr, idx]), np.arange(len(y)))
        counts[test] += 1
        mu[test] = y[tr].mean(0)
        mag = p['pred'].astype(float)
        pred, pars = wave(views, tr, idx, y[tr], seed=727+fold)
        rows = {'mag': mag[len(cal):]}
        record = dict(case=case, fold=fold, n_fit=len(tr), n_cal=len(cal), n_test=len(test))
        for label, value in pred.items():
            rows[label] = value[len(cal):]
            joint, a = blend(mag, value, y[cal], cis[cal])
            rows['fusion' if label == 'wave' else 'fusion_'+label] = joint
            record['weight_'+label] = a
            record['lambda_'+label] = pars[label]
        rows['half'] = .5*(rows['mag'] + rows['wave'])
        _, V = basis(y[tr])
        perm = np.random.default_rng(727+fold).permutation(len(V))
        for k, vec, tags in [(1, V, ('rescale', 'duo')), (4, V, ('mag_bands', 'bands')),
                             (4, V[perm], ('mag_null', 'bands_null'))]:
            fits = recalibrate(mag, pred['wave'], mu[test[0]], vec, y[cal], cis[cal], k)
            for tag, (z, coef) in zip(tags, fits):
                rows[tag] = z
                for ix, val in enumerate(coef):
                    coefs.append(dict(case=case, fold=fold, model=tag, band=ix%k,
                                      term='mag' if ix<k else 'wave_minus_mag', value=val))
        for label, mat in rows.items():
            methods.setdefault(label, np.full_like(y, np.nan))[test] = mat
        audit.append(record)
    assert np.all(counts == 1) and all(np.isfinite(m).all() for m in methods.values())
    metrics = score(methods, y, mu, cis, ref['fold'])
    errors = {k: np.max(np.abs(value-ref[BASE+'__'+k])) for k, value in metrics['mag'].items()}
    tab = pd.DataFrame([dict(case=case, metric=k, max_abs_diff=v,
                             published=ref[BASE+'__'+k].mean(), replay=metrics['mag'][k].mean())
                        for k, v in errors.items()])
    tab.to_csv(OUT / (case+'_verification.csv'), index=False)
    pd.DataFrame(audit).to_csv(OUT / (case+'_weights.csv'), index=False)
    pd.DataFrame(coefs).to_csv(OUT / (case+'_bands.csv'), index=False)
    # Check changes to means separately from per-row rank or rounding differences.
    if (tab.published - tab.replay).abs().max() > 5.e-5:
        raise ValueError(tab.to_string())
    np.savez_compressed(WORK / (case+'_heldout.npz'), **methods, fold=ref['fold'], seen=ref['seen'],
                        names=np.array(T['names'], str), cis=cis, y=y, ref=mu)
    frame = pd.concat({name: pd.DataFrame(vals) for name, vals in metrics.items()}, axis=1)
    frame.to_pickle(WORK / (case+'_scores.pkl'))
    print(case, tab.max_abs_diff.max(), frame.mean().unstack().round(6).to_string(), flush=True)


if __name__ == '__main__':
    for case in sys.argv[1:] or CASES:
        evaluate(case)
