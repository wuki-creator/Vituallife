"""A separate gene-disjoint Norman evaluation. Outer splits group both genes."""
from collections import defaultdict
from itertools import combinations_with_replacement
import hashlib
import os
import sys

import numpy as np
import pandas as pd

from replay import WORK, inputs, fit_fold, score
from compare import paired, OUT
from spectrum import wave, blend


def strict_splits(names):
    parts = [str(x).split('_') for x in names]
    genes = set(g for row in parts for g in row)
    key = lambda x: hashlib.sha256(('gene-hold-v1|'+x).encode()).hexdigest()
    group = {g: i % 5 for i, g in enumerate(sorted(genes, key=key))}
    tags = [tuple(sorted(group[g] for g in row)) for row in parts]
    used = np.zeros(len(parts), int)
    for f, tag in enumerate(combinations_with_replacement(range(5), 2)):
        test = np.array([i for i,t in enumerate(tags) if t == tag], dtype=int)
        if not len(test):
            continue
        pool = np.array([i for i,t in enumerate(tags) if set(t).isdisjoint(tag)])
        assert not ({g for i in pool for g in parts[i]} & {g for i in test for g in parts[i]})
        used[test] += 1
        a = np.random.default_rng(f).permutation(pool)
        b = max(2, len(a)//8)
        yield f, a[2*b:], a[:b], a[b:2*b], test
    assert np.array_equal(used, [int(len(p)==2) for p in parts]) and used.sum() == 129


def run(offset, stride):
    T, F, ex = inputs('norman')
    for f, tr, inner, outer, test in strict_splits(T['names']):
        if f % stride != offset:
            continue
        idx = np.r_[inner, outer, test]
        masked = dict(T)
        for k in ('y', 'y_logvar'):
            masked[k] = np.zeros_like(T[k])
            fit = np.r_[tr, inner, outer]
            masked[k][fit] = T[k][fit]
        r = fit_fold(masked, F, ex, tr, inner, outer, seed=f, epochs=95,
                     device=os.environ.get('MAG_DEVICE', 'cuda'))
        np.savez(WORK / f'strict_{f}.npz', pred=r['precision_corsi'][idx], idx=idx)
        print(f, len(tr), len(inner)+len(outer), len(test), flush=True)


def summarize():
    T, F, _ = inputs('norman')
    views = [F[k] for k in ('wb_pca96', 'res_pca96', 'wb_coexp25', 'res_coexp25')]
    y = T['y'].astype(float)
    methods = defaultdict(list)
    tests, means, groups, logs = [], [], [], []
    for f, tr, inner, outer, test in strict_splits(T['names']):
        cal = np.r_[inner, outer]
        idx = np.r_[cal, test]
        a = np.load(WORK / f'strict_{f}.npz')
        assert np.array_equal(idx, a['idx'])
        mag = a['pred'].astype(float)
        pred, pars = wave(views, tr, idx, y[tr], seed=727+f)
        methods['mag'].append(mag[len(cal):])
        info = dict(fold=f, n_fit=len(tr), n_cal=len(cal), n_test=len(test))
        for tag, val in pred.items():
            z, weight = blend(mag, val, y[cal], T['cis'][cal])
            methods[tag].append(val[len(cal):])
            methods['fusion' if tag == 'wave' else 'fusion_'+tag].append(z)
            info['weight_'+tag], info['lambda_'+tag] = weight, pars[tag]
        logs.append(info)
        tests.extend(test)
        groups.extend([f]*len(test))
        means.extend([y[tr].mean(0)]*len(test))
    folds = np.array(groups)
    metrics = score({k:np.vstack(v) for k,v in methods.items()}, y[tests], np.array(means), T['cis'][tests], folds)
    frame = pd.concat({name:pd.DataFrame(vals) for name, vals in metrics.items()}, axis=1)
    assert np.isfinite(frame.values).all()
    scores = pd.DataFrame([dict(method=k, n=len(tests), **frame[k].mean()) for k in methods])
    scores.to_csv(OUT / 'strict_summary.csv', index=False)
    print(scores.to_string(index=False))
    pairs = [('fusion','mag'), ('fusion','wave'), ('wave','mag'), ('fusion','fusion_flat')]
    pd.DataFrame(paired('norman_strict', frame, folds, pairs)).to_csv(OUT / 'strict_paired.csv', index=False)
    pd.DataFrame(logs).to_csv(OUT / 'strict_weights.csv', index=False)
    pd.DataFrame([dict(fold=f, method=k, **frame[k][folds==f].mean())
                  for f in np.unique(folds) for k in methods]).to_csv(OUT / 'strict_folds.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1:] == ['score']:
        summarize()
    else:
        run(*map(int, sys.argv[1:]) if sys.argv[1:] else (0,1))
