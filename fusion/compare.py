"""Conditional paired intervals. Resample perturbations, not readout genes."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT, WORK = HERE / 'results', HERE / 'private'
CASES = ['adamson', 'norman', 'k562', 'rpe1', 'rpe1_shared', 'rpe1_transfer']
DRAWS = 5000


def paired(case, score, folds, comparisons):
    diffs = pd.concat({a+'~'+b: score[a] - score[b] for a, b in comparisons}, axis=1)
    d = diffs.to_numpy()
    rng = np.random.default_rng(20261218)
    boot = np.zeros((DRAWS, d.shape[1]))
    for f in np.unique(folds):
        idx = np.flatnonzero(folds == f)
        for j in range(0, DRAWS, 100):
            draws = rng.choice(idx, size=(100, len(idx)))
            counts = np.zeros((100, len(d)), dtype=np.float64)
            np.add.at(counts, (np.arange(100)[:, None], draws), 1)
            boot[j:j+100] += counts @ d / len(d)
    bounds = np.percentile(boot, [2.5, 97.5], axis=0)
    for j, (comp, metric) in enumerate(diffs):
        method, ref = comp.split('~')
        sign = -1 if metric in ('mse', 'mae') else 1
        yield dict(case=case, method=method, reference=ref, metric=metric,
                   n=len(d), delta=d[:, j].mean(), low=bounds[0,j], high=bounds[1,j],
                   better=(sign*d[:,j] > 0).sum(), tied=(d[:,j] == 0).sum(),
                   folds_better=sum(sign*d[folds == f, j].mean() > 0 for f in np.unique(folds)))


def main():
    summary, byfold, pairs, checks, weights, coefs = [], [], [], [], [], []
    for case in CASES:
        frame = pd.read_pickle(WORK / (case+'_scores.pkl'))
        meta = np.load(WORK / (case+'_heldout.npz'))
        fold = meta['fold']
        groups = {case: np.ones(len(frame), dtype=bool)}
        if case == 'norman':
            names, seen = meta['names'], meta['seen']
            for k in (-1, 0, 1, 2):
                groups['norman_'+('single' if k < 0 else 'seen'+str(k))] = seen == k
            strict = np.zeros(len(frame), dtype=bool)
            for f in range(5):
                known = set('_'.join(names[fold != f]).split('_'))
                for i in np.flatnonzero((fold == f) & (seen >= 0)):
                    strict[i] = not (known & set(names[i].split('_')))
            print('Norman unseen in any other fold', strict.sum())
            if strict.any():
                groups['norman_no_component'] = strict
        for k, mask in groups.items():
            X = frame[mask]
            for method in X.columns.levels[0]:
                summary.append(dict(case=k, n=len(X), method=method, **X[method].mean()))
            pairs.extend(paired(k, X, fold[mask],
                                [('fusion', 'mag'), ('fusion', 'flat'), ('fusion', 'wave'),
                                 ('fusion', 'fusion_flat'), ('fusion', 'fusion_scrambled'),
                                 ('half', 'mag'), ('wave', 'flat'), ('wave', 'mag'),
                                 ('bands', 'mag'), ('bands', 'duo'), ('bands', 'mag_bands'),
                                 ('bands', 'bands_null'), ('mag_bands', 'mag'), ('duo', 'mag'),
                                 ('bands', 'fusion'), ('mag_bands', 'mag_null'),
                                 ('fusion_flat', 'mag'), ('bands_null', 'mag')]))
        for f in range(5):
            A = frame[fold == f]
            for m in A.columns.levels[0]:
                byfold.append(dict(case=case, fold=f, n=len(A), method=m, **A[m].mean()))
        checks.append(pd.read_csv(OUT / (case+'_verification.csv')))
        weights.append(pd.read_csv(OUT / (case+'_weights.csv')))
        coefs.append(pd.read_csv(OUT / (case+'_bands.csv')))
        if case == 'rpe1_shared':
            control = frame
            common = {key: meta[key] for key in ('names', 'fold', 'y', 'cis', 'ref')}
        if case == 'rpe1_transfer':
            assert all(np.array_equal(meta[key], value) for key, value in common.items())
            transfer = pd.concat(dict(mag=frame.mag, fusion=frame.fusion,
                                      no_source_mag=control.mag, no_source_fusion=control.fusion), axis=1)
            pairs.extend(paired('source_effect', transfer, fold,
                                [('mag','no_source_mag'), ('fusion','no_source_fusion')]))
    for name, df in [('summary', pd.DataFrame(summary)), ('paired', pd.DataFrame(pairs)),
                     ('folds', pd.DataFrame(byfold)), ('verification', pd.concat(checks)),
                     ('weights', pd.concat(weights)), ('coefficients', pd.concat(coefs))]:
        df.to_csv(OUT / (name+'.csv'), index=False, float_format='%.12g')
    print(pd.DataFrame(summary).pivot(index='case', columns='method', values='centered_pearson').round(5))


if __name__ == '__main__':
    main()
