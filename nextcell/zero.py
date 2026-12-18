"""Bidirectional cell-line transfer. No destination perturbation responses at fit time."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from run_panel import SAVE
from replay import K562, DATA
from operator_model import transport, control_map
from magaop_cell.metrics import compute_pds, per_target_metrics


def panels(ds):
    t, f = DATA/(ds+'_targets.npz'), DATA/(ds+'_features.npz')
    if ds == 'k562' and not t.exists():
        t, f = K562/'k562_rich_features_v2.npz', K562/'k562_v4b_multiscale_id.npz'
    meta = np.load(t, allow_pickle=True)
    genes = (meta['panel'] if 'panel' in meta.files else
             np.load(K562/'k562_top512_symbols.npy', allow_pickle=True))
    genes, names = np.asarray(genes, str), np.asarray(meta['names'], str)
    cis = meta['cis']
    assert len(set(genes)) == len(genes) == 512
    assert len(set(names)) == len(names)
    valid = cis >= 0
    assert np.array_equal(genes[cis[valid]], names[valid])
    return names, genes, np.load(f), t


def match(a, b):
    ia = {v:i for i,v in enumerate(a)}
    ib = {v:i for i,v in enumerate(b)}
    common = sorted(ia.keys() & ib.keys())
    return common, np.array([ia[v] for v in common]), np.array([ib[v] for v in common])


def contrast(x, folds, cis):
    """Scoring only. Each fold and each matrix has its own cis-excluded centroid."""
    out = np.empty_like(x)
    valid = np.arange(x.shape[1])[None,:] != cis[:,None]
    for f in np.unique(folds):
        i = folds == f
        mu = (x[i]*valid[i]).sum(0)/valid[i].sum(0)
        out[i] = x[i] - mu
    return out


def metrics(pred, y, folds, cis):
    m = per_target_metrics(pred, y, cis)
    pds = np.zeros(len(y))
    for f in np.unique(folds):
        j = folds == f
        pds[j] = compute_pds(pred[j], y[j], cis[j])
    specific = per_target_metrics(contrast(pred,folds,cis),contrast(y,folds,cis),cis)[:,0]
    return pd.DataFrame(dict(pearson_delta=m[:,0], mae=m[:,1], mse=m[:,3],
                             pds=pds, contrast=specific))


def project(held, source_idx, source_cols, cis, operator):
    pred = {}
    for k in ['mag','wave','fusion','bands','scalar','svd_only','shared','mean','local']:
        x = held[k][source_idx][:,source_cols].copy()
        pred[k] = x
        # A diagonal target effect cannot be allowed to spread into other coordinates.
        z = x.copy()
        valid = np.flatnonzero(cis >= 0)
        z[valid, cis[valid]] = 0.
        pred[k+'_map'] = z @ operator
    return pred


def run(source, target):
    sn, sg, sf, st = panels(source)
    tn, tg, tf, tt = panels(target)
    names, si, ti = match(sn, tn)
    genes, sp, tp = match(sg, tg)
    assert len(names)==1628 and len(genes)==156 and np.array_equal(sn[si],tn[ti])
    assert np.array_equal(sg[sp], tg[tp])
    lookup = {g:k for k,g in enumerate(genes)}
    cis = np.array([lookup.get(x,-1) for x in names])
    transform, lam = transport(sf,tf,si,ti,sp,tp,cis)
    # Negative control: shuffle target anchors together in both control views.
    # Remove self-correlations before permuting, keeping the column panel fixed.
    rng = np.random.default_rng(822)
    perm = rng.permutation(len(si))
    def anchor(view, ix, cols):
        a = []
        for k in ['wb_coreg512','res_coreg512']:
            v = view[k][ix][:,cols].astype(float)
            ok = np.flatnonzero(cis>=0)
            v[ok,cis[ok]]=0.
            a.append(v)
        return a
    null, _ = control_map(np.vstack(anchor(sf,si,sp)),
                          np.vstack([v[perm] for v in anchor(tf,ti,tp)]))
    held = np.load(SAVE/(source+'.npz'))
    assert np.array_equal(held['names'], sn)
    fold = held['fold'][si]
    preds = project(held,si,sp,cis,transform)
    preds['shared_shuffle'] = project(held,si,sp,cis,null)['shared_map']
    # Sensitivity: no test-fold target contributes an anchor row to the map.
    # Control-derived inputs for queries themselves are still available.
    for k in ['shared','mag','bands']:
        preds[k+'_hold'] = np.empty_like(preds[k])
    for f in np.unique(fold):
        test = fold == f
        tr = ~test
        heldmap, _ = transport(sf,tf,si[tr],ti[tr],sp,tp,cis[tr])
        assert set(si[test]).isdisjoint(si[tr])
        for k in ['shared','mag','bands']:
            values = preds[k][test].copy()
            ok = np.flatnonzero(cis[test]>=0)
            values[ok,cis[test][ok]] = 0.
            preds[k+'_hold'][test] = values @ heldmap
    # Separate, easier protocol. These responses are never passed to project().
    measured = np.load(st)['y'][si][:,sp].astype(float)
    src = measured.copy()
    ii = np.flatnonzero(cis >= 0)
    src[ii,cis[ii]] = 0.
    observed = dict(copy=measured,copy_map=src @ transform,copy_shuffle=src @ null)
    # First access to destination outcomes, after every forecast has been fixed.
    y = np.load(tt)['y'][ti][:,tp].astype(float)
    for prefix, methods in [('double',preds),('known',observed)]:
        case = prefix+'_'+source+'_'+target
        frame = pd.concat({k:metrics(value,y,fold,cis) for k,value in methods.items()},axis=1)
        assert np.isfinite(frame.values).all()
        np.savez_compressed(SAVE/(case+'.npz'),fold=fold,names=np.array(names),**methods)
        frame.to_csv(SAVE/(case+'_scores.csv'),index=False)
        if prefix == 'double':
            # Omit every row for which downstream cis masking was needed.
            valid = cis < 0
            reduced = pd.concat({k:metrics(value[valid],y[valid],fold[valid],cis[valid])
                                 for k,value in methods.items()},axis=1)
            reduced.to_csv(SAVE/('clean_'+case+'_scores.csv'),index=False)
            np.savez(SAVE/('clean_'+case+'.npz'),fold=fold[valid],names=np.array(names)[valid])
        print(case, frame.mean().unstack().round(6).to_string(),flush=True)
    return dict(source=source, target=target, n_source=len(sn), n_target=len(tn),
                common_targets=len(names), common_genes=len(genes), cis_masked=len(ii),
                control_rows=2*len(names), target_labels_used=0, ridge=lam,
                displacement=np.linalg.norm(transform-np.eye(len(genes))))


if __name__ == '__main__':
    table = [run('k562','rpe1'), run('rpe1','k562')]
    pd.DataFrame(table).to_csv(SAVE/'transport.csv', index=False)
