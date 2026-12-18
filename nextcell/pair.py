"""Hold out the entire double-perturbation class and fit using singles only."""
import os
import numpy as np
import pandas as pd
from run_panel import SAVE, basis, wave, blend, recalibrate, shared_state, local_expert
from replay import inputs, score, fit_fold


def main():
    t, F, ex = inputs('norman')
    names = np.asarray(t['names'],str)
    singles = {v:i for i,v in enumerate(names) if '_' not in v}
    te = np.array([i for i,v in enumerate(names) if '_' in v])
    assert len(te)==129 and len(singles)==101 and ex is None
    tr0 = np.array(list(singles.values()))
    order = tr0[np.argsort(t['ids'][tr0])]
    n = len(order)//8
    inner,outer,tr = order[:n],order[n:2*n],order[2*n:]
    cal = np.r_[inner,outer]
    idx = np.r_[cal,te]
    assert set(np.r_[tr,cal]) == set(tr0) and not set(te)&set(tr0)
    masked = dict(t)
    for k in ('y','y_logvar'):
        masked[k] = np.zeros_like(t[k])
        masked[k][tr0] = t[k][tr0]
    pred = fit_fold(masked,F,None,tr,inner,outer,seed=0,epochs=95,
                    device=os.environ.get('MAG_DEVICE','cuda'))
    mag = pred['precision_corsi'][idx].astype(float)
    fit, ycal = masked['y'][tr].astype(float), masked['y'][cal].astype(float)
    cis = t['cis'][cal]
    views = [F[k] for k in ('wb_pca96','res_pca96','wb_coexp25','res_coexp25')]
    local = local_expert(views+[F[k] for k in ('wb_coreg512_diff','res_coreg512_diff','mie_4ch')],
                         None,tr,idx,fit)
    w = wave(views,tr,idx,fit,727)[0]['wave']
    omega, W = basis(fit)
    methods, audit = shared_state(fit,mag,w,local,omega,W,ycal,cis)
    means = np.broadcast_to(fit.mean(0),(len(te),fit.shape[1]))
    methods.update(mag=mag[len(cal):], wave=w[len(cal):],local=local[len(cal):],mean=means,
                   fusion=blend(mag,w,ycal,cis)[0],
                   bands=recalibrate(mag,w,fit.mean(0),W,ycal,cis)[1][0])
    # Both singles available for all combinations, including calibration singles.
    methods['additive'] = np.stack([sum(masked['y'][singles[g]].astype(float)
                                     for g in names[i].split('_')) for i in te])
    methods['average'] = .5*methods['additive']
    folds = np.zeros(len(te),dtype=int)
    case = 'single_pair'
    metrics = score(methods,t['y'][te].astype(float),means,t['cis'][te],folds)
    frame = pd.concat({k:pd.DataFrame(v) for k,v in metrics.items()},axis=1)
    assert np.isfinite(frame.values).all()
    frame.to_csv(SAVE/(case+'_scores.csv'),index=False)
    np.savez_compressed(SAVE/(case+'.npz'),names=names[te],fold=folds,mean_fit=means,**methods)
    pd.DataFrame([dict(case=case,fold=0,fit=len(tr),cal=len(cal),test=len(te),**a)
                  for a in audit]).to_csv(SAVE/(case+'_audit.csv'),index=False)
    print(frame.mean().unstack().round(6).to_string())


if __name__=='__main__':
    main()
