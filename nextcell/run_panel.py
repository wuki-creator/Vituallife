"""Fit the shared operator in the archived splits and verify all former baselines."""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'fusion'))
from replay import inputs, make_cv_split, score, WORK, CASES
from strict import strict_splits
from spectrum import basis, wave, blend
from bands import recalibrate
from operator_model import local_expert, shared_state

SAVE = HERE / 'private'
OUT = HERE / 'results'
SAVE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
STRICT = 'norman_strict'


def archives(case, names, ids):
    if case == STRICT:
        yield from strict_splits(names)
        return
    for f in range(5):
        yield (f, *make_cv_split(ids, f))


def check_reference(case, frame):
    strict = case == STRICT
    path = WORK.parent/'results'/('strict_summary.csv' if strict else 'summary.csv')
    reference = pd.read_csv(path)
    if not strict:
        reference = reference[reference.case == case]
    ref = reference.set_index('method')
    audit = []
    for m in ['mag','wave','fusion'] + ([] if strict else ['bands']):
        vals = frame[m].mean()
        delta = abs(vals - ref.loc[m,vals.index].astype(float)).max()
        assert delta < 1.e-7, (case,m,delta)
        audit.append(dict(case=case, model=m, max_difference=delta))
    return audit


def run(case):
    start = time.perf_counter()
    T, F, extra = inputs('norman' if case == STRICT else case)
    names = np.array(T['names'], str)
    Y = T['y'].astype(float)
    assert len(set(names)) == len(names)
    assert (extra is not None) == (case == 'rpe1_transfer')
    views = [F[k] for k in ('wb_pca96','res_pca96','wb_coexp25','res_coexp25')]
    anchors = views + [F[k] for k in ('wb_coreg512_diff','res_coreg512_diff','mie_4ch')]
    wave_views = views + ([] if extra is None else [extra]*4)
    fold = np.full(len(names), -1)
    means = np.zeros_like(Y)
    predictions, audit = {}, []
    for f,tr,inner,outer,te in archives(case, names, T['ids']):
        cal = np.r_[inner,outer]
        idx = np.r_[cal,te]
        assert len(np.unique(np.r_[tr,idx])) == len(tr)+len(idx) and np.all(fold[te]<0)
        tag = 'strict' if case == STRICT else case
        cache = np.load(WORK/f'{tag}_{f}.npz')
        assert np.array_equal(cache['idx' if case == STRICT else 'index'], idx)
        mag = cache['pred'].astype(float)
        yfit, ycal, ccal = Y[tr], Y[cal], T['cis'][cal]
        mean = yfit.mean(0)
        w = wave(wave_views, tr, idx, yfit, seed=727+f)[0]['wave']
        local = local_expert(anchors, extra, tr, idx, yfit)
        omega, W = basis(yfit)
        rows, params = shared_state(yfit,mag,w,local,omega,W,ycal,ccal)
        rows['mean'] = np.broadcast_to(mean,(len(te), len(mean)))
        rows['wave'] = w[len(cal):]
        rows['mag'] = mag[len(cal):]
        rows['local'] = local[len(cal):]
        rows['fusion'] = blend(mag,w,ycal,ccal)[0]
        rows['bands'] = recalibrate(mag,w,mean,W,ycal,ccal)[1][0]
        for m, val in rows.items():
            assert val.shape == (len(te),Y.shape[1]) and np.isfinite(val).all()
            predictions.setdefault(m, np.full_like(Y, np.nan))[te] = val
        fold[te] = f
        means[te] = mean
        for record in params:
            audit.append(dict(case=case,fold=f,fit=len(tr),cal=len(cal),test=len(te),**record))
    keep = np.flatnonzero(fold >= 0)
    assert len(keep) == (129 if case == STRICT else len(names))
    forecasts = {m:p[keep] for m,p in predictions.items()}
    per = score(forecasts, Y[keep], means[keep], T['cis'][keep], fold[keep])
    frame = pd.concat({k:pd.DataFrame(v) for k,v in per.items()}, axis=1)
    assert np.isfinite(frame.values).all()
    verify = check_reference(case, frame)
    np.savez_compressed(SAVE/(case+'.npz'), names=names[keep], fold=fold[keep],
                        mean_fit=means[keep], **forecasts)
    frame.to_csv(SAVE/(case+'_scores.csv'),index=False)
    pd.DataFrame(audit).to_csv(SAVE/(case+'_audit.csv'),index=False)
    pd.DataFrame(verify).to_csv(SAVE/(case+'_check.csv'),index=False)
    print(case, len(keep), round(time.perf_counter()-start,1),
          frame.mean().unstack()[['centered_pearson','mse','pds']].round(6).to_string(), flush=True)


if __name__ == '__main__':
    for key in sys.argv[1:] or CASES+[STRICT]:
        run(key)
