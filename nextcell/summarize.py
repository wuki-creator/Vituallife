"""Audit split sizes and report perturbation-weighted metrics and paired contrasts."""
from pathlib import Path
import sys
import shutil
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'fusion'))
from compare import paired, CASES
SAVE = HERE/'private'
OUT = HERE/'results'


def gene_intervals(case, frame, names, pairs):
    # Sensitivity to genes reused across pairs. Exponential weights per gene,
    # with each pair weighted by the product of its two member weights.
    members = np.array([v.split('_') for v in names])
    assert members.shape==(129,2)
    genes, index = np.unique(members, return_inverse=True)
    i, j = index.reshape(-1,2).T
    w = np.random.default_rng(287).exponential(size=(5000,len(genes)))
    mass = w[:,i]*w[:,j]
    mass /= mass.sum(1,keepdims=True)
    for m,ref in pairs:
        d = frame[m]-frame[ref]
        lo,hi = np.percentile(mass @ d.to_numpy(), [2.5,97.5],axis=0)
        for k,name in enumerate(d):
            yield dict(case=case,method=m,reference=ref,metric=name,
                       n_genes=len(genes),delta=d[name].mean(),low=lo[k],high=hi[k])


def main():
    OUT.mkdir(exist_ok=True)
    averages, folds, pairs, genes = [], [], [], []
    old = CASES+['norman_strict']
    panel = old+['single_pair']
    zero = [x+'_'+d for x in ['double','clean_double','known']
            for d in ['k562_rpe1','rpe1_k562']]
    for case in panel+zero:
        meta = np.load(SAVE/(case+'.npz'))
        f,names = meta['fold'],meta['names']
        frame = pd.read_csv(SAVE/(case+'_scores.csv'),header=[0,1])
        assert len(f)==len(names)==len(frame)==len(set(names)) and np.isfinite(frame.values).all()
        if case in panel:
            key = 'shared'
            if case in ('norman_strict','single_pair'):
                assert len(f)==129 and sum('_' in s for s in names)==129
        elif case.startswith('known'):
            key = 'copy_map'
        else:
            key = 'shared_map'
        methods = list(frame.columns.get_level_values(0).unique())
        for m in methods:
            averages.append(dict(case=case,n=len(f),method=m,**frame[m].mean()))
            for k in np.unique(f):
                folds.append(dict(case=case,fold=k,n=(f==k).sum(),method=m,
                                  **frame[m][f==k].mean()))
        comparisons = [(key,m) for m in methods if m!=key]
        if key == 'shared_map':
            comparisons += [('mag_map','mag'),('wave_map','wave'),('bands_map','bands'),
                            ('shared_hold','mag_hold'),('shared_hold','mag'),('mag_hold','mag')]
        pairs.extend(paired(case,frame,f,comparisons))
        if case in ['single_pair','norman_strict']:
            genes.extend(gene_intervals(case,frame,names,comparisons))
    for fname, cases in [('audit',panel),('check',old)]:
        s = pd.concat([pd.read_csv(SAVE/(key+'_'+fname+'.csv')) for key in cases])
        s.to_csv(OUT/(fname+'.csv'),index=False)
    shutil.copyfile(SAVE/'transport.csv',OUT/'transport.csv')
    for name,data in [('summary',averages),('folds',folds),('paired',pairs),('gene_intervals',genes)]:
        pd.DataFrame(data).to_csv(OUT/(name+'.csv'), index=False, float_format='%.12g')
    print(pd.DataFrame(pairs).query(
        "reference=='mag' and metric in ['contrast','centered_pearson']").to_string(index=False))


if __name__=='__main__':
    main()
