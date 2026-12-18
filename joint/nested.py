"""Train-only field gain selection. This is a secondary analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
from transfer import df,Y,folds,splits,models,predict,out,effects

def inner_predict(it,name,seed,rng):
    # Two disjoint folds per active axis. Every training row is predicted once.
    # Construct groups on the outer training set alone.
    def halves(series):
        keys=sorted(set(series))
        z=np.random.default_rng(seed+273).permutation(len(keys))%2
        return np.array([z[keys.index(k)] for k in series])
    drugs=halves(df.drug[it]);cells=halves(df.cell[it])
    v=np.full((len(it),len(models),9,2),np.nan)
    seen=np.zeros(len(it),int)
    for a in ([None] if name=='line' else [0,1]):
        for b in ([None] if name=='drug' else [0,1]):
            train=np.ones(len(it),bool);valid=train.copy()
            for f,k in ((a,drugs),(b,cells)):
                if f is not None:
                    train&=k!=f;valid&=k==f
            assert not (train&valid).any()
            tr,te=it[train],it[valid]
            if a is not None:assert not set(df.drug[tr])&set(df.drug[te])
            if b is not None:assert not set(df.cell[tr])&set(df.cell[te])
            v[valid]=predict(tr,te,rng)
            seen[valid]+=1
    assert np.all(seen==1) and np.isfinite(v).all()
    base=v[:,models.index('spectral_ridge')]
    corr=v[:,models.index('full_residual')]-base
    # Minimize inner squared error separately by endpoint, bounded on [0,1].
    numer=((Y[it]-base)*corr).sum((0,1))
    return np.clip(numer/np.maximum((corr*corr).sum((0,1)),1e-15),0,1)

def main():
    rng=np.random.default_rng(7051)
    scores=[];gains=[];details=[]
    for name in ('drug','line','both'):
        g=pd.factorize(df.cell if name=='line' else df.drug)[0]
        for seed in range(614,619):
            yh=np.full_like(Y,np.nan);seen=np.zeros(len(Y),int)
            for fid,(it,iq) in enumerate(splits(name,seed)):
                beta=inner_predict(it,name,seed,rng)
                fp=predict(it,iq,rng)
                base=fp[:,models.index('spectral_ridge')]
                yh[iq]=base+beta*(fp[:,models.index('full_residual')]-base)
                seen[iq]+=1
                gains.append(dict(seed=seed,task=name,fold=fid,GR=beta[0],count=beta[1],n=len(iq)))
            assert np.isfinite(yh).all() and np.all(seen==1)
            for j,label in enumerate(['GR','count']):
                e=((yh[:,:,j]-Y[:,:,j])**2).mean(1)
                risk=np.sqrt(pd.Series(e).groupby(g).mean())
                scores.append(dict(task=name,seed=seed,endpoint=label,macro=risk.mean(),micro=np.sqrt(e.mean())))
                if seed==614:
                    details.append(pd.DataFrame(dict(task=name,endpoint=label,group=np.arange(len(risk)),rmse=risk)))
            print('finished',name,seed,flush=True)
    pd.DataFrame(gains).to_csv(out/'gains.csv',index=False)
    pd.concat(details).to_csv(out/'nested_groups.csv',index=False)
    S=pd.DataFrame(scores);S.to_csv(out/'nested.csv',index=False)
    print(S.groupby(['task','endpoint']).macro.mean())
    print(pd.DataFrame(gains).groupby('task').GR.describe().to_string())
if __name__=='__main__':main()
