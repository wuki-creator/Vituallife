"""Observed dose contrasts and repeat grouped splits; run after drug.py."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
lab=root/'wave/results'
df=pd.read_csv(root/'cache/screen.csv.gz',keep_default_na=False)
ix=pd.read_csv(lab/'profile_index.csv',keep_default_na=False)
assert (ix[['cell','drug']]==df[['cell','drug']]).all().all()
out=[];boots=[]
for y in ['GR','count']:
    diff=df[y+'8']-df[y+'0']
    d=pd.DataFrame(dict(drug=df.drug,cell=df.cell,d=diff))
    out.append(dict(endpoint=y,profiles=len(d),decreased=int((diff<0).sum()),
                    median=float(diff.median()),q25=diff.quantile(.25),q75=diff.quantile(.75),
                    drugs_lower=int((d.groupby('drug').d.median()<0).sum())))
pd.DataFrame(out).to_csv(lab/'dose_contrast.csv',index=False)
print(out)
# Paired two-way cluster resampling. Each sampled drug and cell contributes
# multiplicatively. Average per-drug RMSE over sampled drugs. No refitting.
with np.load(lab/'both.npz') as y:
    i=pd.factorize(df.drug)[0];j=pd.factorize(df.cell)[0]
    N=np.zeros((i.max()+1,j.max()+1))
    np.add.at(N,(i,j),1)
    rng=np.random.default_rng(5177)
    D=rng.multinomial(len(N),np.full(len(N),1/len(N)),size=5000).T
    C=rng.multinomial(N.shape[1],np.full(N.shape[1],1/N.shape[1]),size=5000).T
    weights=(N@C>0)*D
    for pos,ep in enumerate(['GR','count']):
        def boot(k):
            z=np.zeros_like(N)
            np.add.at(z,(i,j),((y[k][:,:,pos]-y['observed'][:,:,pos])**2).mean(1))
            return (weights*np.sqrt(z@C/np.maximum(N@C,1))).sum(0)/weights.sum(0)
        delta=boot('spectral_ridge')-boot('field')
        boots.append(dict(endpoint=ep,lower=np.quantile(delta,.025),upper=np.quantile(delta,.975)))
pd.DataFrame(boots).to_csv(lab/'crossed.csv',index=False)
print(boots)
# Repeat with four more fold assignments. Same fixed regularization.
# Load exactly the shared feature definitions, without replaying main runs.
sys.path.insert(0,str(root/'wave'))
from drug import X,regress,kernel,field_pred,Y,folds
rows=[]
for seed in [614,615,616,617,618]:
    for name,key in [('drug','drug'),('line','cell'),('both','drug')]:
        fd=folds(df.drug,seed);fc=folds(df.cell,seed)
        v={k:np.full_like(Y,np.nan) for k in ['field','ridge','spectral_ridge']}
        for a in (range(5) if name!='line' else [None]):
            for b in (range(5) if name!='drug' else [None]):
                tr=np.ones(len(Y),bool);te=tr.copy()
                if a is not None:tr &= fd!=a;te &= fd==a
                if b is not None:tr &= fc!=b;te &= fc==b
                it,iq=np.flatnonzero(tr),np.flatnonzero(te)
                v['ridge'][iq],v['spectral_ridge'][iq]=regress(it,iq)
                for q in np.array_split(iq,max(1,int(np.ceil(len(iq)/300)))):
                    W=kernel(X[q],X[it]);W/=W.sum(1,keepdims=True)+1e-12
                    v['field'][q]=field_pred(W,Y[it])
        for model,p in v.items():
            assert np.isfinite(p).all()
            if seed==614:
                with np.load(lab/(name+'.npz')) as y:
                    assert np.allclose(p,y[model])
            for pos,ep in enumerate(['GR','count']):
                g=pd.DataFrame(dict(id=df[key],mse=((p[:,:,pos]-Y[:,:,pos])**2).mean(1)))
                rows.append(dict(seed=seed,task=name,model=model,endpoint=ep,macro=np.sqrt(g.groupby('id').mse.mean()).mean()))
    print('finished',seed,flush=True)
r=pd.DataFrame(rows)
r.to_csv(lab/'repeat.csv',index=False)
print(r[r.endpoint=='GR'].pivot(index=['seed','task'],columns='model',values='macro').round(5))
