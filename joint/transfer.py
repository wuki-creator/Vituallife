"""Grouped drug/line transfer with a residual field. No tuning on test outcomes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'wave'))
from drug import df,X,Y,Zreg,folds,kernel
out=base/'joint/results';out.mkdir(exist_ok=True,parents=True)
lab=base/'wave/results'
models=['ridge','spectral_ridge','field','half_mix','joint','direct_field','full_residual','random_field']
tasks=['drug','line','both']

def predict(it,iq,rng):
    # Arrays have shape N x 9 dose ranks x 2 outputs.
    # Estimate ordinary and frequency-penalized ridge on outer training rows.
    x=Zreg[it];q=Zreg[iq];A=x.T@x
    b=x.T@Y[it].reshape(len(it),18)
    R=np.eye(x.shape[1]);R[0,0]=0.
    ordinary=np.linalg.solve(A+10*R,b)
    U=np.fft.rfft(b.reshape(len(b),9,2),axis=1)
    for k in range(5):
        U[:,k]=np.linalg.solve(A+10*(1+k*k)*R,U[:,k])
    spectral=np.fft.irfft(U,n=9,axis=1).reshape(len(b),18)
    truth=Y[it].reshape(len(it),18)
    residue=truth-x@spectral
    # Field weights depend on descriptors only. All donor responses are from
    # outer-training rows, including the shuffled-donor negative control.
    donors=np.column_stack([truth,residue,truth-x@ordinary,residue[rng.permutation(len(it))]])
    pred=[]
    for start in range(0,len(q),256):
        w=kernel(X[iq[start:start+256]],X[it])
        w/=w.sum(axis=1,keepdims=True)+1e-12
        pred.append(w@donors)
    F,C,C0,Cp=np.split(np.vstack(pred),4,axis=1)
    p=q@ordinary;z=q@spectral
    return np.stack([p,z,F,.5*(z+F),z+.5*C,p+.5*C0,z+C,z+.5*Cp],axis=1).reshape(len(iq),len(models),9,2)

def splits(name,seed):
    dg=folds(df.drug,seed);cl=folds(df.cell,seed)
    for a in (range(5) if name!='line' else [None]):
        for b in (range(5) if name!='drug' else [None]):
            tr=np.ones(len(df),bool);te=tr.copy()
            for v,g in ((a,dg),(b,cl)):
                if v is not None:tr&=g!=v;te&=g==v
            it,iq=np.flatnonzero(tr),np.flatnonzero(te)
            assert not np.intersect1d(it,iq).size
            if a is not None:assert not set(df.drug[it])&set(df.drug[iq])
            if b is not None:assert not set(df.cell[it])&set(df.cell[iq])
            yield it,iq

def effects(err,name,ep,seed):
    # The double-cold task samples both axes, preserving sparse observation masks.
    rng=np.random.default_rng(seed)
    i=pd.factorize(df.cell if name=='line' else df.drug)[0]
    j=pd.factorize(df.cell)[0] if name=='both' else np.zeros(len(df),int)
    n=np.zeros((max(i)+1,max(j)+1));np.add.at(n,(i,j),1)
    r=rng.multinomial(len(n),np.ones(len(n))/len(n),5000).T
    c=rng.multinomial(n.shape[1],np.ones(n.shape[1])/n.shape[1],5000).T
    h=n@c;mass=r*(h>0)
    boots={};macro={}
    for k,m in enumerate(models):
        s=np.zeros_like(n);np.add.at(s,(i,j),err[:,k])
        boots[m]=(mass*np.sqrt(s@c/np.maximum(h,1))).sum(0)/mass.sum(0)
        macro[m]=np.sqrt(s.sum(1)/n.sum(1))
    for ref in models:
        if ref=='joint':continue
        v=macro['joint']-macro[ref];ci=np.percentile(boots['joint']-boots[ref],[2.5,97.5])
        yield dict(task=name,endpoint=ep,reference=ref,delta=v.mean(),lo=ci[0],hi=ci[1],
                   wins=(v<0).sum(),n=len(v))

def main():
    scores=[];cis=[];groups=[];averages=[]
    prev=pd.read_csv(lab/'repeat.csv')
    for name in tasks:
        g=pd.factorize(df.cell if name=='line' else df.drug)[0]
        rng=np.random.default_rng(11883)
        per_seed=[]
        for seed in range(614,619):
            v=np.full((len(df),len(models),9,2),np.nan)
            seen=np.zeros(len(df),int)
            for it,iq in splits(name,seed):
                v[iq]=predict(it,iq,rng)
                seen[iq]+=1
            assert np.isfinite(v).all() and np.all(seen==1)
            if seed==614:
                np.savez_compressed(out/(name+'_forecast.npz'),models=models,predicted=v.astype('float32'))
            err=((v-Y[:,None])**2).mean(axis=2)
            per_seed.append(err)
            for pos,ep in enumerate(['GR','count']):
                rms=np.sqrt(pd.DataFrame(err[:,:,pos],columns=models).groupby(g).mean())
                if seed==614:
                    cis.extend(effects(err[:,:,pos],name,ep,seed))
                    groups.append(rms.reset_index().assign(task=name,endpoint=ep))
                for m in models:
                    x=rms[m].mean()
                    if m in models[:3]:
                        original=prev[(prev.task==name)&(prev.model==m)&(prev.seed==seed)&(prev.endpoint==ep)].macro.item()
                        assert abs(original-x)<1e-9,(m,x,original)
                    scores.append(dict(seed=seed,task=name,endpoint=ep,model=m,macro=x,
                                       micro=np.sqrt(err[:,models.index(m),pos].mean())))
            print(name,seed,flush=True)
        # Averaged per-group RMSE over the five assignments, without pooling
        # independent assignments as new experimental units.
        for pos,ep in enumerate(['GR','count']):
            z=np.mean([np.sqrt(pd.DataFrame(a[:,:,pos],columns=models).groupby(g).mean()).values
                       for a in per_seed],axis=0)
            averages.append(pd.DataFrame(z,columns=models).assign(task=name,endpoint=ep))
    S=pd.DataFrame(scores)
    for f,t in [('transfer',S),('paired',pd.DataFrame(cis)),('primary_groups',pd.concat(groups)),
                ('average_groups',pd.concat(averages))]:t.to_csv(out/(f+'.csv'),index=False)
    print(S[S.endpoint=='GR'].groupby(['task','model']).macro.mean().unstack(0))
    print(pd.DataFrame(cis).query("endpoint=='GR' and reference in ['spectral_ridge','ridge','field']").to_string(index=False))
if __name__=='__main__':main()
