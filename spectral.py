"""DFT of exact discretized input and responses. Frequencies are cycles / model tick."""
import os,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from forecast import read_ref
out=Path('results')
def spectrum(x,k):
    x=np.asarray(x);y=x-x.mean()
    X=np.fft.rfft(y)
    p=np.abs(X)**2
    p[1:-1]*=2;p[0]=0
    assert len(x)%2==0
    assert np.isclose(p.sum()/len(x)**2,np.var(x),atol=1e-12)
    fractions=p/p.sum() if p.sum()>1.e-20 else np.zeros_like(p)
    return X,fractions
def curve(v):
    a=np.asarray(v);m=a.min();r=np.ptp(a)
    n=(a-m)/r if r>1e-10 else np.zeros_like(a)
    return np.sort(n)[(((np.arange(1000)+.5)/1000)*len(a)).astype(int)]
def main():
    d=pd.read_csv(out/'dynamics.csv')
    assert len(d)==6*16*120+3*7*8*240
    refs={k:curve(read_ref(k).mean(0)) for k in 'AB'}
    rows=[];fit=[];power=[]
    for (arm,seed,T,w),b in d.groupby(['arm','seed','period','width']):
        if arm!='Sweep':
            q=curve(b.activity)
            fit.append(dict(arm=arm,seed=seed,**{k:np.abs(q-r).mean() for k,r in refs.items()}))
            continue
        tail=b.iloc[-5*T:]
        X,p=spectrum(tail.u,5)
        a,pa=spectrum(tail.activity,5)
        r,pr=spectrum(tail.aspect,5)
        z,pz=spectrum(tail.area,5)
        lag=lambda s:float(-np.angle(s[5]*np.conj(X[5]))/(2*np.pi))
        rows.append(dict(period=T,width=w,seed=seed,dose=b.u.mean(),harmonic=1-p[5],
                         peak=b.u.max(),area_range=np.ptp(tail.area),aspect_range=np.ptp(tail.aspect),
                         activity_range=np.ptp(tail.activity),area_lag=lag(z),activity_lag=lag(a),aspect_lag=lag(r),
                         speed=tail.speed.mean(),activity_H=1-pa[5],aspect_H=1-pr[5]))
        for m in range(1,T//2+1):
            power.append([T,w,seed,m,p[m*5],pa[m*5],pr[m*5],pz[m*5]])
    table=pd.DataFrame(rows);table.to_csv(out/'sweep.csv',index=False)
    pd.DataFrame(power,columns='period width seed harmonic input activity aspect area'.split()).to_csv(out/'spectrum.csv',index=False)
    pd.DataFrame(fit).to_csv(out/'population_distance.csv',index=False)
    effects=[]
    for (T,seed),df in table.groupby(['period','seed']):
        for y in ['aspect_range','area_range','speed','activity_range','area_lag']:
            effects.append([T,seed,y,spearmanr(df.harmonic,df[y]).statistic])
    ef=pd.DataFrame(effects,columns=['period','seed','outcome','rho'])
    ef.to_csv(out/'rank_association.csv',index=False)
    print(ef.groupby(['period','outcome']).rho.median().unstack().round(3))
    print(table[table.period==20].groupby('width')[['harmonic','aspect_range','area_range','activity_range','area_lag']].median().round(5))
    print(pd.DataFrame(fit).groupby('arm')[['A','B']].median().round(5))
    print(table.dose.min(),table.dose.max())
if __name__=='__main__':main()
