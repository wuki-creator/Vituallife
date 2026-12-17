"""Run from the checkout root after 'node extensions/controls.cjs' and 'node sweep.cjs'."""
from pathlib import Path
import csv,os,sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'legacy'))
# Load the original pinned reference reader under a distinct name.
import importlib.util
spec=importlib.util.spec_from_file_location("legacy_analysis",root/"legacy"/"analyse.py")
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
os.chdir(root)
dst=Path("extensions/results")
def stats(group,T=20):
    w=group['u'].to_numpy();x=group.activity.to_numpy()
    a=group.aspect.to_numpy()
    assert len(a)==5*T
    fft=lambda v:np.fft.rfft(v-v.mean())
    X=fft(w);pow=np.abs(X)**2;pow[1:-1]*=2
    assert np.isclose(pow.sum()/len(a)**2,np.var(w))
    return dict(peak=w.max(),dose=w.mean(),harmonic=1-pow[5]/pow.sum(),activity_range=np.ptp(x),
                aspect_range=np.ptp(a),area_range=np.ptp(group.area),aspect_lag=-np.angle(fft(a)[5]*X[5].conj())/(2*np.pi),
                activity_lag=-np.angle(fft(x)[5]*X[5].conj())/(2*np.pi))
def hetero(raw,ds,seed):
    # Correlation with a leave-one-out population mean, one point per complete cell.
    n=len(raw)
    z=raw-raw.mean(1,keepdims=True)
    others=(z.sum(0,keepdims=True)-z)/(n-1)
    corr=(z*others).sum(1)/(np.linalg.norm(z,axis=1)*np.linalg.norm(others,axis=1))
    y=ref.normalise(raw)
    assert np.isfinite(corr).all()
    return pd.DataFrame(dict(group=ds,seed=seed,unit=np.arange(1,n+1),
                        corr=corr,duty=(y>=.5).mean(1),sd=y.std(1)))
def main():
    c=pd.read_csv(dst/'controls.csv');d=pd.read_csv('results/dynamics.csv')
    base=d[(d.period==20)&(d.arm=='Sweep')&(d.tick>140)]
    rows=[]
    for name,df in [('FixedMean',base),('FixedPeak',c[c.arm=='FixedPeak']),('Forward',c[c.arm=='Forward']),('Reverse',c[c.arm=='Reverse'])]:
        for (seed,w),b in df.groupby(['seed','width']):
            rows.append(dict(arm=name,seed=seed,width=w,**stats(b)))
    df=pd.DataFrame(rows);assert len(df)==8*16
    assert df.query("arm=='FixedPeak'").peak.nunique()==1
    assert np.max(np.abs(df.query("arm=='FixedMean'").dose-.105))<.0003
    df.to_csv(dst/'response.csv',index=False)
    fw=c.query("arm=='Forward'").groupby('tick')[['u','activity','aspect']].median()
    bw=c.query("arm=='Reverse'").groupby('tick')[['u','activity','aspect']].median()
    assert np.array_equal(fw.u.to_numpy(),bw.u.to_numpy()[::-1])
    X=np.fft.rfft(fw.u);Y=np.fft.rfft(bw.u)
    np.testing.assert_allclose(np.abs(X)**2,np.abs(Y)**2,atol=1e-10)
    print('Largest power mismatch',np.max(np.abs(np.abs(X)**2-np.abs(Y)**2)))
    print(df.groupby(['arm','width'])[['peak','dose','harmonic','activity_range','aspect_range','aspect_lag']].median().round(5).to_string())
    for v in ['aspect_range','activity_range','aspect_lag']:
        p=df[df.arm.isin(['Reverse','Forward'])].pivot(index='seed',columns='arm',values=v)
        delta=p.Forward-p.Reverse;print(v,delta.min(),delta.median(),delta.max())
    traces=pd.read_csv("cache/v3traces.csv")
    h=[hetero(ref.read_ref(k),'Islet '+k,0) for k in 'AB']
    for seed,g in traces.groupby('seed'):h.append(hetero(g.iloc[:,2:].to_numpy(float),'Model',seed))
    h=pd.concat(h,ignore_index=True)
    h.to_csv(dst/'heterogeneity.csv',index=False)
    print(h.groupby(['group','seed']).agg({'unit':'count','corr':'median','duty':'median','sd':'median'}))
    for gr,g in h.groupby('group'):
        print(gr,'IQR',g.groupby('seed')['corr'].quantile([.25,.75]).unstack().median().values,
                g.groupby('seed')['duty'].quantile([.25,.75]).unstack().median().values)
    print('phase',pd.read_csv('results/sweep.csv').query("period==20").groupby('width')[['activity_lag','aspect_lag']].median())
    print('sensitivity')
    for f in ['forecast','ridge']:
        d=pd.read_csv('results/'+f+'.csv')
        print(f,d[d.kernel=='Gaussian'].gain.gt(0).sum(),d.loc[d.groupby(['dataset','heldout','endpoint']).rmse.idxmin()].kernel.value_counts())
if __name__=='__main__':main()
