"""Offline bench. No interpolation between biological and simulation time units."""
import sys, os, hashlib, urllib.request, csv, json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'.deps')
import numpy as np
import pandas as pd

out=Path('results')
out.mkdir(exist_ok=True)
Path('data').mkdir(exist_ok=True)
sources={
'A':('Functional_and_Structural_Networks/ddd8bb190b9d5de8d985917d1920aba384580c7d/ExampleData/experimental/exampleCA.csv',
'adee891351d92e4ebead38050c85778695319ca9fca73daf3d97df0d6fa0bf99',1,(2380,51)),
'B':('Islet_Heterogeneity/976d984ae3fea24e2624b076e771beaed0399736/Examples/Calcium.csv',
'e6e3fed9f0521b9dccad83a03cda5374b00dcf571f78269d022cee5ac5d2ce9a',2,(1956,27))}
def read_ref(k):
    url,digest,skip,dim=sources[k]
    f=Path(__file__).resolve().parent/'data'/Path(url).name
    if not f.exists():
        with urllib.request.urlopen('https://raw.githubusercontent.com/jenniferkbriggs/'+url,timeout=60) as r:
            buf=r.read()
        assert hashlib.sha256(buf).hexdigest()==digest
        f.write_bytes(buf)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
    df=pd.read_csv(f)
    assert df.shape==dim and (np.diff(df.iloc[:,0])>0).all()
    x=df.iloc[:,skip:].to_numpy(float).T
    assert np.isfinite(x).all()
    return x

def normalise(x,trim=0):
    if trim: low,high=np.quantile(x,[trim,1-trim],axis=1,keepdims=True)
    else: low,high=x.min(1,keepdims=True),x.max(1,keepdims=True)
    return np.clip(np.divide(x-low,high-low,out=np.zeros_like(x),where=(high-low)>1e-10),0,1)
def features(x):
    # Equal recording fractions. Retain a full cycle resolution of 20 frames in the model.
    b=x.shape[1]
    if b==120: y=x
    else:
        edges=np.arange(121)*b//120
        y=np.add.reduceat(x,edges[:-1],axis=1)/np.diff(edges)
    corr=np.nan
    ok=np.std(x,axis=1)>1e-10
    if ok.sum()>=2:
        cc=np.corrcoef(x[ok])
        corr=np.median(cc[np.triu_indices(len(cc),1)])
    # Lower empirical quantile, one equal weight for every complete cell trajectory.
    p=(np.arange(1000)+0.5)/1000
    q=np.sort(x,axis=1)[:,np.floor(p*b).astype(int)].mean(0)
    m=dict(N=len(x),duty=float(np.mean(x>=.5)),temporal_sd=float(x.std(1).mean()),
           correlation=float(corr),roughness=float(np.abs(np.diff(y,axis=1)).mean()),
           mean=float(x.mean()))
    return m,q
def main():
    raw={k:read_ref(k) for k in sources}
    traces=np.fromfile(out/'tracks.bin',dtype='<f4')
    index=pd.read_csv(out/'track_index.csv')
    steps=pd.read_csv(out/'steps.csv')
    arms=[]; refrows=[]; allq={}; extra=[]
    late_refs={k:features(normalise(x[:,x.shape[1]//2:]))[1] for k,x in raw.items()}
    for trim in [0,.05]:
        refs={}
        for k,x in raw.items():
            refs[k]=features(normalise(x,trim))
            refrows.append(dict(record=k,trim=trim,**refs[k][0]))
            if not trim: allq[k]=refs[k][1]
        for row in index.itertuples(index=False):
            v=traces[row.offset:row.offset+row.tracks*row.ticks].reshape(row.tracks,row.ticks).astype(float)
            m,q=features(normalise(v,trim))
            st=steps[(steps.seed==row.seed)&(steps.arm==row.arm)]
            assert len(st)==120
            # Person-time at risk uses pre-event live counts on the simulation clock.
            r=dict(arm=row.arm,seed=row.seed,trim=trim,**m,
                   mean_energy=st.energy.mean(),speed=st.speed.mean(),activity_sd=st.dispersion.mean(),
                   birth_rate=1000*st.births.max()/(st.risk.sum()*.2),death_rate=1000*st.deaths.max()/(st.risk.sum()*.2),
                   input_area=st.input.sum()*.2,raw_span=np.ptp(v,axis=1).mean())
            if not trim and row.seed==41386: allq[row.arm]=q
            for k,(ref,rq) in refs.items():
                r['D_'+k]=np.mean(np.abs(q-rq))
                if not trim:
                    cert=(2*np.minimum(q,rq)-q).mean()
                    assert np.isclose(cert,rq.mean()-r['D_'+k])
                    end=normalise(v[:,60:])
                    tail=np.sort(end,axis=1)[:,np.floor((np.arange(1000)+.5)*.06).astype(int)].mean(0)
                    extra.append(dict(arm=row.arm,seed=row.seed,record=k,certificate=cert,
                                      D_last_half=np.abs(tail-late_refs[k]).mean()))
                for feature in ['duty','temporal_sd','correlation','roughness']:
                    r[feature+'_'+k]=abs(m[feature]-ref[feature])
            arms.append(r)
    rows=pd.DataFrame(arms)
    pd.DataFrame(extra).to_csv(out/'sensitivity.csv',index=False)
    rows.to_csv(out/'by_seed.csv',index=False)
    pd.DataFrame(refrows).to_csv(out/'reference.csv',index=False)
    pd.DataFrame(allq).to_csv(out/'quantiles.csv',index=False)
    summary=rows.groupby(['trim','arm'],sort=False).median(numeric_only=True).drop(columns='seed')
    summary.to_csv(out/'arm_medians.csv')
    pairs=[]
    for trim in [0,.05]:
        for k in sources:
            m=rows[rows.trim==trim].pivot(index='seed',columns='arm',values='D_'+k)
            for arm in m.columns.drop('Gaussian'):
                delta=m[arm]-m.Gaussian
                pairs.append(dict(record=k,trim=trim,control=arm,median_delta=delta.median(),
                            minimum=delta.min(),maximum=delta.max(),wins=(delta>0).sum(),
                            percent=(100*delta/m[arm]).median()))
    pd.DataFrame(pairs).to_csv(out/'contrasts.csv',index=False)
    print(pd.DataFrame(refrows).round(4).to_string(index=False))
    print(summary.loc[0,['D_A','D_B','duty','temporal_sd','roughness','correlation','mean_energy','speed','birth_rate','death_rate','N']].round(5))
    print(pd.DataFrame(pairs)[:10].round(5).to_string(index=False))
    print(summary.loc[.05,['D_A','D_B']].round(5))
if __name__=='__main__':main()
