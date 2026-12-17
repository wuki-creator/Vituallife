from pathlib import Path
import pandas as pd, numpy as np, json
def build():
    d=pd.read_csv("results/dynamics.csv")
    s=pd.read_csv("results/sweep.csv")
    t=pd.read_csv("results/forecast.csv")
    p=pd.read_csv("results/spectrum.csv")
    records=[]
    for (period,width),b in s.groupby(['period','width']):
        row=b.median()
        q=d[(d.period==period)&(d.width==width)&(d.arm=='Sweep')].groupby("tick")[['u','aspect']].median().tail(period)
        freq=p[(p.period==period)&(p.width==width)].groupby("harmonic").input.median()
        records.append(dict(T=int(period),w=width,H=round(row.harmonic,6),R=round(row.aspect_range,6),
                   u=q.u.round(5).tolist(),aspect=q.aspect.round(6).tolist(),power=freq.round(6).tolist()))
    folds=[]
    for (ds,e),b in t[t.kernel=='Gaussian'].groupby(['dataset','endpoint']):
        folds.append([ds,e,[[round(g,3),int(n)] for g,n in zip(b.gain,b.test)]])
    Path('web/measures.js').write_text('const VLifeData = '+json.dumps(dict(grid=records,folds=folds))+';\n')
    print(t.loc[t.groupby(['dataset','endpoint','heldout']).rmse.idxmin()].query("kernel=='Gaussian'")[['dataset','heldout','endpoint']])
    ef=pd.read_csv("results/rank_association.csv")
    print(ef.groupby('outcome').rho.agg(['min','max']))
    print(t[t.kernel=='Gaussian'].gain.median())
    print(pd.read_csv("results/segments.csv").groupby(['dataset','movie']).length.agg(['count','sum']))
if __name__=='__main__':build()
