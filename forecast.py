"""No measured Gaussian exposures in these records. Test predictive kernels, not causality."""
from pathlib import Path
import numpy as np
import pandas as pd
from collections import defaultdict
import os,sys
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,str(Path('legacy').resolve()))
from analyse import read_ref
os.chdir(Path(__file__).resolve().parent)
out=Path("results")
out.mkdir(exist_ok=True)
def kernels():
    t=np.arange(9)
    for w in (1,2,4):
        for name,shape in [('Gaussian',np.exp(-.5*(t/w)**2)),('Box',(t<=w).astype(float)),
                           ('Exponential',np.exp(-t/w)),('Cosine',.5+.5*np.cos(np.pi*np.minimum(1,t/(2*w))))]:
            yield name,w,shape/shape.sum()
def causal(x,h):
    n=1<<(len(x)+len(h)-2).bit_length()
    z=np.fft.irfft(np.fft.rfft(x,n)*np.fft.rfft(h,n),n)[:len(x)]
    np.testing.assert_allclose(z,np.convolve(x,h)[:len(x)],atol=1e-9,rtol=1e-9)
    return z
def design(x,y):
    # predict change at i+1. Only rows 0..i may be used.
    assert len(x)==len(y)
    features=[np.ones(len(y)),y,x]+[causal(x,h) for _,_,h in kernels()]
    return np.column_stack([np.roll(y,-1)]+features)[8:-1]
def score(train,test,dataset,fold,endpoint):
    candidates={'AR+current':[None]}
    for q,(name,w,h) in enumerate(kernels(),4):candidates.setdefault(name,[]).append((q,w))
    for arm,options in candidates.items():
        fits=[]
        for cand in options:
            ix=[1,2,3]+([cand[0]] if cand else [])
            coeff=np.linalg.lstsq(train[:,ix],train[:,0],rcond=None)[0]
            pred=train[:,ix]@coeff
            fits.append((np.mean((pred-train[:,0])**2),cand,ix,coeff))
        err,cand,ix,coeff=min(fits,key=lambda j:j[0])
        y=test[:,0];pred=test[:,ix]@coeff
        mse=np.mean((pred-y)**2)
        if arm=='AR+current': null=mse
        yield dict(dataset=dataset,heldout=fold,endpoint=endpoint,kernel=arm,scale=cand[1] if cand else 0,
                   train=len(train),test=len(test),rmse=np.sqrt(mse),mae=np.abs(y-pred).mean(),
                   gain=100*(1-np.sqrt(mse/null)),coef=coeff[-1] if cand else 0)
def main():
    tab=pd.read_csv('cache/trajectories.csv')
    output=[];stats=[]; examples=[]
    for ds,d in tab.groupby('set'):
        folds=defaultdict(list)
        for (mov,tid),group in d.groupby(['movie','id']):
            group=group.sort_values('frame')
            for _,g in group.groupby((group.frame.diff()!=1).cumsum()):
                if len(g)<16: continue
                speed=np.hypot(np.diff(g.x),np.diff(g.y))
                for e,z in [('Area',np.log(g.area)),('Eccentricity',g.ecc)]:
                    folds[(mov,e)].append(design(speed,np.abs(np.diff(z))))
                stats.append([ds,mov,tid,g.frame.min(),len(g)])
                if not any(a[0]==ds and a[1]==mov for a in examples):
                    examples.extend([[ds,mov,tid,row.frame,row.area,row.ecc] for row in g.itertuples()])
        for mov in [1,2]:
            for e in ['Area','Eccentricity']:
                train=np.vstack(folds[(3-mov,e)]);test=np.vstack(folds[(mov,e)])
                output.extend(score(train,test,ds,mov,e))
    pd.DataFrame(stats,columns='dataset movie id start length'.split()).to_csv(out/'segments.csv',index=False)
    pd.DataFrame(examples,columns='dataset movie id frame area ecc'.split()).to_csv(out/'examples.csv',index=False)
    for label in 'AB':
        data=read_ref(label)
        a,b=np.split(data,2,axis=1)
        # Separate history buffers on either side of the time split. No full-record rescaling.
        def block(u):return np.vstack([design(x[1:],np.diff(x)) for x in u])
        output.extend(score(block(a),block(b),'Islet '+label,'late','Calcium'))
    df=pd.DataFrame(output)
    df.to_csv(out/'forecast.csv',index=False)
    tbl=df.groupby(['dataset','endpoint','kernel']).gain.mean().unstack()
    tbl.to_csv(out/'forecast_means.csv')
    print(tbl.round(3).to_string())
    print(pd.read_csv(out/'segments.csv').groupby('dataset').length.agg(['count','sum']))
    print('Gaussian wins / all tests',sum(df.loc[df.groupby(['dataset','endpoint','heldout']).rmse.idxmin()].kernel=='Gaussian'),len(df)//5)
if __name__=='__main__':main()
