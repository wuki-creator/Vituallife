"""Sensitivity analysis and positive controls, with no external labels inferred."""
from forecast import kernels, design, score, out
import numpy as np
import pandas as pd
import forecast

def ridge(train,test,ds,fold,endpoint):
    # Scaler, intercept and model selection restricted to training movie/early block.
    y=train[:,0]; target=y-y.mean()
    mu=train[:,1:].mean(0)
    scale=train[:,1:].std(0)
    scale[scale<1e-10]=1
    X=(train[:,1:]-mu)/scale
    Xtest=(test[:,1:]-mu)/scale
    group={'AR+current':[(0,[1,2])]}
    for j,(name,w,_) in enumerate(kernels(),3):group.setdefault(name,[]).append((w,[1,2,j]))
    for name,settings in group.items():
        fits=[]
        for w,idx in settings:
            z=X[:,idx]
            b=np.linalg.solve(z.T@z+0.1*len(z)*np.eye(len(idx)),z.T@target)
            fits.append((np.mean((z@b-target)**2)+.1*(b@b),w,idx,b))
        loss,w,idx,b=min(fits,key=lambda t:t[0])
        pred=y.mean()+Xtest[:,idx]@b
        rmse=np.sqrt(((test[:,0]-pred)**2).mean())
        if name=='AR+current':base=rmse
        yield dict(dataset=ds,heldout=fold,endpoint=endpoint,kernel=name,scale=w,gain=100*(1-rmse/base),rmse=rmse)
def main():
    r=[]
    def both(*a):
        r.extend(ridge(*a))
        return score(*a)
    forecast.score=both
    forecast.main()
    t=pd.DataFrame(r);t.to_csv(out/'ridge.csv',index=False)
    print('Ridge Gaussian gains:',t[t.kernel=='Gaussian'].gain.round(2).tolist())
    # Known kernels with a fixed scale of two frames, independent noise and AR term.
    rows=[]
    for seed in range(100):
        rng=np.random.default_rng(72000+seed)
        x=rng.normal(size=512)
        noise=rng.normal(0,.12,size=len(x))
        for name,w,h in kernels():
            if w!=2:continue
            s=np.convolve(x,h)[:len(x)]
            y=np.zeros_like(x)
            for j in range(1,len(x)):y[j]=.3*y[j-1]+s[j-1]+noise[j]
            train=design(x[:256],y[:256]);test=design(x[256:],y[256:])
            fits=list(score(train,test,name,seed,'known'))
            best=min(fits,key=lambda z:z['rmse'])
            rows.append([name,seed,best['kernel'],best['scale']])
    df=pd.DataFrame(rows,columns=['known','seed','winner','scale'])
    df.to_csv(out/'recovery.csv',index=False)
    print(pd.crosstab(df.known,df.winner))
if __name__=='__main__':main()
