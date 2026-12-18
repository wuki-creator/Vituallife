"""A conditional branching hypothesis, not a fitted fate classifier."""
from pathlib import Path
import numpy as np
import pandas as pd

lab=Path(__file__).resolve().parent/'results'
# Channel order in the input: sustained, isolated, load, memory.
with np.load(lab/'phenotype.npz') as d:
    actions=d['actions']
    tokens=d['tensor'][:,:,:,::4,:2].astype(float)
assert tokens.shape==(5,8,128,60,2)
assert np.all(tokens<=[3,2])
D,P=np.moveaxis(tokens,-1,0)
output=[]
for denominator in [10,20,40]:
    a,b=D/denominator,P/denominator
    q=1-a-b
    assert (q>=0).all() and np.allclose(q+a+b,1)
    # Each initially distinct precursor indexes one lineage. Probabilities
    # are shared by all cycling descendants within that lineage for the block.
    rnd=np.random.default_rng(913)
    shape=tuple(a.shape[:-1])
    U=np.ones(shape);C=np.zeros(shape);V=np.zeros(shape)
    u=np.ones(shape,dtype=int);c=np.zeros(shape,dtype=int);v=np.zeros(shape,dtype=int)
    all_windows=[]
    for t in range(60):
        p=a[...,t];r=b[...,t]
        # Non-overlapping four-step decisions. Fully silent blocks are inert.
        nc=U*p;nv=U*r
        C=C+nc;V=V+nv;U=U-nc+nv
        diff=rnd.binomial(u,p)
        birth=rnd.binomial(u-diff,r/(1-p))
        c=c+diff;v=v+birth;u=u-diff+birth
        assert (u>=0).all() and np.array_equal(u+c,1+v)
        assert np.allclose(U+C,1+V)
        all_windows.append(np.stack((U,C,V,u,c,v),axis=-1))
    S=np.stack(all_windows,axis=-2)
    if denominator==20:
        np.savez_compressed(lab/'lineages.npz',tensor=S,actions=actions,
            channels=['E_precursor','E_committed','E_divisions','precursor','committed','divisions'])
    for j,name in enumerate(actions):
        for s in range(8):
            result=S[j,s,:,-1].sum(axis=0)
            output.append(dict(denominator=denominator,action=name,seed=s+41386,
                **dict(zip(['U','C','V','simU','simC','simV'],result))))
    assert np.allclose(S[:,:,:,1:,1]-S[:,:,:,:-1,1], (S[:,:,:,:-1,0]*a[:,:,:,1:]))
    assert (np.diff(S[...,4],axis=-1)>=0).all()
R=pd.DataFrame(output)
R.to_csv(lab/'commitment.csv',index=False)
print(R.query('denominator==20').groupby('action')[['U','C','V','simU','simC','simV']].mean().round(3).to_string())
print(R.groupby(['denominator','action'])[['C','V']].mean().round(3).to_string())
