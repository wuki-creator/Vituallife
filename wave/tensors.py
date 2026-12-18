"""Toy differentiation readout alongside the unchanged Vituallife birth history."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
lab=root/'wave/results';lab.mkdir(exist_ok=True,parents=True)
df=pd.read_csv(root/'cache/pulses.csv.gz')
p=df.sort_values(['width','seed','tick'])
assert len(p)==7*8*240 and p.groupby(['width','seed']).tick.nunique().eq(240).all()
U=p.u.to_numpy().reshape(7,8,240)
assert np.max(abs(U-U[:,:1]))==0
old=p[['births','deaths','alive','activity','aspect']].to_numpy().reshape(7,8,240,5)
assert np.all(np.diff(old[:,:,:,:2],axis=2)>=0)
# Tick one is already post-step. Wide pulses can cause an event on that tick.
initial=old[:,:,:,2]-old[:,:,:,0]+old[:,:,:,1]
assert np.all(initial==initial[:1,:,:1])
# Paired sensitivity parameters. No parameter learned from the growth screen.
theta=np.random.default_rng(20261218).uniform(.15,.65,(8,128))
def exposure(x):
    # x = shape x seed x time. Cell axis precedes time.
    q=np.round(x[:,:,None,:],6)
    on=(q>=theta[None,:,:,None]).astype(np.int8)
    B=np.lib.stride_tricks.sliding_window_view(on,4,axis=-1)
    b=np.pad(B,[(0,0)]*4+[(1,1)])
    D=(B[...,:-1]*B[...,1:]).sum(-1)
    P=((1-b[...,:-2])*B*(1-b[...,2:])).sum(-1)
    L=B.sum(-1);M=B@np.array([1,2,4,8])
    return np.stack((D,P,L,M),axis=-1).astype('uint8')
def spectrum(x):return np.fft.rfft(x,axis=-1)
def decode(z):return np.fft.irfft(z,n=240,axis=-1)
# Virtual actions on Fourier coefficients. They carry no molecular drug names.
base=U[2:3]
S=spectrum(base)
modes=['untouched','gain_half','duration_wide','two_lobes','reverse_period']
x=np.concatenate([base,decode(.5*S),U[6:7],.5*(base+np.roll(base,8,axis=-1)),
                  base.reshape(1,8,12,20)[:,:,:,::-1].reshape(1,8,240)])
T=exposure(x)
assert np.max(abs(decode(spectrum(x))-x))<1e-12
assert np.array_equal(T,exposure(decode(spectrum(x))))
assert T.shape==(5,8,128,237,4)
rows=[]
for i,name in enumerate(modes):
    for s in range(8):
        z=T[i,s].mean(axis=(0,1))
        rows.append(dict(action=name,seed=41386+s,mean_drive=x[i,s].mean(),D=z[0],P=z[1],load=z[2],
                         memory=z[3],fraction_changed=(T[i,s]!=T[0,s]).any(-1).mean()))
A=pd.DataFrame(rows)
A.to_csv(lab/'virtual.csv',index=False)
np.savez_compressed(lab/'phenotype.npz',actions=modes,trace=x,spectrum=spectrum(x),threshold=theta,
  tensor=T,channels=['sustained_proxy','isolated_proxy','on_count','memory'],
  widths=sorted(p.width.unique()),original=old,original_channels=['births','deaths','alive','activity','aspect'])
b=p[p.tick==240].copy()
b.to_csv(lab/'population.csv',index=False)
pair=b.pivot(index='seed',columns='width',values='births')
print('Width 20% minus 5%, actual cumulative divisions:',(pair[.20]-pair[.05]).tolist())
print('modes',A.groupby('action')[['D','P','load','fraction_changed']].mean())
print('tensor',T.shape,'full-spectrum error',np.max(abs(decode(spectrum(x))-x)))
# Perturbation witnesses, exactly the same rule as the integer formalization.
for h,expected in [([1,1,0,0],[1,0,2,3]),([1,0,1,0],[0,2,2,5]),([0,0,1,1],[1,0,2,12])]:
    assert np.all(exposure(np.tile(h,(1,8,1)))==np.asarray(expected))
