"""Real HMS screen. Generalized MagCell.field, NOT the native spatial velocity assay.
Fixed features, no post-treatment test input. Nine registered rank bins per curve.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'cache/magcell'))
from magcell.model import field
lab=root/'wave/results'
lab.mkdir(exist_ok=True,parents=True)
df=pd.read_csv(root/'cache/screen.csv.gz',keep_default_na=False)
assert (len(df),df.drug.nunique(),df.cell.nunique())==(5300,104,71)
def matrix(v):
    return df[[v+str(i) for i in range(9)]].to_numpy(float)
dose=np.log10(matrix('dose'))
assert (np.diff(dose,axis=1)>0).all()
Y=np.stack([matrix('GR'),matrix('count')],axis=2)
# For each curve: only predeclared metadata and dose locations enter the query.
# A mismatch in field h multiplies the Gaussian weight by exp(-beta_h).
blocks=[]
for key,beta in zip(['cell','drug','subtype','clinical','target','class'],[4,4,1,1,2,1]):
    block=pd.get_dummies(df[key],dtype=float)
    block=block.drop(columns=['?','Unknown','-'],errors='ignore')
    blocks.append(np.sqrt(beta)*block.to_numpy())
X=np.column_stack(blocks+[dose[:,0]/2,dose[:,-1]/2])
# Independent predictor: a joint ridge readout of complex Fourier coefficients.
# No reference-field averaging in this arm. Same annotations and assay descriptors.
Zreg=np.column_stack([np.ones(len(X)),X])
def regress(it,iq):
    x=Zreg[it];q=Zreg[iq]
    T=Y[it].reshape(len(it),-1)
    pen=np.eye(x.shape[1]);pen[0,0]=0
    b=x.T@T;A=x.T@x
    direct=(q@np.linalg.solve(A+10*pen,b)).reshape(-1,9,2)
    F=np.fft.rfft(b.reshape(len(b),9,2),axis=1)
    wave=np.empty((len(q),5,2),dtype=complex)
    for k in range(5):
        wave[:,k]=q@np.linalg.solve(A+10*(1+k*k)*pen,F[:,k])
    return direct,np.fft.irfft(wave,n=9,axis=1)
# Verify the kernel and normalized 2-vector readout against the exact upstream function.
_,ref,W=field(X[:100],Y[:100,0],ell=1.)
def kernel(a,b):
    d=(a*a).sum(axis=1)[:,None]+(b*b).sum(axis=1)[None,:]-2*a@b.T
    return np.exp(-np.maximum(d,0)/2)
K=kernel(X[:100],X[:100]);np.fill_diagonal(K,0)
assert np.allclose(K,W) and np.allclose((K@Y[:100,0])/(K.sum(1,keepdims=True)+1e-12),ref)
# Absolute log-dose registration. A fixed grid spans -6 to 5 log10 micromolar.
# Only training rows enter each prediction, endpoints are held constant outside the range.
grid=np.linspace(-6,5,111)
aligned=np.array([[np.interp(grid,dose[i],y) for y in Y[i].T] for i in range(len(Y))])
def select(x,di):
    return np.stack([np.column_stack([np.interp(d,grid,v) for v in y]) for d,y in zip(di,x)])
def field_pred(w,train):
    return (w@train.reshape(len(train),-1)).reshape(len(w),*train.shape[1:])
def smooth(v,cut):
    even=np.concatenate([v,v[:,:,-2:0:-1]],axis=2)
    Z=np.fft.rfft(even,axis=2)
    Z[:,:,cut+1:]=0
    return np.fft.irfft(Z,n=even.shape[2],axis=2)[:,:,:len(grid)]
def folds(values,seed=614):
    groups=sorted(set(values))
    idx=np.random.default_rng(seed).permutation(len(groups))%5
    return np.array([idx[groups.index(x)] for x in values])
drug_f,cell_f=folds(df.drug),folds(df.cell)
scores=[]; predictions=[];pairs=[]
def run(protocol,groups,axis):
    maps=['mean','field','wave_exact','wave_low','aligned','wave_aligned','ridge','spectral_ridge']
    pred={name:np.full_like(Y,np.nan) for name in maps}
    seen=np.zeros(len(df),int)
    for f,(i,j) in enumerate(groups):
        tr=np.ones(len(Y),bool);te=tr.copy()
        for key,idx,a in [('drug',i,drug_f),('cell',j,cell_f)]:
            if idx is None:continue
            tr &= a!=idx
            te &= a==idx
        it=np.flatnonzero(tr);iq=np.flatnonzero(te)
        if i is not None:assert not set(df.drug[it])&set(df.drug[iq])
        if j is not None:assert not set(df.cell[it])&set(df.cell[iq])
        seen[iq]+=1
        pred['ridge'][iq],pred['spectral_ridge'][iq]=regress(it,iq)
        for q in np.array_split(iq,max(1,int(np.ceil(len(iq)/300)))):
            if len(q)==0:continue
            w=kernel(X[q],X[it])
            w/=w.sum(1,keepdims=True)+1e-12
            pred['mean'][q]=Y[it].mean(axis=0)
            pred['field'][q]=field_pred(w,Y[it])
            Z=field_pred(w,np.fft.rfft(Y[it],axis=1))
            pred['wave_exact'][q]=np.fft.irfft(Z,n=9,axis=1)
            Z[:,3:]=0
            pred['wave_low'][q]=np.fft.irfft(Z,n=9,axis=1)
            A=field_pred(w,aligned[it])
            pred['aligned'][q]=select(A,dose[q])
            pred['wave_aligned'][q]=select(smooth(A,12),dose[q])
    assert np.all(seen==1)
    for v in pred.values():assert np.isfinite(v).all()
    err=np.max(abs(pred['wave_exact']-pred['field']))
    assert err<1e-10
    print(protocol,'max delta field vs full spectrum',err,flush=True)
    for pos,ep in enumerate(['GR','RelativeCount']):
        truth=Y[:,:,pos]
        bygroup={}
        for name,v in pred.items():
            delta=v[:,:,pos]-truth
            mse=(delta**2).mean(1)
            t=pd.DataFrame(dict(group=df[axis],mse=mse))
            bygroup[name]=np.sqrt(t.groupby('group').mse.mean())
            scores.append(dict(task=protocol,endpoint=ep,model=name,n=len(Y),groups=len(bygroup[name]),
                rmse=np.sqrt(mse.mean()),mae=abs(delta).mean(),macro=bygroup[name].mean(),
                max_eq_gap=err))
        B=pd.DataFrame(bygroup)
        B.index.name='heldout'
        predictions.append(B.reset_index().assign(task=protocol,endpoint=ep))
        for u,v in [('wave_low','field'),('aligned','field'),('wave_aligned','aligned'),('wave_aligned','field'),
                    ('spectral_ridge','field'),('spectral_ridge','ridge'),('ridge','field')]:
            diff=(B[u]-B[v]).to_numpy()
            boot=np.random.default_rng(616).choice(diff,(5000,len(diff))).mean(1)
            pairs.append(dict(task=protocol,endpoint=ep,model=u,reference=v,delta=diff.mean(),
                lower=np.percentile(boot,2.5),upper=np.percentile(boot,97.5),wins=(diff<0).sum(),groups=len(diff)))
    # No concentrations or temporal waveforms are inferred. Rank order is increasing dose.
    np.savez_compressed(lab/(protocol+'.npz'),observed=Y,dose_log10=dose,drug_fold=drug_f,
                        cell_fold=cell_f,**pred)
if __name__=='__main__':
    run('drug',[(i,None) for i in range(5)],'drug')
    run('line',[(None,j) for j in range(5)],'cell')
    run('both',[(i,j) for i in range(5) for j in range(5)],'drug')
    S=pd.DataFrame(scores)
    S.to_csv(lab/'drug_scores.csv',index=False)
    pd.DataFrame(pairs).to_csv(lab/'drug_paired.csv',index=False)
    pd.concat(predictions).to_csv(lab/'drug_groups.csv',index=False)
    df[['cell','drug']].assign(drug_fold=drug_f,cell_fold=cell_f).to_csv(lab/'profile_index.csv',index=False)
    print(S[S.endpoint=='GR'].pivot(index='model',columns='task',values='macro'))
