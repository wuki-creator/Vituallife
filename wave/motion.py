"""Held-out next-frame morphology. Uses the original MagCell interaction design.
Neighbor sets see present/past masks, never the future visibility of neighbors.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'cache/magcell'))
from magcell.model import MagCell
lab=root/'wave/results';lab.mkdir(exist_ok=True,parents=True)
H=8
a=pd.read_csv(root/'cache/ctc.csv.gz')
Y=[];IDs=[];D=[];W=[];E=[];history=[]
for (ds,mov),v in a.groupby(['set','movie']):
    x={(int(r.frame),int(r.id)):(np.log(r.area),r.ecc,r.x,r.y) for r in v.itertuples()}
    for t,L in v.groupby('frame'):
        cells=[c for c in L.id if all((t-j,c) in x for j in range(H))]
        if not cells:continue
        p=np.array([[x[t-j,c] for j in reversed(range(H))] for c in cells])
        q=p[:,:,:2]
        # Two-dimensional phenotype coordinates with a recent reference for size.
        # Scaling uses only current spatial extent plus the last eight observed masks.
        z=q[:,-1].copy()
        z[:,0]-=q[:,:,0].mean(axis=1)
        z[:,1]-=.70
        X=p[:,-1,2:]
        X=(X-X.mean(axis=0))/max(1.,np.ptp(X,axis=0).max())
        classes=(z[:,1]>=0).astype(int)
        m=MagCell()
        phi=m._features(z,X,classes)
        A=np.zeros((len(cells),2,2))
        for k,(receiver,sender) in enumerate(m.pairs_):
            A[:,:,int(receiver)]=phi[:,k,:]
        # Remove each trajectory's location; the output is a within-track increment.
        u=q-q.mean(axis=1,keepdims=True)
        spec=np.fft.rfft(u,axis=1,norm='ortho')
        assert np.max(abs(np.fft.irfft(spec,n=H,axis=1,norm='ortho')-u))<1e-10
        b=spec[:,1:-1]*np.sqrt(2)
        waves=np.concatenate([b.real,b.imag,spec[:,[-1]].real],axis=1).reshape(len(u),-1)
        power=abs(spec[:,1:]).reshape(len(u),-1)**2
        for j,c in enumerate(cells):
            if (t+1,c) not in x:continue
            Y.append(np.array(x[t+1,c][:2])-q[j,-1])
            IDs.append([ds,int(mov),int(c),int(t)])
            D.append(A[j]);W.append(waves[j]);E.append(power[j]);history.append(u[j].flatten())
Y=np.array(Y);D=np.array(D);W=np.array(W);E=np.array(E);history=np.array(history)
ids=pd.DataFrame(IDs,columns=['dataset','movie','track','frame'])
def design(U):
    # Unconstrained two-channel readout. Equal feature scaling within each block
    # preserves invariance of the full orthogonal transform.
    return (U[:,None,:,None]*np.eye(2)[None,:,None,:]).reshape(len(U),2,-1)
def predict(blocks,tr,te):
    # Scalar block RMS per training example. Fixed ridge 0.01 in mean loss.
    def scale(V):
        return V/max(1e-12,np.sqrt((V[tr]**2).sum()/(2*sum(tr))))
    Z=np.concatenate([scale(v) for v in blocks],axis=2)
    A=Z[tr].reshape(2*sum(tr),-1)
    coef=np.linalg.solve(A.T@A+.01*len(A)*np.eye(A.shape[1]),A.T@Y[tr].flatten())
    return Z[te]@coef
rows=[]
for protocol in ['movie','line']:
    for ds in ids.dataset.unique():
        for m in ([1,2] if protocol=='movie' else [0]):
            if m:
                tr=((ids.dataset==ds)&(ids.movie!=m)).values
                te=((ids.dataset==ds)&(ids.movie==m)).values
            else:
                te=(ids.dataset==ds).values;tr=~te
            assert not (tr&te).any() and tr.sum() and te.sum()
            pred={'static':np.zeros_like(Y[te]),'MagPhi':predict([D],tr,te),
                  'history':predict([design(history)],tr,te),'phase':predict([design(W)],tr,te),
                  'power':predict([design(E)],tr,te),'phase+MagPhi':predict([design(W),D],tr,te)}
            err=np.max(abs(pred['phase']-pred['history']))
            assert err<1e-9
            for method,v in pred.items():
                r=(Y[te]-v)**2
                rows.append(dict(protocol=protocol,dataset=ds,heldout=m,model=method,n=te.sum(),
                    log_area=np.sqrt(r[:,0].mean()),ecc=np.sqrt(r[:,1].mean()),rmse=np.sqrt(r.mean()),
                    nonzero_field=(np.linalg.norm(D[te],axis=(1,2))>0).mean(),err=err))
R=pd.DataFrame(rows)
R.to_csv(lab/'motion.csv',index=False)
print(R.groupby(['protocol','model']).rmse.mean())
print(R.query("protocol=='line'").pivot(index='dataset',columns='model',values='rmse').to_string())
print(R.query("protocol=='line' and model=='MagPhi'")[['n','nonzero_field','err']])
