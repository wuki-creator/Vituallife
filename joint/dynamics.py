"""One-step phase coupling on tracked masks and two known synthetic worlds."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'cache/magcell'))
from magcell.model import MagCell
out=base/'joint/results';out.mkdir(exist_ok=True,parents=True)

def field(X,theta):
    # Signed phase difference, bounded per receiver, excluding self.
    d=np.linalg.norm(X[:,None]-X[None,:],axis=2)
    W=np.exp(-.5*(d/.30)**2)*(d<.55)
    np.fill_diagonal(W,0)
    W=W/(W.sum(1,keepdims=True)+1e-12)
    psi=np.exp(1j*theta)
    return (psi.conj()*(W@psi)).imag

def encode(q):
    # Full centered spectrum as real coordinates with DFT energy scaling.
    z=q-q.mean(1,keepdims=True)
    F=np.fft.rfft(z,axis=1,norm='ortho')
    A=np.sqrt(2)*F[:,1:-1]
    v=np.concatenate([A.real,A.imag,F[:,[-1]].real],axis=1).reshape(len(q),-1)
    assert np.allclose((v*v).sum(1),(z*z).sum((1,2)))
    return v

def ridge(train,test,y,lam):
    return test@np.linalg.solve(train.T@train+lam*len(train)*np.eye(train.shape[1]),train.T@y)

def images():
    a=pd.read_csv(base/'cache/ctc.csv.gz')
    rows=[]; hist=[];coupled=[];labels=[]; perm=[]; raw=[]
    rng=np.random.default_rng(802)
    for (ds,mov),block in a.groupby(['set','movie']):
        x={(int(r.frame),int(r.id)):(np.log(r.area),r.ecc,r.x,r.y) for r in block.itertuples()}
        for t,L in block.groupby('frame'):
            ids=[i for i in L.id if all((t-j,i) in x for j in range(8))]
            if not ids:continue
            p=np.array([[x[t-j,i] for j in reversed(range(8))] for i in ids])
            q=p[:,:,:2]
            z=q[:,-1].copy()
            z[:,0]-=q[:,:,0].mean(1)
            z[:,1]-=.70
            X=p[:,-1,2:]
            X=(X-X.mean(0))/max(1.,np.ptp(X,axis=0).max())
            state=(z[:,1]>=0).astype(int)
            m=MagCell()
            phi=m._features(z,X,state)
            A=np.zeros((len(ids),2,2))
            for k,(receiver,sender) in enumerate(m.pairs_):
                A[:,:,int(receiver)]=phi[:,k,:]
            w=encode(q)
            theta=np.arctan2(z[:,1],z[:,0])
            v=field(X,theta)
            f=field(X[rng.permutation(len(X))],theta)
            # Spatial phase modulates each signed temporal Fourier coordinate.
            # No neighbor is filtered using frame t+1.
            for j,i in enumerate(ids):
                if (t+1,i) not in x:continue
                labels.append(np.array(x[t+1,i][:2])-q[j,-1])
                rows.append((ds,int(mov),i,t))
                hist.append(w[j]);coupled.append(v[j]);perm.append(f[j]);raw.append(A[j])
    ids=pd.DataFrame(rows,columns=['dataset','movie','track','frame'])
    y=np.array(labels);H=np.array(hist);A=np.array(raw)
    def design(x):
        return (x[:,None,:,None]*np.eye(2)[None,:,None,:]).reshape(len(x),2,-1)
    def mod(v):
        b=np.array(v)[:,None]
        return design(np.column_stack([b,H*b]))
    h=design(H);c=mod(coupled);p=mod(perm)
    ref=pd.read_csv(base/'wave/results/motion.csv')
    assert len(y)==5041
    records=[]
    for protocol in ('movie','line'):
        for ds in ids.dataset.unique():
            for m in ([1,2] if protocol=='movie' else [0]):
                te=(ids.dataset==ds).values
                if m:
                    tr=te & (ids.movie.values!=m)
                    te=te & (ids.movie.values==m)
                else:tr=~te
                def predict(blocks):
                    V=np.concatenate([b/max(1e-12,np.sqrt((b[tr]**2).sum()/(2*tr.sum()))) for b in blocks],axis=2)
                    return ridge(V[tr].reshape(2*tr.sum(),-1),V[te],y[tr].ravel(),.01)
                for name,blocks in [('static',[]),('phase',[h]),('MagPhi',[A]),('phase+MagPhi',[h,A]),
                                    ('bounded_field',[c[:,:,:2]]),('joint',[h,c]),('shuffle',[h,p])]:
                    pred=predict(blocks) if blocks else np.zeros_like(y[te])
                    r=(y[te]-pred)**2
                    records.append(dict(protocol=protocol,dataset=ds,heldout=m,model=name,n=te.sum(),
                           log_area=np.sqrt(r[:,0].mean()),ecc=np.sqrt(r[:,1].mean()),rmse=np.sqrt(r.mean())))
    S=pd.DataFrame(records)
    check=S.merge(ref,on=['protocol','dataset','heldout','model'])
    assert len(check)==36 and np.allclose(check.rmse_x,check.rmse_y,rtol=1e-9)
    S.to_csv(out/'images.csv',index=False)
    print(S.groupby(['protocol','model']).rmse.mean())
    print(S.query("protocol=='line'").pivot(index='model',columns='dataset',values='rmse').to_string())

def generate(seed,world,T,width):
    # No wet-lab units. Four different phase offsets and a held-out input.
    rng=np.random.default_rng(seed)
    n=48
    X=rng.random((n,2));delay=rng.integers(0,4,n)
    x=rng.uniform(-1,1,n);past=[x.copy() for _ in range(8)]
    speed=np.zeros(n)
    design=[];target=[]
    for t in range(120):
        dist=(t-delay+T//2)%T-T//2
        u=np.exp(-.5*(dist/(T*width))**2);u[abs(dist)>4*T*width]=0
        m=field(X,x)
        # Known generator. Whole update, including noise, freezes at zero.
        delta=u*(.24*speed-.16*x+.18*u+world*.31*m+.02*rng.normal(size=n))
        assert np.all(delta[u==0]==0)
        H=encode(np.stack(past,axis=1)[:,:,None])
        design.append(u[:,None]*np.column_stack((x,H,m,u)))
        target.append(delta)
        speed=delta;x=x+delta;past=past[1:]+[x]
    return np.vstack(design),np.concatenate(target)

def synthetic():
    rows=[]
    for world in (0,1):
        train=[generate(200+s,world,T,w) for s,(T,w) in enumerate([(16,.08),(16,.15),(20,.08),(20,.15)])]
        X=np.vstack([a[0] for a in train]);Y=np.concatenate([a[1] for a in train])
        for s in range(8):
            Q,y=generate(600+s,world,24,.12)
            for model,keep in [('joint',list(range(10))),('no_field',list(range(8))+[9]),
                    ('no_history',[0,8,9]),('no_drive_term',list(range(9))),('static',[])]:
                pred=ridge(X[:,keep],Q[:,keep],Y,1e-7) if keep else np.zeros_like(y)
                rows.append(dict(coupling=world,seed=600+s,model=model,rmse=np.sqrt(np.mean((y-pred)**2))))
    S=pd.DataFrame(rows)
    S.to_csv(out/'simulation.csv',index=False)
    print(S.groupby(['coupling','model']).rmse.mean())
if __name__=='__main__':
    synthetic()
    images()
