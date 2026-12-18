"""Original MagCell benchmark and a spatial phasor equivalence check."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
root = Path(__file__).resolve().parents[1]
lab = root / 'wave/results'
lab.mkdir(exist_ok=True,parents=True)
src = root / 'cache/magcell'
# Git archive of wuki-creator/magcell at 27a8a1b21787a1ef7ad5ed961881eeef7103348e.
for name, digest in {
    '__init__':'5e3aae7f9633c773ecdb4d68ee0974988dff00432379be4d9e5b94a00a5c45c4',
    'model':'d0170e17649475119cb8de729992ff2390b78da5ec263cfe2208da28579d60fe',
    'simulate':'e80e330d7f602b4acb4cd52f93ccb877e29c2ff5a73fbe479a8abe5b1175fe95',
    'benchmark':'388c08d1de530558f9e247bddb74c086e374f0898baffaaa843388cdf0b36026',
}.items():
    data = (src/'magcell'/(name+'.py')).read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    assert hashlib.sha256(data).hexdigest() == digest
sys.path.insert(0,str(src))
from magcell import simulate, evaluate, MagCell


def projected_wave(z, X, tau, pairs):
    """2-D phasors are a spatial encoding. This does not require a temporal signal."""
    rho = np.linalg.norm(z, axis=1) + 1e-9
    theta = np.arctan2(z[:,1],z[:,0])
    psi = np.exp(1j*theta)
    t = 1j*(z[:,0]+1j*z[:,1])/rho
    d = np.linalg.norm(X[None,:,:]-X[:,None,:],axis=2)
    W = np.exp(-d**2/(2*.3**2))*(d<.55)
    np.fill_diagonal(W,0.)
    phi = np.zeros((len(z),len(pairs),2))
    for p,(a,b) in enumerate(pairs):
        v = (tau==a)*t*psi.real*(W @ ((tau==b)*psi.imag))/rho
        phi[:,p,:] = np.column_stack([v.real,v.imag])
    return phi


def main():
    rows=[]
    for hostile in (False,True):
        for seed in range(11,19):
            sim=simulate(n=600,noise=.05,seed=seed,hostile=hostile)
            m=evaluate(sim)
            fit=MagCell().fit(sim['Y'],sim['Y_prev'],sim['X'],sim['tau'])
            H=projected_wave(fit.z_,sim['X'],sim['tau'],fit.pairs_)
            v=np.einsum('npd,p->nd',H,[fit.J_[b,a] for a,b in fit.pairs_])
            err=np.max(abs(v-fit.predict_velocity()))
            assert err<1e-9
            rows.append(dict(seed=seed,hostile=hostile,phasor_error=err,**m))
            print(seed,hostile,round(m['MagCell_auc'],3),err,flush=True)
            pd.DataFrame(rows).to_csv(lab/'native.csv',index=False)
    print(pd.DataFrame(rows).groupby('hostile').mean().T)
if __name__=='__main__':main()
