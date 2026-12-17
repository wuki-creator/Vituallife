"""Reconstruct complete segments using overlaps with CTC gold tracking markers."""
from pathlib import Path
from collections import Counter
import os, io, csv, zipfile, hashlib, urllib.request, shutil
from PIL import Image
import numpy as np
os.chdir(Path(__file__).resolve().parent)
sizes={'PhC-C2DH-U373':'b18185c18fce54e8eeb93e4bbb9b201d757add9409bbf2283b8114185a11bc9e',
       'Fluo-C2DL-MSC':'a083521f0cb673ae02d4957c5e6580c2e021943ef88101f6a2f61b944d671af2',
       'Fluo-N2DH-GOWT1':'1a7bd9a7d1d10c4122c7782427b437246fb69cc3322a975485c04e206f64fc2c'}
Path("cache").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
def fetch(dataset):
    f=Path('cache')/(dataset+'.zip')
    if not f.exists():
        with urllib.request.urlopen('https://data.celltrackingchallenge.net/training-datasets/'+f.name,timeout=150) as r, open(f.with_suffix('.part'),'wb') as g:
            shutil.copyfileobj(r,g)
        f.with_suffix('.part').replace(f)
    if hashlib.sha256(f.read_bytes()).hexdigest()!=sizes[dataset]:raise ValueError('Digest mismatch: '+dataset)
    return zipfile.ZipFile(f)
def extract(dataset):
    with fetch(dataset) as z:
        def img(name):return np.array(Image.open(io.BytesIO(z.read(name))),dtype=np.int32)
        for rep in ['01','02']:
            p=dataset+'/'+rep
            paths=sorted(n for n in z.namelist() if n.startswith(p+'_ST/SEG/man_seg') and n.endswith('.tif'))
            tally=Counter()
            for key in paths:
                j=key.split('man_seg')[-1][:-4]
                a=img(key)
                b=img(p+'_GT/TRA/man_track'+j+'.tif')
                assert a.shape==b.shape
                gt=b>0
                pair,counts=np.unique(b[gt].astype(np.int64)*65536+a[gt],return_counts=True)
                totals=np.bincount(b[gt])
                pairs=[(k//65536,k%65536) for k,n in zip(pair,counts) if k%65536 and 2*n>totals[k//65536]]
                freq=Counter(l for t,l in pairs)
                yy,xx=np.nonzero(a)
                labels=a[yy,xx]; hh,ww=a.shape
                border=set(np.r_[a[0],a[-1],a[:,0],a[:,-1]])
                tally['markers']+=np.count_nonzero(totals)
                for track,label in pairs:
                    if freq[label]>1 or label in border:continue
                    choose=labels==label
                    x=xx[choose];y=yy[choose];area=len(x)
                    if area<25:continue
                    cov=np.cov([x,y],bias=True)
                    lo,hi=np.linalg.eigvalsh(cov)
                    if hi<=0:continue
                    ecc=np.sqrt(max(0,1-lo/hi))
                    tally['kept']+=1
                    yield [dataset,rep,int(j),track,area,ecc,x.mean(),y.mean()]
            print(dataset,rep,len(paths),dict(tally),flush=True)
def main():
    with open('cache/trajectories.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('set movie frame id area ecc x y'.split())
        for dataset in sizes:w.writerows(extract(dataset))
if __name__=='__main__':main()
