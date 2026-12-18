"""Checksum and aggregate the public HMS LINCS screen. No training here."""
from pathlib import Path
import urllib.request
from hashlib import sha256
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parents[1]
cache=root/'cache'
cache.mkdir(exist_ok=True)
url='https://lincs.hms.harvard.edu/_static/db/prod-20200624/Screen20268_HeiserDS1.xlsx'
f=cache/Path(url).name
if not f.exists():
    with urllib.request.urlopen(url,timeout=120) as r:
        f.write_bytes(r.read())
assert sha256(f.read_bytes()).hexdigest()=='6c8c6456b34b413088522cdf867fc99c653190b84f8ab866cd405101efb2aa61'
df=pd.read_excel(f,sheet_name='Data')
assert len(df)==83232
df=df[(df['Perturbagen Conc Unit']=='uM') & df['Small Molecule'].notna()].copy()
df=df.iloc[:,[15,16,1,2,5,6,9,7,11,10]]
df.columns=['cell','drug','clinical','subtype','target','class','rep','dose','GR','count']
df=df.fillna({'target':'?','class':'?'})
assert df.notna().all().all() and (df.dose>0).all()
keys=list(df.columns[:6])
# Collapse repeated wells at the same dose within each reported identifier first.
a=df.groupby(keys+['rep','dose'],as_index=False)[['GR','count']].mean()
a=a.sort_values(keys+['rep','dose'])
assert (a.groupby(keys+['rep']).size()==9).all()
# Never mix different grids. Each profile is one cell/drug/exact concentration grid.
idx=a.groupby(keys+['rep']).cumcount()
p=a.assign(rank=idx).pivot(index=keys+['rep'],columns='rank',values=['dose','GR','count'])
p.columns=[col+str(n) for col,n in p.columns]
p=p.reset_index()
out=p.groupby(keys+['dose'+str(i) for i in range(9)],as_index=False)[
    [v+str(i) for v in ['GR','count'] for i in range(9)]].mean()
assert not out.isna().any().any()
print('raw, replicates, profiles, drugs, lines',len(df),len(p),len(out),out.drug.nunique(),out.cell.nunique())
out.to_csv(cache/'screen.csv.gz',index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})
print(sha256((cache/'screen.csv.gz').read_bytes()).hexdigest())
