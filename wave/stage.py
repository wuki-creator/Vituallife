"""Compress previously generated histories for the server-side analyses."""
from pathlib import Path
import pandas as pd
import gzip
import shutil

root=Path(__file__).resolve().parents[1]
x=pd.read_csv(root/"results/dynamics.csv")
t=x[(x.arm=='Sweep')&(x.period==20)]
t=t[['seed','width','tick','u','alive','births','deaths','activity','aspect']]
t.to_csv(root/'cache/pulses.csv.gz',index=False,float_format='%.10g',
         compression={'method':'gzip','mtime':0})
with open(root/"cache/trajectories.csv","rb") as f, gzip.open(root/"cache/ctc.csv.gz","wb") as g:
    shutil.copyfileobj(f,g)
