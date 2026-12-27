"""Independent calculation of the main fixed-propensity residual limits."""
from pathlib import Path
import numpy as np,pandas as pd
from engine import data
def verify(t,y,m,prob,d):
 n=len(t);k=n//10
 effect=m[1]-m[0]
 incumbent=np.argsort(-effect[:,1],kind='stable')[:k]
 inside=np.sort(incumbent);outside=np.setdiff1d(np.arange(n),inside)
 # Per-observation residuals at the two known nominal arm probabilities.
 z=np.where(t[:,None]==1,(y-m[1])/prob,-(y-m[0])/(1-prob))
 W=m[1]*(1-m[1])/prob+m[0]*(1-m[0])/(1-prob)
 diffs=[];ell=np.log(2400.)
 for w,b in d.groupby('weight'):
  rank=effect[:,0]+w*effect[:,1]
  left=outside[np.argsort(-rank[outside],kind='stable')]
  right=inside[np.argsort(rank[inside],kind='stable')]
  for row in b.itertuples():
   size=int(k*row.fraction);assert row.pairs==size
   l=left[:size];r=right[:size]
   eta=min(prob,1-prob)
   v=W[l].sum(0)+W[r].sum(0)
   stake=np.minimum(.95*eta,1/(np.sqrt(v/(2*ell))+.25/eta))
   offset=effect[l].sum(0)-effect[r].sum(0)
   for s,ref in [(1,[row.LC,row.LV]),(-1,[row.UC,row.UV])]:
    a=(np.log(1+s*stake*z[l]).sum(0)+np.log(1-s*stake*z[r]).sum(0)-ell)/stake
    limit=s*np.maximum(-2*size,a+s*offset-1e-7)*1e5/n
    diffs.extend(abs(limit-ref))
 print(n,len(diffs),'endpoints, maximum difference',max(diffs),flush=True)
 assert max(diffs)<1e-7
if __name__=='__main__':
 import engine
 # Fit pooled again with unchanged settings, retaining predictions in-memory.
 import runpy
 from unittest.mock import patch
 original=engine.study
 def check(*args,**kwargs):
  if args[3]==2/3 and args[4]==.10:
   ext=pd.read_csv('real/external.csv').query("arm=='Pooled' and cap==.10 and method=='Residual0.25'")
   verify(*args[:4],ext)
  return original(*args,**kwargs)
 with patch('engine.study',check):
  runpy.run_path('real/hill.py')
 if Path('test.npy').exists():
  verify(*data('test'),.85,pd.read_csv('real/primary.csv').query("cap==.1 and pmin==.85 and method=='Residual0.25'"))
