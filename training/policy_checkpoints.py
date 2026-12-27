"""Sensitivity to the original three checkpoints. No reselection on test results."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bounds import bounds,orders,classify,fractions,weights
from direct import direct
import numpy as np,pandas as pd,lightgbm as lgb
root=Path('training')
x=np.load('test.npy',mmap_mode='r')
features=x[:,:12].copy()
n=len(x);k=n//10;g=(k*fractions).astype(int)
def counts(ids):
 t=x[ids,12].astype(int)[:,None]
 c,v=x[ids,13:15].astype(int).T
 z=np.column_stack([c,v,v-c])
 return np.stack([t*z,(1-t)*z],1).cumsum(0)[g-1]
rows=[]
for steps in [50,100,150]:
 pred={}
 for a in (0,1):
  for y in [13,14]:
   key=f'm{a}_{y}'
   src=Path(key+'.npy')
   pred[a,y]=np.load(src) if steps==150 and src.exists() else lgb.Booster(model_file=str(root/(key+'.txt'))).predict(features,num_iteration=steps,num_threads=5)
 dc,dv=(pred[1,j]-pred[0,j] for j in (13,14))
 cnt=np.stack([np.concatenate((counts(e),counts(d)),axis=1) for e,d in orders(dc,dv,k)])[None,...]
 if steps==150:assert np.array_equal(cnt,np.load('primary_counts.npy'))
 for tag,fn in [('event',bounds),('direct',direct)]:
  L,U=fn(cnt,g,n)
  c=classify(L,U)
  for i,w in enumerate(weights):
   for j,f in enumerate(fractions):
    rows.append([steps,tag,w,f,g[j],*L[0,i,j],*U[0,i,j],c[0,i,j]])
  print(steps,tag,np.median(U-L,axis=(0,1,2)),np.unique(c,return_counts=True),flush=True)
s=pd.DataFrame(rows,columns='round rule weight fraction pairs LC LV UC UV decision'.split())
s.to_csv(root/'policy_checkpoints.csv',index=False)
for tag,source in [('event',pd.read_csv('benchmark.csv').query('cap==.1')),('direct',pd.read_csv('direct_benchmark.csv').query('cap==.1 and pmin==.85 and delta==5 and eps==50'))]:
 cols=['LC','LV','UC','UV']
 assert np.allclose(s.loc[(s['round']==150)&(s.rule==tag),cols],source[cols],atol=1e-10,rtol=0)
