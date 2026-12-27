from bounds import *
from scipy.optimize import linprog
import pandas as pd
df=pd.read_csv('benchmark.csv');df=df[df.cap==.1]; n=4193878;g=df.m.values[:6];cnt=np.load('primary_counts.npy')
box=kl_bounds(cnt,g);lo,hi=region(box,g)
err=[];eq=[];ineq=[];lim=[]
I=np.eye(73);ids=I[:-1].reshape(6,4,3,73)
for j in range(6):
 for q in range(4):
  c,v,w=ids[j,q];eq.append(v-c-w)
  for b in ids[j,q]-(ids[j-1,q] if j else 0):
   ineq.extend([b,-b]);lim.extend([g[j]-(g[j-1] if j else 0),0])
for i in range(5):
 a=np.array([.85,.15,.85,.15])[:,None]
 L=np.floor(box[0][0,i]/a*1e6)/1e6;U=np.ceil(np.minimum(g[:,None,None],box[1][0,i]/a)*1e6)/1e6
 bd=[*zip(L.ravel(),U.ravel()),(None,None)]
 def solve(obj,extra=[],limits=[]):
  z=linprog(obj,A_ub=ineq+extra,b_ub=lim+limits,A_eq=eq,b_eq=np.zeros(len(eq)),bounds=bd,method='highs')
  assert z.success;return z.fun
 for j in range(6):
  C,V=(ids[j]*sign[:,None,None]).sum(0)[:2]*1e5/n
  ref=df.iloc[6*i+j];margin=min(ref.UC-5,ref.UV+50)
  err.extend([solve(C)-ref.LC,solve(V)-ref.LV,-solve(-I[-1],[I[-1]-C,I[-1]-V],[-5,50])-margin])
  assert np.isclose((ref.E1C/.85-ref.E0C/.15-ref.D1C/.85+ref.D0C/.15)*1e5/n,ref.IP_C)
  for q in ('C','V'):
   y=np.array([ref['E1'+q],ref['E0'+q],ref['D1'+q],ref['D0'+q]])/np.array([.85,.15,.85,.15])
   assert np.isclose(y@sign,-y[[2,3,0,1]]@sign) and np.isclose((y-y)@sign,0)
assert max(np.abs(err))<1e-6
print(len(err),'LP checks, max abs difference',max(np.abs(err)))
print('control totals',df.E0C.min(),df.D0C.min())
print('rates',min((df.Et/df.m).min(),(df.Dt/df.m).min()),max((df.Et/df.m).max(),(df.Dt/df.m).max()))
print(pd.read_csv('rank.csv').groupby(['rule','fraction']).mean().round(3).to_string())
