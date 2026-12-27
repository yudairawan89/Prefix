"""One simultaneous family per experiment. No selection across families."""
import numpy as np
from bounds import classify,endpt,kl_bounds,region,fractions,sign
def direct(cnt,g,n,ab=(.85,.85),alpha=.05):
 a,b=ab
 # count order E1 E0 D1 D0; use only C,V
 p=np.array([a,1-b,a,1-b]);q=np.array([b,1-a,b,1-a])
 limits=[]
 J=cnt.shape[1]*cnt.shape[2]*2
 for direction in [1,-1]:
  s=direction*sign
  z=s/np.where(s>0,q,p)
  best=np.full(cnt.shape[:3]+(2,),-np.inf)
  for t in .95*min(p)*2.**(-np.arange(12)):
   logcapital=(cnt[...,:2]*np.log1p(t*z)[:,None]).sum(axis=-2)
   best=np.maximum(best,(logcapital-np.log(2*J*12/alpha))/t)
  limits.append(direction*np.maximum(-2*np.asarray(g)[None,None,:,None],best-1e-7)*1e5/n)
 return tuple(limits)
def compare(cnt,g,n,ab=(.85,.85)):
 out={}
 for J,method in [(360,'joint'),(240,'two'),(12,'separate')]:
  box=kl_bounds(cnt,g,J)
  if J==240:box[0][...,2]=0;box[1][...,2]=g[None,None,:,None]
  out[method]=tuple(v*1e5/n for v in region(box,g,ab,True,J!=12))
 out['direct']=direct(cnt,g,n,ab)
 mid=(cnt[...,:2]*(sign/np.array([.85,.15,.85,.15]))[:,None]).sum(-2)*1e5/n
 out['point']=mid,mid
 return out
if __name__=='__main__':
 import pandas as pd
 x=pd.read_csv('benchmark.csv');rows=[]
 for cap,d in x.groupby('cap'):
  cnt=d.iloc[:,6:18].to_numpy().reshape(1,5,6,4,3)
  for ab in [(.85,.85),(.80,.90),(.70,.95)]:
   g=d.m.values[:6]
   lo,hi=direct(cnt,g,4193878,ab)
   for delta in [2,5,10]:
    for eps in [0,25,50]:
     cl=classify(lo,hi,delta,eps)
     for z,L,U,y in zip(d.itertuples(),lo.reshape(-1,2),hi.reshape(-1,2),cl.ravel()):
      rows.append([cap,*ab,delta,eps,z.w,z.f,z.m,*L,*U,y])
 a=pd.DataFrame(rows,columns='cap pmin pmax delta eps w f m LC LV UC UV decision'.split())
 a.to_csv('direct_benchmark.csv',index=False)
 d=a.query('cap==.1 and delta==5 and eps==50 and pmin==.85')
 print(d.round(2).to_string(index=False));print('width',np.median(d.UC-d.LC),np.median(d.UV-d.LV))
 print(a.query('delta==5 and eps==50').groupby(['cap','pmin','decision']).size())
