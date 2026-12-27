from bounds import *
import pandas as pd
x=np.load('test.npy',mmap_mode='r');n=len(x);k=n//10;g=(k*fractions).astype(int)
dv=np.load('m1_14.npy')-np.load('m0_14.npy');response=np.load('m1_13.npy')
E,D=next(orders(response,dv,k,[0.]))
def counts(idx):
 a=x[idx,12:15].astype(int);t=a[:,:1];cw=a[:,1:];a=np.column_stack([cw,cw[:,1]-cw[:,0]])
 return np.cumsum(np.stack([a*t,a*(1-t)],axis=1),axis=0)[g-1]
cnt=np.concatenate([np.load('primary_counts.npy'),np.concatenate([counts(E),counts(D)],axis=1)[None,None]],axis=1)
lo,hi=bounds(cnt,g,n,J=432)
cl=classify(lo,hi)
df=pd.DataFrame([[w,f,g[j],*cnt[0,i,j].ravel(),*lo[0,i,j],*hi[0,i,j],cl[0,i,j]] for i,w in enumerate([*weights,'response']) for j,f in enumerate(fractions)],columns='rule f m E1C E1V E1W E0C E0V E0W D1C D1V D1W D0C D0V D0W LC LV UC UV decision'.split())
df.to_csv('expanded.csv',index=False);print(df.tail(6).to_string(),df.decision.value_counts())
