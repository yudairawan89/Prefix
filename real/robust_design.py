"""Exploratory follow-up for non-singleton propensity intervals on Criteo.
The stake optimizes the expected log bound under development predictions."""
from engine import *
from scipy.optimize import brentq
def run(part):
 T,Y,mu=data(part)
 n=len(T);k=n//10;g=(fractions*k).astype(int)
 dc,dv=(mu[1]-mu[0]).T
 prob=np.array([.85,.15,.85,.15])[:,None]
 def summary(ix):
  obs=Y[ix]
  q=np.stack((obs*T[ix,None],obs*(1-T[ix,None])),axis=1)
  return q.cumsum(0)[g-1],mu[::-1,ix,:].transpose(1,0,2).cumsum(0)[g-1]
 out=[]
 for w,(E,D) in zip(weights,paths(dv,k,(dc,dv))):
  a,b=summary(E);c,d=summary(D)
  counts=np.concatenate([a,c],axis=1);predict=np.concatenate([b,d],axis=1)*prob
  for lo,hi in [(.85,.85),(.8,.9),(.7,.95)]:
   for j,m in enumerate(g):
    res=[];penalty=np.log(120/.05)
    for h in [1,-1]:
     signs=h*np.array([1,-1,-1,1])
     pos=np.array([hi,1-lo,hi,1-lo]);neg=np.array([lo,1-hi,lo,1-hi])
     u=signs/np.where(signs>0,pos,neg)
     lim=.95/abs(u.min())
     def stake(q):
      def f(t):
       z=t*u
       return (q*(np.log1p(z)-z/(1+z))).sum()-penalty
      return brentq(f,0,lim) if f(lim)>0 else lim
     v=np.array([stake(predict[j,:,i]) for i in [0,1]])
     z=((counts[j]*np.log1p(u[:,None]*v)).sum(0)-penalty)/v
     res.append(h*np.maximum(-2*m,z-1e-7)*1e5/n)
    l,r=res
    out.append([part,lo,hi,w,fractions[j],*l,*r,*list(r-l),int(classify(l,r))])
 return pd.DataFrame(out,columns='split pmin pmax weight fraction LC LV UC UV C V decision'.split())
z=pd.concat([run(p) for p in ['val','test']])
z.to_csv('real/robust_design.csv',index=False)
print(z.groupby(['split','pmin']).agg({'C':'median','V':'median','decision':'sum'}))
