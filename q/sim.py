"""Controlled power and coverage checks. Every row is simulated."""
import numpy as np,pandas as pd
from scipy.stats import norm
from bounds import classify,sign,fractions
from direct import direct
N=1000000;g=(fractions*100000).astype(int);R=2000
names=['Null','Sparse','Gain','Tradeoff','Envelope','WrongP','BothWrong']
def simulate(tag,seed):
 rng=np.random.default_rng(seed);p=.7
 a,b=(.55,.85) if tag=='Envelope' else (p,p)
 lo=np.array([a,1-b,a,1-b]);hi=np.array([b,1-a,b,1-a]);prob=np.array([p,1-p,p,1-p]);B=1/min(lo)
 cnt=[];est=[];truth=[]
 for j in range(6):
  # Five disjoint entrant sequences, one shared departure sequence
  base=np.array([.001,.02]) if tag=='Sparse' else np.array([.05,.22])
  diff=np.zeros(2) if j==5 or tag in ['Null','WrongP','BothWrong'] else (1-.15*j)*np.array([.001 if tag=='Sparse' else .06, -.09 if tag=='Tradeoff' else .09])
  q=(.55 if j==5 else .85) if tag in ['Envelope','WrongP','BothWrong'] else p
  y=base+diff
  probs=np.r_[q*np.array([y[0],y[1]-y[0],1-y[1]]),(1-q)*np.array([base[0],base[1]-base[0],1-base[1]])]
  obs=np.stack([rng.multinomial(h,probs,size=R) for h in np.diff(np.r_[0,g])],1).cumsum(1).reshape(R,6,2,3)
  cnt.append(obs.cumsum(3));est.append(np.array([base+.6*diff,base])*(.5 if tag=='BothWrong' else 1));truth.append(diff)
 ct=np.stack([np.concatenate([v,cnt[-1]],2) for v in cnt[:5]],1)
 mu=np.array([np.vstack((z,est[-1])) for z in est[:5]])[:,None,:,:]
 theta=np.array(truth[:5])[:,None,:]*g[None,:,None]*1e5/N
 target=np.array([5,-50]);feas=(theta>=target).all(-1)
 def minimum(z):return np.where(z,g,N).min((-2,-1))
 oracle=minimum(feas);rows=[]
 def record(name,l,u):
  covered=((l<=theta)&(theta<=u)).all((1,2,3))
  pos=(l>=target).all(-1);exc=(u<target).any(-1)
  m1=minimum(~exc);m2=minimum(pos)
  rows.append(pd.DataFrame(dict(scenario=tag,method=name,rep=np.arange(R),oracle=oracle,joint=covered,mincover=(m1<=oracle)&(oracle<=m2),false_support=(pos&~feas).any((1,2)),false_exclusion=(exc&feas).any((1,2)),valid_support=(pos&feas).any((1,2)),lower=m1,upper=m2,widthC=np.median(u[...,0]-l[...,0],(1,2)),widthV=np.median(u[...,1]-l[...,1],(1,2)))))
 record('Grid',*direct(ct,g,N,(a,b)))
 hits=ct[...,:2];miss=ct[...,2:]-hits
 for name in ['Residual','Prefix']:
  cent=name=='Residual' or a==b
  ell=np.log((120 if name=='Residual' else 60)/.05)
  V=(mu*(1-cent*mu)/prob[:,None]).sum(2)*g[None,:,None]
  scales=np.minimum(.95/B,1/(np.sqrt(V/(2*ell))+.25*B))
  stakes=[scales] if name=='Residual' else [z[:,None,:] for z in np.sqrt(scales[:,::2]*scales[:,1::2]).transpose(1,0,2)]
  limits=[]
  for s in [1,-1]:
   x=s*sign[:,None];D=cent*(mu*x).sum(2)*g[None,:,None]
   def z(v):return v/np.where(v>=0,hi[:,None],lo[:,None])
   win=z(x*(1-cent*mu));loss=z(-x*cent*mu)
   def calc(t):
    return ((hits*np.log1p(win*t[:,:,None,:])+miss*np.log1p(loss*t[:,:,None,:])).sum(3)-ell)/t
   best=np.max([calc(t) for t in stakes],axis=0)
   limits.append(s*np.maximum(-2*g[:,None],D+best-1e-7)*1e5/N)
  record(name,*limits)
 return pd.concat(rows)
if __name__=='__main__':
 z=pd.concat([simulate(t,52020+i) for i,t in enumerate(names)])
 z.to_csv('q/simulation.csv.gz',index=False)
 r=z.groupby(['scenario','method'],sort=False)[['oracle','joint','mincover','false_support','false_exclusion','valid_support','widthC','widthV']].mean()
 r.to_csv('q/coverage.csv');print(r.to_string())
