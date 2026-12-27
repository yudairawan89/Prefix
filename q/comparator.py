"""Exploratory empirical Bernstein benchmark and independent prefix verification."""
from procedure import *
from types import SimpleNamespace
import refit
def check(tag,T,Y,mu,p):
 old=pd.read_csv('q/'+tag+'.csv');n=len(T);k=n//10;g=(fractions*k).astype(int)
 h=mu[1]-mu[0];out=[];errors=[]
 order=np.argsort(-h[:,1],kind='stable')
 for w in weights:
  score=h[:,0]+w*h[:,1]
  def rank(ids,s):
   v=np.sort(ids);return v[np.argsort(s*score[v],kind='stable')[:g[-1]]]
  e,d=rank(order[k:],-1),rank(order[:k],1)
  for a,b in old[['pmin','pmax']].drop_duplicates().values:
   low=np.array([1-b,a]);high=np.array([1-a,b]);B=1/low.min();c=a==b
   ell=np.log(60/.05)
   def info(ids,sgn):
    prob=mu[:,ids,:];t=T[ids];y=Y[ids]
    var=np.sum(prob*(1-c*prob)/np.array([1-p,p])[:,None,None],0)
    raw=(y-c*prob[t,np.arange(len(ids))])*np.where(t==1,sgn,-sgn)[:,None]
    return var,c*h[ids]*sgn,raw,t
   E,D=info(e,1),info(d,-1)
   def total(x,y):return (x+y).cumsum(0)[g-1]
   V=total(E[0],D[0]);off=total(E[1],D[1])
   inv=np.maximum(B/.95,np.sqrt(V/(2*ell))+B/4)
   scales=1/np.sqrt(inv[::2]*inv[1::2])
   prefix=[];eb=[]
   for direction in [1,-1]:
    def standard(tup):
     r=tup[2]*direction;arm=tup[3]
     return np.maximum(r,0)/high[arm,None]+np.minimum(r,0)/low[arm,None]
    x,y=standard(E),standard(D);S=total(x,y);Q=total(x*x,y*y)
    check=[];comp=[]
    for t in scales:
     check.append((total(np.log(1+t*x),np.log(1+t*y))-ell)/t)
     u=t*B;psi=-np.log1p(-u)-u
     comp.append(S-(psi*Q/B**2+ell)/t)
    for target,vals in [(prefix,check),(eb,comp)]:
     target.append(direction*np.maximum(-2*g[:,None],direction*off+np.max(vals,0)-1e-7)*1e5/n)
   grid=old[(old.weight==w)&(old.pmin==a)&(old.method=='Prefix')]
   errors.append(np.max(np.abs(grid[['LC','LV','UC','UV']].values-np.column_stack(prefix))))
   L,U=eb
   for i,m in enumerate(g):out.append([tag,a,b,w,m,*L[i],*U[i],*(U[i]-L[i]),int(classify(L[i],U[i]))])
 print(tag,len(errors)*24,max(errors),flush=True)
 assert max(errors)<1e-5
 return pd.DataFrame(out,columns='dataset pmin pmax weight pairs LC LV UC UV C V decision'.split())
if __name__=='__main__':
 results=[]
 for tag in ['donors','email']:
  # Refit with the frozen script while diverting csv writes to memory.
  cache=[];refit.evaluate=lambda T,Y,m,p,a:(cache.append((T,Y,m,p)) or pd.DataFrame({'pmin':[0],'method':['x'],'C':[0],'V':[0],'decision':[0]}))
  save=pd.DataFrame.to_csv;pd.DataFrame.to_csv=lambda *a,**k:None
  refit.run(tag);pd.DataFrame.to_csv=save
  results.append(check(tag,*cache[0]))
 results.append(check('criteo',*data('test'),.85))
 s=pd.concat(results);print(s.groupby(['dataset','pmin'])[['C','V']].median());s.to_csv('q/bernstein.csv',index=False)
