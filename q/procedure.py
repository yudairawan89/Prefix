from real.engine import *
# For the raw-grid mixture the test supermartingale decreases in the contrast.
def mixroot(wealth,stakes,g):
 lo=np.zeros_like(wealth[0])-2*g[:,None];hi=-lo
 for _ in range(52):
  mid=(lo+hi)/2
  above=np.exp(np.clip(wealth-stakes[:,None,None]*mid,-700,40)).mean(0)>20/.05
  lo,hi=np.where(above,mid,lo),np.where(above,hi,mid)
 return lo
def evaluate(T,Y,mu,p,ab,cap=.1):
 n=len(T);k=int(n*cap);g=(fractions*k).astype(int)
 low=np.array([1-ab[1],ab[0]]);high=np.array([1-ab[0],ab[1]])
 B=1/min(low);pr=np.array([1-p,p]);ell=np.log(60/.05)
 rank=(mu[1]-mu[0]).T;pp=list(paths(rank[1],k,rank))
 old=study(T,Y,mu,p,cap,tunes=(.25,),ab=ab,pp=pp)
 rows=[]
 for w,(e,d) in zip(weights,pp):
  ix=np.column_stack([e,d]).ravel()
  change=np.tile([1,-1],len(e))[:,None];t=T[ix];obs=Y[ix];pred=mu[:,ix]
  take=lambda x:np.cumsum(x,axis=0)[2*g-1]
  coef=change*(2*t-1)[:,None]
  def add(key,z):
   L,U=z[0]*1e5/n,-z[1]*1e5/n
   assert np.isfinite(L+U).all() and (U>=L).all()
   for j in range(6):rows.append([cap,*ab,w,fractions[j],g[j],key,*L[j],*U[j],int(classify(L[j],U[j])),*(U[j]-L[j])])
  for cent in (False,True):
   V=take((pred*(1-cent*pred)/pr[:,None,None]).sum(0))
   scales=np.minimum(.95/B,1/(np.sqrt(V/(2*ell))+.25*B))
   stakes=np.sqrt(scales[::2]*scales[1::2])
   D=take(change*(pred[1]-pred[0]))*cent
   x=coef*(obs-cent*pred[t,np.arange(len(ix))])
   z=[];mix=[]
   for side in (1,-1):
    r=side*x/np.where(side*x>=0,high[t,None],low[t,None])
    b=np.max([(take(np.log1p(a*r))-ell)/a for a in stakes],axis=0)
    z.append(np.maximum(-2*g[:,None],side*D+b-1e-7))
    if not cent:
     st=.95/B*2.**(-np.arange(12))
     W=np.array([take(np.log1p(a*r)) for a in st])
     mix.append(np.maximum(-2*g[:,None],mixroot(W,st,g)-1e-7))
   if not cent:add('Mixture',mix)
   add('Prefix' if cent==(ab[0]==ab[1]) else 'Opposite',z)
 return pd.concat([old,pd.DataFrame(rows,columns=old.columns)],ignore_index=True)
if __name__=='__main__':
 t,y,m=data('test')
 r=[]
 for a in [(.85,.85),(.8,.9),(.7,.95)]:
  v=evaluate(t,y,m,.85,a);print(a,v.groupby('method')[['C','V']].median(),flush=True);r.append(v)
 pd.concat(r).to_csv('q/criteo.csv',index=False)
