from procedure import *
def evaluate(T,Y,mu,p,ab,ranking,cap=.1):
 n=len(T);k=int(n*cap);g=(fractions*k).astype(int)
 low=np.array([1-ab[1],ab[0]]);high=np.array([1-ab[0],ab[1]])
 B=1/min(low);pr=np.array([1-p,p]);ell=np.log(60/.05)
 rank=(mu[1]-mu[0]).T;pp=list(paths(rank[1],k,ranking))
 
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
  for cent in (True,):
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
   add('Prefix',z)
 return pd.DataFrame(rows,columns='cap pmin pmax weight fraction pairs method LC LV UC UV decision C V'.split())
T,Y,mu=data('test')
out=[]
for name in ['LGB','XGB','CAT','RF','CF']:
 for seed in range(20261229,20261232):
  r=evaluate(T,Y,mu,.85,(.85,.85),np.load(f'real/{name}_{seed}.npy'))
  out.append(r.assign(model=name,seed=seed))
  print(name,seed,r.decision.sum(),flush=True)
z=pd.concat([pd.read_csv('real/learners.csv'),*out])
z.to_csv('q/ranks.csv',index=False)
print(z.groupby(['model','method']).agg({'C':'median','V':'median','decision':'sum'}))
