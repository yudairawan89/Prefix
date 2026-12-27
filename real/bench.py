from engine import *
def quality(T,Y,mu,p,ranking):
 # Per 100,000. Stable order at ties. Trapezoids from (0,0), outcome-specific ranking.
 n=len(T);q=mu[1]-mu[0]+(T/p-(1-T)/(1-p))[:,None]*(Y-mu[T,np.arange(n)])
 rows=[]
 for a in range(2):
  order=np.argsort(-ranking[a],kind='stable');s=q[order,a];gain=np.cumsum(s)*100000/n
  area=(gain.sum()-.5*gain[-1])/n
  rows.append([['C','V'][a],gain[-1],area,area-.5*gain[-1],gain[n//10-1]])
 return pd.DataFrame(rows,columns='outcome full_gain AUUC Qini top_decile'.split())
if __name__=='__main__':
 c=float(Path('real/choice.txt').read_text())
 T,Y,mu=data('test')
 r0=(mu[1]-mu[0]).T
 metrics=[quality(T,Y,mu,.85,r0).assign(model='Full',seed=0)]
 rows=[]
 for name in ['LGB','XGB','CAT','RF','CF']:
  for seed in range(20261229,20261232):
   rank=np.load(f'real/{name}_{seed}.npy')
   st=study(T,Y,mu,ranking=rank,tunes=(c,)).assign(model=name,seed=seed)
   rows.append(st)
   metrics.append(quality(T,Y,mu,.85,rank).assign(model=name,seed=seed))
   pd.concat(rows,ignore_index=True).to_csv('real/learners.csv',index=False)
   pd.concat(metrics,ignore_index=True).to_csv('real/quality.csv',index=False)
   print(name,seed,flush=True)
